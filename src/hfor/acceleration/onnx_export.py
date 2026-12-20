"""ONNX exporters with parity checks for DINOv2, Neural FPN, and JEPA predictors."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as func
from pydantic import BaseModel, ConfigDict, Field

from hfor.embeddings.encoders import TimmDinov2Encoder
from hfor.jepa.predictor import HierarchicalJepaPredictor
from hfor.localization.neural_localizer import HierarchicalMaskNet
from hfor.schema.graph import SCHEMA_VERSION


class OnnxExportManifest(BaseModel):
    """Metadata persisted alongside an exported ONNX artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    model_type: Literal["dinov2", "neural_fpn", "jepa"]
    model_name: str = Field(min_length=1)
    onnx_filename: str = Field(min_length=1)
    opset_version: int = Field(ge=11, le=22)
    input_size: int | None = Field(default=None, ge=16)
    patch_size: int | None = Field(default=None, ge=1)
    embedding_dim: int | None = Field(default=None, ge=1)
    layer: str | None = None
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    normalize_embeddings: bool = True
    max_abs_diff: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    min_cosine_sim: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)


class _Dinov2OnnxWrapper(nn.Module):
    """Trace-friendly wrapper returning ``(cls_tokens, patch_grids)`` from a ``timm`` ViT."""

    def __init__(
        self,
        model: nn.Module,
        *,
        grid_dim: int,
        num_prefix_tokens: int,
        embedding_dim: int,
        inter_indices: list[int] | None,
    ) -> None:
        super().__init__()
        self.model = model
        self.grid_dim = grid_dim
        self.num_prefix_tokens = num_prefix_tokens
        self.embedding_dim = embedding_dim
        self.inter_indices = inter_indices

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        model_any: Any = self.model
        if self.inter_indices is not None:
            inter_out: list[tuple[torch.Tensor, torch.Tensor]] = model_any.get_intermediate_layers(
                x,
                n=self.inter_indices,
                reshape=True,
                return_prefix_tokens=True,
                norm=True,
            )
            layer_grids: list[torch.Tensor] = []
            layer_cls: list[torch.Tensor] = []
            for spatial_bchw, prefix_toks in inter_out:
                grid_f32 = spatial_bchw.float().permute(0, 2, 3, 1).contiguous()
                grid_f32 = func.normalize(grid_f32, p=2.0, dim=-1, eps=1e-8)
                cls_tok = (
                    prefix_toks[:, 0, :].float() if prefix_toks.ndim == 3 else prefix_toks.float()
                )
                cls_tok = func.normalize(cls_tok, p=2.0, dim=-1, eps=1e-8)
                layer_grids.append(grid_f32)
                layer_cls.append(cls_tok)
            patch_grid = torch.stack(layer_grids, dim=0).mean(dim=0)
            cls_tokens = torch.stack(layer_cls, dim=0).mean(dim=0)
            return cls_tokens, patch_grid

        feats: torch.Tensor = model_any.forward_features(x)
        feats_f32 = feats.float()
        cls_tokens = feats_f32[:, 0, :]
        patch_tokens = feats_f32[:, self.num_prefix_tokens :, :]
        patch_grid = patch_tokens.reshape(
            patch_tokens.shape[0], self.grid_dim, self.grid_dim, self.embedding_dim
        )
        return cls_tokens, patch_grid


def _cosine_min(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    a_flat = a.reshape(-1, a.shape[-1]).astype(np.float32)
    b_flat = b.reshape(-1, b.shape[-1]).astype(np.float32)
    a_norm = np.maximum(np.linalg.norm(a_flat, axis=-1), 1e-8)
    b_norm = np.maximum(np.linalg.norm(b_flat, axis=-1), 1e-8)
    cos = np.sum(a_flat * b_flat, axis=-1) / (a_norm * b_norm)
    return float(np.min(cos))


def _export_onnx_legacy_compat(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    opset_version: int,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    """Invoke ``torch.onnx.export`` using TorchScript tracing for PyTorch 2.x stability."""
    export_kwargs: dict[str, Any] = {
        "opset_version": opset_version,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(module, args, str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(module, args, str(output_path), **export_kwargs)


def _cpu_model_copy(model: nn.Module) -> nn.Module:
    # Unwrap OptimizedModule produced by torch.compile if present
    orig_mod = getattr(model, "_orig_mod", model)
    cloned = copy.deepcopy(orig_mod).to("cpu").float()
    cloned.eval()
    return cloned


def _freeze_dinov2_pos_embed(cpu_vit: nn.Module, *, size: int, grid_dim: int) -> None:
    """Pre-resample ``pos_embed`` to fixed ``(grid_dim, grid_dim)`` for ONNX compatibility.

    ``timm`` DINOv2 with ``dynamic_img_size=True`` invokes ``bicubic`` interpolation with
    ``antialias=True`` (``aten::_upsample_bicubic2d_aa``), which ONNX TorchScript opset 17
    cannot export. Freezing ``pos_embed`` to the target export resolution eliminates that op
    with zero numerical change and faster runtime inference.
    """
    from timm.layers.pos_embed import resample_abs_pos_embed

    vit_any: Any = cpu_vit
    pos_embed = getattr(vit_any, "pos_embed", None)
    if pos_embed is None or not isinstance(pos_embed, torch.Tensor):
        return
    num_prefix = int(getattr(vit_any, "num_prefix_tokens", 1))
    with torch.no_grad():
        resampled = resample_abs_pos_embed(
            pos_embed.detach(),
            new_size=(grid_dim, grid_dim),
            num_prefix_tokens=0 if getattr(vit_any, "no_embed_class", False) else num_prefix,
        )
        vit_any.pos_embed = nn.Parameter(resampled.contiguous(), requires_grad=False)
    vit_any.dynamic_img_size = False
    patch_embed = getattr(vit_any, "patch_embed", None)
    if patch_embed is not None:
        if hasattr(patch_embed, "dynamic_img_size"):
            patch_embed.dynamic_img_size = False
        if hasattr(patch_embed, "flatten"):
            patch_embed.flatten = True
        if hasattr(patch_embed, "output_fmt"):
            from timm.layers.format import Format

            patch_embed.output_fmt = Format.NCHW
        if hasattr(patch_embed, "img_size"):
            patch_embed.img_size = (size, size)
        if hasattr(patch_embed, "grid_size"):
            patch_embed.grid_size = (grid_dim, grid_dim)
        if hasattr(patch_embed, "num_patches"):
            patch_embed.num_patches = grid_dim * grid_dim


def export_dinov2_onnx(
    encoder: TimmDinov2Encoder,
    output_dir: Path,
    *,
    opset_version: int = 17,
    filename: str = "dinov2.onnx",
    verify_parity: bool = True,
) -> tuple[Path, OnnxExportManifest]:
    """Export a ``TimmDinov2Encoder`` (single or multi-layer) to ONNX with parity telemetry."""
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / filename

    cpu_vit = _cpu_model_copy(encoder.model)
    size = encoder.config.input_size
    grid_dim = size // encoder.patch_size
    _freeze_dinov2_pos_embed(cpu_vit, size=size, grid_dim=grid_dim)
    inter_indices = (
        encoder._resolve_intermediate_indices(cpu_vit)
        if encoder.config.feature_layers is not None
        else None
    )
    wrapper = _Dinov2OnnxWrapper(
        cpu_vit,
        grid_dim=grid_dim,
        num_prefix_tokens=encoder.num_prefix_tokens,
        embedding_dim=encoder.embedding_dim,
        inter_indices=inter_indices,
    )
    wrapper.eval()

    dummy = torch.randn(1, 3, size, size, dtype=torch.float32)
    with torch.inference_mode():
        _export_onnx_legacy_compat(
            wrapper,
            (dummy,),
            onnx_path,
            opset_version=opset_version,
            input_names=["images"],
            output_names=["global_tokens", "patch_grids"],
            dynamic_axes={
                "images": {0: "batch"},
                "global_tokens": {0: "batch"},
                "patch_grids": {0: "batch"},
            },
        )

    max_abs_diff: float | None = None
    min_cos_sim: float | None = None
    if verify_parity:
        gen = torch.Generator().manual_seed(0)
        test_in = torch.randn(2, 3, size, size, generator=gen, dtype=torch.float32)
        with torch.inference_mode():
            pt_cls, pt_grid = wrapper(test_in)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_cls, ort_grid = sess.run(None, {"images": test_in.numpy()})
        pt_cls_np = pt_cls.numpy()
        pt_grid_np = pt_grid.numpy()
        ort_cls_np = np.asarray(ort_cls, dtype=np.float32)
        ort_grid_np = np.asarray(ort_grid, dtype=np.float32)
        max_abs_diff = float(
            max(
                np.max(np.abs(pt_cls_np - ort_cls_np)),
                np.max(np.abs(pt_grid_np - ort_grid_np)),
            )
        )
        min_cos_sim = min(_cosine_min(pt_cls_np, ort_cls_np), _cosine_min(pt_grid_np, ort_grid_np))

    mean_tuple = tuple(float(v) for v in encoder._mean.detach().cpu().view(-1).tolist())
    std_tuple = tuple(float(v) for v in encoder._std.detach().cpu().view(-1).tolist())
    manifest = OnnxExportManifest(
        model_type="dinov2",
        model_name=encoder.model_name,
        onnx_filename=filename,
        opset_version=opset_version,
        input_size=size,
        patch_size=encoder.patch_size,
        embedding_dim=encoder.embedding_dim,
        layer=encoder.layer,
        mean=(mean_tuple[0], mean_tuple[1], mean_tuple[2]),
        std=(std_tuple[0], std_tuple[1], std_tuple[2]),
        normalize_embeddings=encoder.config.normalize_embeddings,
        max_abs_diff=max_abs_diff,
        min_cosine_sim=min_cos_sim,
    )
    manifest_path = output_dir / "dinov2_onnx_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return onnx_path, manifest


def export_neural_fpn_onnx(
    model: HierarchicalMaskNet,
    output_dir: Path,
    *,
    input_size: int = 256,
    opset_version: int = 17,
    filename: str = "neural_fpn.onnx",
    verify_parity: bool = True,
) -> tuple[Path, OnnxExportManifest]:
    """Export ``HierarchicalMaskNet`` to ONNX with dynamic batch size."""
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / filename
    cpu_model = _cpu_model_copy(model)
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    with torch.inference_mode():
        _export_onnx_legacy_compat(
            cpu_model,
            (dummy,),
            onnx_path,
            opset_version=opset_version,
            input_names=["images"],
            output_names=["seg_logits", "cls_logits"],
            dynamic_axes={
                "images": {0: "batch"},
                "seg_logits": {0: "batch"},
                "cls_logits": {0: "batch"},
            },
        )

    max_abs_diff: float | None = None
    if verify_parity:
        gen = torch.Generator().manual_seed(1)
        test_in = torch.randn(2, 3, input_size, input_size, generator=gen, dtype=torch.float32)
        with torch.inference_mode():
            pt_seg, pt_cls = cpu_model(test_in)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_seg, ort_cls = sess.run(None, {"images": test_in.numpy()})
        max_abs_diff = float(
            max(
                np.max(np.abs(pt_seg.numpy() - np.asarray(ort_seg, dtype=np.float32))),
                np.max(np.abs(pt_cls.numpy() - np.asarray(ort_cls, dtype=np.float32))),
            )
        )

    manifest = OnnxExportManifest(
        model_type="neural_fpn",
        model_name="hierarchical_mask_net",
        onnx_filename=filename,
        opset_version=opset_version,
        input_size=input_size,
        max_abs_diff=max_abs_diff,
    )
    (output_dir / "neural_fpn_onnx_manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return onnx_path, manifest


def export_jepa_onnx(
    predictor: HierarchicalJepaPredictor,
    output_dir: Path,
    *,
    max_context: int = 8,
    opset_version: int = 17,
    filename: str = "jepa.onnx",
    verify_parity: bool = True,
) -> tuple[Path, OnnxExportManifest]:
    """Export ``HierarchicalJepaPredictor`` to ONNX with dynamic batch and context dims."""
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / filename
    cpu_pred = _cpu_model_copy(predictor)
    emb_dim = predictor.config.embedding_dim

    parent_emb = torch.randn(1, emb_dim, dtype=torch.float32)
    context_embs = torch.randn(1, max_context, emb_dim, dtype=torch.float32)
    context_geom = torch.randn(1, max_context, 3, dtype=torch.float32)
    context_mask = torch.zeros(1, max_context, dtype=torch.bool)
    context_mask[0, max_context // 2 :] = True
    target_geom = torch.randn(1, 3, dtype=torch.float32)
    archetype_idx = torch.zeros(1, dtype=torch.long)

    with torch.inference_mode():
        _export_onnx_legacy_compat(
            cpu_pred,
            (parent_emb, context_embs, context_geom, context_mask, target_geom, archetype_idx),
            onnx_path,
            opset_version=opset_version,
            input_names=[
                "parent_emb",
                "context_embs",
                "context_geom",
                "context_mask",
                "target_geom",
                "archetype_idx",
            ],
            output_names=["pred_emb"],
            dynamic_axes={
                "parent_emb": {0: "batch"},
                "context_embs": {0: "batch", 1: "context"},
                "context_geom": {0: "batch", 1: "context"},
                "context_mask": {0: "batch", 1: "context"},
                "target_geom": {0: "batch"},
                "archetype_idx": {0: "batch"},
                "pred_emb": {0: "batch"},
            },
        )

    max_abs_diff: float | None = None
    min_cos_sim: float | None = None
    if verify_parity:
        gen = torch.Generator().manual_seed(2)
        p_t = torch.randn(2, emb_dim, generator=gen, dtype=torch.float32)
        ce_t = torch.randn(2, max_context, emb_dim, generator=gen, dtype=torch.float32)
        cg_t = torch.randn(2, max_context, 3, generator=gen, dtype=torch.float32)
        cm_t = torch.zeros(2, max_context, dtype=torch.bool)
        cm_t[:, -1] = True
        tg_t = torch.randn(2, 3, generator=gen, dtype=torch.float32)
        ai_t = torch.zeros(2, dtype=torch.long)
        with torch.inference_mode():
            pt_out = cpu_pred(p_t, ce_t, cg_t, cm_t, tg_t, ai_t).numpy()
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        (ort_out,) = sess.run(
            None,
            {
                "parent_emb": p_t.numpy(),
                "context_embs": ce_t.numpy(),
                "context_geom": cg_t.numpy(),
                "context_mask": cm_t.numpy(),
                "target_geom": tg_t.numpy(),
                "archetype_idx": ai_t.numpy(),
            },
        )
        ort_np = np.asarray(ort_out, dtype=np.float32)
        max_abs_diff = float(np.max(np.abs(pt_out - ort_np)))
        min_cos_sim = _cosine_min(pt_out, ort_np)

    manifest = OnnxExportManifest(
        model_type="jepa",
        model_name=f"jepa_{predictor.config.arch.value}",
        onnx_filename=filename,
        opset_version=opset_version,
        embedding_dim=emb_dim,
        normalize_embeddings=predictor.config.normalize_output,
        max_abs_diff=max_abs_diff,
        min_cosine_sim=min_cos_sim,
    )
    (output_dir / "jepa_onnx_manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return onnx_path, manifest
