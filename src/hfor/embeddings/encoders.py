"""Dense self-supervised visual encoders for Phase 3 (`timm` DINOv2 & offline multi-scale)."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as func
from numpy.typing import NDArray

from hfor.embeddings.types import (
    DenseFeatureOutput,
    Dinov2Config,
    EmbeddingBackend,
    EmbeddingConfig,
    MultiScalePatchConfig,
)
from hfor.runtime import detect_device

_LOGGER = logging.getLogger(__name__)


class DenseVisualEncoder(Protocol):
    """Protocol implemented by all Phase 3 dense visual encoders."""

    backend: EmbeddingBackend
    model_name: str
    embedding_dim: int
    layer: str
    patch_size: int

    def encode_batch(self, images_rgb: Sequence[NDArray[np.uint8]]) -> DenseFeatureOutput:
        """Encode a batch of ``(H, W, 3)`` RGB uint8 images into global + dense patch grids."""
        ...


def resolve_encoder_device(device: str) -> torch.device:
    """Resolve ``'auto'``, ``'cpu'``, or ``'cuda...'`` into a valid ``torch.device``."""
    if device == "auto":
        return torch.device(detect_device(prefer_cuda=True).selected_device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        msg = f"Requested CUDA device {device!r}, but torch.cuda.is_available() is False."
        raise RuntimeError(msg)
    return torch.device(device)


def _l2_normalize_np(
    arr: NDArray[np.float32],
    axis: int = -1,
    eps: float = 1e-8,
) -> NDArray[np.float32]:
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return np.asarray(arr / safe_norms, dtype=np.float32)


def _validate_rgb_batch(images_rgb: Sequence[NDArray[np.uint8]]) -> None:
    if len(images_rgb) == 0:
        msg = "images_rgb batch must contain at least one image."
        raise ValueError(msg)
    for idx, img in enumerate(images_rgb):
        if img.ndim != 3 or img.shape[2] != 3:
            msg = f"Expected (H, W, 3) RGB image at index {idx}, got shape {img.shape}."
            raise ValueError(msg)


def _resize_rgb(image_rgb: NDArray[np.uint8], target_size: int) -> NDArray[np.uint8]:
    height, width = image_rgb.shape[:2]
    if height == target_size and width == target_size:
        return image_rgb
    interp = cv2.INTER_AREA if min(height, width) > target_size else cv2.INTER_CUBIC
    resized = cv2.resize(image_rgb, (target_size, target_size), interpolation=interp)
    return np.asarray(resized, dtype=np.uint8)


def _find_local_checkpoint(model_name: str, model_dir: Path) -> Path | None:
    if not model_dir.exists():
        return None
    sanitized = model_name.replace("/", "_").replace(".", "_")
    candidates = (model_name, model_name.split(".")[0], sanitized)
    exts = (".safetensors", ".pt", ".pth", ".bin")
    for stem in candidates:
        for ext in exts:
            candidate = model_dir / f"{stem}{ext}"
            if candidate.is_file():
                return candidate
    return None


def _extract_state_dict(loaded: object) -> dict[str, torch.Tensor]:
    if isinstance(loaded, dict):
        if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
            return {
                str(k): v for k, v in loaded["state_dict"].items() if isinstance(v, torch.Tensor)
            }
        if "model" in loaded and isinstance(loaded["model"], dict):
            return {str(k): v for k, v in loaded["model"].items() if isinstance(v, torch.Tensor)}
        return {str(k): v for k, v in loaded.items() if isinstance(v, torch.Tensor)}
    msg = f"Unsupported checkpoint payload type: {type(loaded)!r}."
    raise ValueError(msg)


class TimmDinov2Encoder:
    """``timm`` DINOv2 / DINOv2-reg4 dense patch & global token encoder."""

    backend: EmbeddingBackend = EmbeddingBackend.DINOV2

    def __init__(self, config: Dinov2Config | None = None) -> None:
        self.config = config if config is not None else Dinov2Config()
        self.device = resolve_encoder_device(self.config.device)
        self.model_name = self.config.model_name
        if self.config.feature_layers is not None and self.config.layer == "final_norm":
            joined = "_".join(str(idx) for idx in self.config.feature_layers)
            self.layer = f"layers_{joined}"
        else:
            self.layer = self.config.layer

        timm_mod: Any = timm
        timm_data_mod: Any = timm.data

        resolved_ckpt: Path | None = self.config.checkpoint_path
        if resolved_ckpt is not None:
            if not resolved_ckpt.is_file():
                msg = f"DINOv2 checkpoint not found: {resolved_ckpt}"
                raise FileNotFoundError(msg)
        elif self.config.pretrained and self.config.local_files_only:
            resolved_ckpt = _find_local_checkpoint(self.config.model_name, self.config.model_dir)
            if resolved_ckpt is None:
                msg = (
                    f"Pretrained DINOv2 weights for '{self.config.model_name}' not found under "
                    f"'{self.config.model_dir}' with local_files_only=True. Mount weights under "
                    "/models:ro, pass checkpoint_path, or set pretrained=False for offline tests."
                )
                raise FileNotFoundError(msg)

        if resolved_ckpt is not None:
            if resolved_ckpt.suffix in (".pt", ".pth"):
                self.model: nn.Module = timm_mod.create_model(
                    self.config.model_name,
                    pretrained=False,
                    num_classes=0,
                    dynamic_img_size=True,
                )
                raw_payload: object = torch.load(
                    resolved_ckpt,
                    map_location="cpu",
                    weights_only=True,
                )
                self.model.load_state_dict(_extract_state_dict(raw_payload), strict=False)
            else:
                self.model = timm_mod.create_model(
                    self.config.model_name,
                    pretrained=False,
                    num_classes=0,
                    dynamic_img_size=True,
                    checkpoint_path=str(resolved_ckpt),
                )
        elif self.config.pretrained:
            self.model = timm_mod.create_model(
                self.config.model_name,
                pretrained=True,
                num_classes=0,
                dynamic_img_size=True,
            )
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.config.init_seed)
                self.model = timm_mod.create_model(
                    self.config.model_name,
                    pretrained=False,
                    num_classes=0,
                    dynamic_img_size=True,
                )

        self.model.to(self.device)
        self.model.eval()
        model_any: Any = self.model
        patch_embed = model_any.patch_embed
        raw_patch = patch_embed.patch_size
        patch_h = int(raw_patch[0]) if isinstance(raw_patch, tuple | list) else int(raw_patch)
        if self.config.input_size % patch_h != 0:
            msg = (
                f"Dinov2Config.input_size ({self.config.input_size}) must be divisible by "
                f"model patch_size ({patch_h})."
            )
            raise ValueError(msg)

        self.patch_size: int = patch_h
        self.embedding_dim: int = int(model_any.num_features)
        self.num_prefix_tokens: int = int(model_any.num_prefix_tokens)

        data_cfg = dict(timm_data_mod.resolve_model_data_config(self.model))
        mean_tuple = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
        std_tuple = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
        self._mean = torch.tensor(mean_tuple, dtype=torch.float32, device=self.device).view(
            1, 3, 1, 1
        )
        self._std = torch.tensor(std_tuple, dtype=torch.float32, device=self.device).view(
            1, 3, 1, 1
        )

        self._compiled: bool = False
        if self.config.compile_model and hasattr(torch, "compile"):
            try:
                compiled_mod = torch.compile(self.model, mode=self.config.compile_mode)
                self.model = compiled_mod  # type: ignore[assignment]
                self._compiled = True
            except Exception as exc:
                _LOGGER.warning(
                    "torch.compile failed (%s); falling back to eager execution for %s.",
                    exc,
                    self.model_name,
                )
                self._compiled = False

    def _resolve_intermediate_indices(self, model_any: Any) -> list[int]:
        layers = self.config.feature_layers
        assert layers is not None
        base_mod = getattr(model_any, "_orig_mod", model_any)
        blocks = getattr(base_mod, "blocks", None)
        if blocks is None:
            msg = (
                f"Model '{self.model_name}' does not expose transformer blocks for feature_layers."
            )
            raise RuntimeError(msg)
        n_blocks = len(blocks)
        resolved: list[int] = []
        for idx in layers:
            pos = idx + n_blocks if idx < 0 else idx
            if pos < 0 or pos >= n_blocks:
                msg = (
                    f"feature_layers index {idx} out of bounds for model '{self.model_name}' "
                    f"with {n_blocks} blocks."
                )
                raise ValueError(msg)
            resolved.append(pos)
        return resolved

    def encode_batch(self, images_rgb: Sequence[NDArray[np.uint8]]) -> DenseFeatureOutput:
        """Encode RGB images into normalized global CLS tokens and ``(B, H_p, W_p, D)`` grids."""
        _validate_rgb_batch(images_rgb)
        size = self.config.input_size
        grid_dim = size // self.patch_size
        resized = np.stack([_resize_rgb(img, size) for img in images_rgb], axis=0)

        global_chunks: list[NDArray[np.float32]] = []
        grid_chunks: list[NDArray[np.float32]] = []
        precision = self.config.cuda_precision
        if not self.config.use_fp16_on_cuda:
            precision = "fp32"
        use_amp = self.device.type == "cuda" and precision in ("fp16", "bf16")
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        model_any: Any = self.model
        inter_indices = (
            self._resolve_intermediate_indices(model_any)
            if self.config.feature_layers is not None
            else None
        )

        with torch.inference_mode():
            for start in range(0, len(resized), self.config.batch_size):
                chunk_np = resized[start : start + self.config.batch_size]
                tensor = (
                    torch.from_numpy(np.ascontiguousarray(chunk_np))
                    .to(device=self.device, dtype=torch.float32)
                    .permute(0, 3, 1, 2)
                    / 255.0
                )
                tensor = (tensor - self._mean) / self._std
                if inter_indices is not None:
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            inter_out: list[tuple[torch.Tensor, torch.Tensor]] = (
                                model_any.get_intermediate_layers(
                                    tensor,
                                    n=inter_indices,
                                    reshape=True,
                                    return_prefix_tokens=True,
                                    norm=True,
                                )
                            )
                    else:
                        inter_out = model_any.get_intermediate_layers(
                            tensor,
                            n=inter_indices,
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
                            prefix_toks[:, 0, :].float()
                            if prefix_toks.ndim == 3
                            else (prefix_toks.float())
                        )
                        cls_tok = func.normalize(cls_tok, p=2.0, dim=-1, eps=1e-8)
                        layer_grids.append(grid_f32)
                        layer_cls.append(cls_tok)
                    patch_grid = torch.stack(layer_grids, dim=0).mean(dim=0)
                    cls_tokens = torch.stack(layer_cls, dim=0).mean(dim=0)
                    if patch_grid.shape[1] != grid_dim or patch_grid.shape[2] != grid_dim:
                        msg = (
                            f"Expected patch grid ({grid_dim}, {grid_dim}) for input_size={size} "
                            f"and patch_size={self.patch_size}, got {tuple(patch_grid.shape[1:3])}."
                        )
                        raise RuntimeError(msg)
                else:
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            feats: torch.Tensor = model_any.forward_features(tensor)
                    else:
                        feats = model_any.forward_features(tensor)

                    feats_f32 = feats.float()
                    cls_tokens = feats_f32[:, 0, :]
                    patch_tokens = feats_f32[:, self.num_prefix_tokens :, :]
                    expected_tokens = grid_dim * grid_dim
                    if patch_tokens.shape[1] != expected_tokens:
                        msg = (
                            f"Expected {expected_tokens} patch tokens for input_size={size} and "
                            f"patch_size={self.patch_size}, got {patch_tokens.shape[1]}."
                        )
                        raise RuntimeError(msg)

                    patch_grid = patch_tokens.reshape(
                        patch_tokens.shape[0], grid_dim, grid_dim, self.embedding_dim
                    )
                global_chunks.append(cls_tokens.cpu().numpy().astype(np.float32))
                grid_chunks.append(patch_grid.cpu().numpy().astype(np.float32))

        global_np = np.concatenate(global_chunks, axis=0).astype(np.float32)
        grids_np = np.concatenate(grid_chunks, axis=0).astype(np.float32)
        if self.config.normalize_embeddings:
            global_np = _l2_normalize_np(global_np, axis=-1)
            grids_np = _l2_normalize_np(grids_np, axis=-1)

        return DenseFeatureOutput(
            global_tokens=global_np,
            patch_grids=grids_np,
            patch_size=self.patch_size,
            model_name=self.model_name,
            layer=self.layer,
        )


class MultiScalePatchEncoder:
    """Zero-download deterministic PyTorch dense color, texture, and micro-defect encoder."""

    backend: EmbeddingBackend = EmbeddingBackend.MULTISCALE_PATCH

    def __init__(self, config: MultiScalePatchConfig | None = None) -> None:
        self.config = config if config is not None else MultiScalePatchConfig()
        self.device = resolve_encoder_device(self.config.device)
        self.model_name = f"multiscale_patch_p{self.config.patch_size}_d{self.config.embedding_dim}"
        self.layer = "multiscale_pyramid"
        self.patch_size = self.config.patch_size
        self.embedding_dim = self.config.embedding_dim

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=self.device,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
            device=self.device,
        ).view(1, 1, 3, 3)
        laplacian = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
            device=self.device,
        ).view(1, 1, 3, 3)

        self._sobel_x = sobel_x
        self._sobel_y = sobel_y
        self._laplacian = laplacian

        # Raw pixel feature count = 15 channels -> mean, std, peak, contrast (60)
        raw_cell_dim = 60
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.projection_seed)
            if raw_cell_dim >= self.embedding_dim:
                mat = torch.randn(raw_cell_dim, raw_cell_dim, dtype=torch.float32)
                q_mat, _ = torch.linalg.qr(mat)
                proj = q_mat[:, : self.embedding_dim] * math.sqrt(float(raw_cell_dim))
            else:
                # Orthonormal rows across raw_cell_dim blocks when expanding embedding_dim.
                blocks = math.ceil(self.embedding_dim / raw_cell_dim)
                cols: list[torch.Tensor] = []
                for _ in range(blocks):
                    mat = torch.randn(raw_cell_dim, raw_cell_dim, dtype=torch.float32)
                    q_mat, _ = torch.linalg.qr(mat)
                    cols.append(q_mat)
                proj = torch.cat(cols, dim=1)[:, : self.embedding_dim] / math.sqrt(float(blocks))

        self._cell_proj = proj.to(self.device)

    def _compute_pixel_channels(self, rgb: torch.Tensor) -> torch.Tensor:
        """Compute 15 appearance, normalized chroma, gradient, and scratch channels."""
        r = rgb[:, 0:1]
        g = rgb[:, 1:2]
        b = rgb[:, 2:3]

        luma = 0.299 * r + 0.587 * g + 0.114 * b
        rg_opp = r - g
        by_opp = 0.5 * (r + g) - b
        chroma_denom = luma + 0.12
        rg_norm = rg_opp / chroma_denom
        by_norm = by_opp / chroma_denom

        gx = func.conv2d(luma, self._sobel_x, padding=1)
        gy = func.conv2d(luma, self._sobel_y, padding=1)
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        # 4 orientation energy channels (0, 45, 90, 135 deg) sensitive to texture grain & scratches
        abs_gx = torch.abs(gx)
        abs_gy = torch.abs(gy)
        diag_pos = torch.abs(gx + gy) * 0.70710677
        diag_neg = torch.abs(gx - gy) * 0.70710677

        # High-frequency micro-defect channels (dilated Laplacian + 5x5 high-pass peak)
        lap = torch.abs(func.conv2d(luma, self._laplacian, padding=1))
        lap_dilated = func.max_pool2d(lap, kernel_size=5, stride=1, padding=2)
        local_bg = func.avg_pool2d(rgb, kernel_size=5, stride=1, padding=2)
        high_pass = torch.mean(torch.abs(rgb - local_bg), dim=1, keepdim=True)
        high_pass_dilated = func.max_pool2d(high_pass, kernel_size=5, stride=1, padding=2)

        return torch.cat(
            [
                rgb - 0.5,
                luma - 0.5,
                rg_opp,
                by_opp,
                rg_norm,
                by_norm,
                grad_mag,
                abs_gx,
                abs_gy,
                diag_pos,
                diag_neg,
                lap_dilated,
                high_pass_dilated,
            ],
            dim=1,
        )

    def _encode_chunk(self, chunk_np: NDArray[np.uint8]) -> tuple[torch.Tensor, torch.Tensor]:
        batch = (
            torch.from_numpy(np.ascontiguousarray(chunk_np))
            .to(device=self.device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
            / 255.0
        )
        channels = self._compute_pixel_channels(batch)
        bsz, ch, height, width = channels.shape
        ps = self.patch_size
        h_p = height // ps
        w_p = width // ps

        # Reshape into (B, C, H_p, ps, W_p, ps) -> (B, C, H_p, W_p, ps*ps)
        cells = (
            channels.reshape(bsz, ch, h_p, ps, w_p, ps)
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(bsz, ch, h_p, w_p, ps * ps)
        )
        cell_mean = cells.mean(dim=-1)
        cell_std = cells.std(dim=-1, unbiased=False)
        cell_peak = torch.abs(cells - cell_mean.unsqueeze(-1)).amax(dim=-1)

        # Compare each cell mean with its 3x3 neighborhood average to spot localized stains.
        nbr_mean = func.avg_pool2d(cell_mean, kernel_size=3, stride=1, padding=1)
        cell_contrast = cell_mean - nbr_mean

        # Weight localized micro-defect channels higher so tiny scratches aren't drowned out.
        raw_grid = torch.cat(
            [cell_mean * 1.2, cell_std * 2.0, cell_peak * 2.8, cell_contrast * 1.8],
            dim=1,
        )
        raw_grid = raw_grid.permute(0, 2, 3, 1).contiguous()
        projected = torch.matmul(raw_grid, self._cell_proj)

        mean_global = projected.mean(dim=(1, 2))
        max_global = projected.amax(dim=(1, 2))
        global_tok = 0.7 * mean_global + 0.3 * max_global
        return global_tok, projected

    def encode_batch(self, images_rgb: Sequence[NDArray[np.uint8]]) -> DenseFeatureOutput:
        """Encode RGB images into global + dense multi-scale appearance/texture patch grids."""
        _validate_rgb_batch(images_rgb)
        size = self.config.input_size
        resized = np.stack([_resize_rgb(img, size) for img in images_rgb], axis=0)

        global_chunks: list[NDArray[np.float32]] = []
        grid_chunks: list[NDArray[np.float32]] = []
        with torch.inference_mode():
            for start in range(0, len(resized), self.config.batch_size):
                chunk_np = resized[start : start + self.config.batch_size]
                global_tok, patch_grid = self._encode_chunk(chunk_np)
                global_chunks.append(global_tok.cpu().numpy().astype(np.float32))
                grid_chunks.append(patch_grid.cpu().numpy().astype(np.float32))

        global_np = np.concatenate(global_chunks, axis=0).astype(np.float32)
        grids_np = np.concatenate(grid_chunks, axis=0).astype(np.float32)
        if self.config.normalize_embeddings:
            global_np = _l2_normalize_np(global_np, axis=-1)
            grids_np = _l2_normalize_np(grids_np, axis=-1)

        return DenseFeatureOutput(
            global_tokens=global_np,
            patch_grids=grids_np,
            patch_size=self.patch_size,
            model_name=self.model_name,
            layer=self.layer,
        )


def cache_dinov2_weights(
    model_name: str = "vit_small_patch14_dinov2.lvd142m",
    output_dir: Path = Path("/models"),
    *,
    overwrite: bool = False,
) -> Path:
    """Download a pretrained ``timm`` DINOv2 model once and save a ``weights_only=True`` ``.pt``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{model_name}.pt"
    if out_path.is_file() and not overwrite:
        return out_path

    timm_mod: Any = timm
    model: nn.Module = timm_mod.create_model(
        model_name,
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    )
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": cpu_state, "model_name": model_name}, out_path)
    return out_path


def build_encoder(config: EmbeddingConfig | None = None) -> DenseVisualEncoder:
    """Construct the configured ``DenseVisualEncoder`` instance."""
    cfg = config if config is not None else EmbeddingConfig()
    if cfg.backend == EmbeddingBackend.DINOV2:
        return TimmDinov2Encoder(cfg.dinov2)
    if cfg.backend == EmbeddingBackend.MULTISCALE_PATCH:
        return MultiScalePatchEncoder(cfg.multiscale_patch)
    msg = f"Unsupported embedding backend: {cfg.backend!r}."
    raise ValueError(msg)
