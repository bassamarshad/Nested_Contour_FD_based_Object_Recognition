"""PyTorch JEPA latent predictor, training loop, calibration, and S_JEPA scoring."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as func
from numpy.typing import NDArray

from hfor.embeddings.extractor import HierarchicalEmbeddingExtractor, build_embedding_ref
from hfor.embeddings.types import EmbeddingConfig, NodeEmbedding, ObjectEmbeddingBundle
from hfor.jepa.types import (
    ArchetypeJepaCalibration,
    JepaConfig,
    JepaManifest,
    JepaPredictorArch,
    JepaTrainConfig,
    JepaTrainMetrics,
    NodeJepaScore,
    ObjectJepaScoreResult,
)
from hfor.localization.canonicalize import project_canonical_heatmap_to_image
from hfor.localization.neural_localizer import resolve_torch_device
from hfor.localization.types import CanonicalParentCrop, LocalizedObjectResult
from hfor.memory_bank.coreset import match_nodes_to_slots
from hfor.memory_bank.types import CalibrationStats, SlotPrototypeMeta
from hfor.schema.graph import (
    SCHEMA_VERSION,
    HierarchyGraph,
    HierarchyNode,
    JepaResidual,
    Point2D,
    StatisticalScores,
)


@dataclass(frozen=True)
class _JepaExample:
    object_class: str
    bundle_id: str
    source_image_id: str
    node_id: str
    slot_id: str | None
    depth: int
    parent_emb: NDArray[np.float32]
    context_embs: NDArray[np.float32]
    context_geom: NDArray[np.float32]
    context_node_ids: tuple[str, ...]
    target_geom: NDArray[np.float32]
    target_emb: NDArray[np.float32]


def _l2_normalize_np(vec: NDArray[np.float32], eps: float = 1e-8) -> NDArray[np.float32]:
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.asarray(vec, dtype=np.float32)
    return np.asarray(vec / norm, dtype=np.float32)


def _compute_jepa_calibration_stats(
    residuals: Sequence[float],
    *,
    sample_count: int,
    config: JepaTrainConfig,
) -> CalibrationStats:
    arr = np.asarray(list(residuals), dtype=np.float32)
    valid = arr[arr >= 0.0]
    min_thresh = max(config.min_calibration_scale * config.threshold_margin, 1e-4)
    if valid.size == 0:
        return CalibrationStats(
            sample_count=sample_count,
            vector_count=0,
            median=0.0,
            mad=0.0,
            mean=0.0,
            std=0.0,
            p95=0.0,
            p99=0.0,
            threshold=min_thresh,
        )

    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)))
    mean = float(np.mean(valid))
    std = float(np.std(valid))
    p95 = float(np.quantile(valid, 0.95))
    p99 = float(np.quantile(valid, 0.99))
    q_val = float(np.quantile(valid, config.calibration_quantile))
    robust_scale = max(1.4826 * mad, config.min_calibration_scale)
    threshold = (
        max(q_val, median + 2.5 * robust_scale, config.min_calibration_scale)
        * config.threshold_margin
    )
    threshold = min(threshold, 1.80)
    return CalibrationStats(
        sample_count=sample_count,
        vector_count=int(valid.size),
        median=median,
        mad=mad,
        mean=mean,
        std=std,
        p95=p95,
        p99=p99,
        threshold=max(threshold, min_thresh),
    )


def _merge_calibration_stats(
    primary: CalibrationStats,
    secondary: CalibrationStats,
) -> CalibrationStats:
    """Keep out-of-sample statistics while guarding threshold against under-calibration."""
    return primary.model_copy(update={"threshold": max(primary.threshold, secondary.threshold)})


class _FourierPosEncoder(nn.Module):
    """Multi-frequency sinusoidal positional encoding for canonical ``(dx, dy, depth)``."""

    def __init__(self, num_freqs: int, hidden_dim: int) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        freqs = torch.pow(2.0, torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = 3 + 4 * num_freqs
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, geom: torch.Tensor) -> torch.Tensor:
        freqs = self.freqs
        assert isinstance(freqs, torch.Tensor)
        dx = geom[..., 0:1] * freqs
        dy = geom[..., 1:2] * freqs
        encoded = torch.cat(
            (geom, torch.sin(dx), torch.cos(dx), torch.sin(dy), torch.cos(dy)),
            dim=-1,
        )
        out: torch.Tensor = self.proj(encoded)
        return out


class _CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention block querying context part embeddings."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.drop_ffn = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        context_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(context)
        attn_out, _ = self.attn(
            q_norm,
            kv_norm,
            kv_norm,
            key_padding_mask=context_key_padding_mask,
            need_weights=False,
        )
        x = query + self.drop_attn(attn_out)
        ffn_out = self.ffn(self.norm_ffn(x))
        out: torch.Tensor = x + self.drop_ffn(ffn_out)
        return out


class HierarchicalJepaPredictor(nn.Module):
    """PyTorch JEPA predictor mapping ``(z_parent, z_context, delta_p) -> z_hat_child``."""

    def __init__(self, config: JepaConfig, *, num_archetypes: int) -> None:
        super().__init__()
        self.config = config
        self.num_archetypes = max(num_archetypes, 1)
        h_dim = config.hidden_dim

        self.context_proj = nn.Linear(config.embedding_dim, h_dim)
        self.context_pos = _FourierPosEncoder(config.pos_encoding_freqs, h_dim)
        self.context_norm = nn.LayerNorm(h_dim)

        self.parent_proj = nn.Linear(config.embedding_dim, h_dim)
        self.target_pos = _FourierPosEncoder(config.pos_encoding_freqs, h_dim)
        self.archetype_emb = nn.Embedding(self.num_archetypes + 1, h_dim)
        self.query_norm = nn.LayerNorm(h_dim)

        self.blocks = nn.ModuleList()
        self.mlp_head: nn.Sequential | None = None

        if config.arch == JepaPredictorArch.TRANSFORMER:
            for _ in range(config.num_layers):
                self.blocks.append(
                    _CrossAttentionBlock(
                        hidden_dim=h_dim,
                        num_heads=config.num_heads,
                        ffn_dim=config.ffn_dim,
                        dropout=config.dropout,
                    )
                )
            self.out_proj: nn.Module = nn.Sequential(
                nn.LayerNorm(h_dim),
                nn.Linear(h_dim, config.embedding_dim),
            )
        else:
            self.mlp_head = nn.Sequential(
                nn.Linear(h_dim * 4, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(h_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(h_dim, config.embedding_dim),
            )
            self.out_proj = nn.Identity()

    def forward(
        self,
        parent_emb: torch.Tensor,
        context_embs: torch.Tensor,
        context_geom: torch.Tensor,
        context_mask: torch.Tensor,
        target_geom: torch.Tensor,
        archetype_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Predict child latent embeddings from parent, sibling context, and pose."""
        ctx_tokens = self.context_norm(
            self.context_proj(context_embs) + self.context_pos(context_geom)
        )
        parent_tok = self.parent_proj(parent_emb)
        tgt_pos = self.target_pos(target_geom)
        arch_tok = self.archetype_emb(archetype_idx)

        if self.config.arch == JepaPredictorArch.TRANSFORMER:
            query = self.query_norm(parent_tok + tgt_pos + arch_tok).unsqueeze(1)
            for block in self.blocks:
                query = block(query, ctx_tokens, context_mask)
            raw_pred: torch.Tensor = self.out_proj(query.squeeze(1))
        else:
            assert self.mlp_head is not None
            valid_weights = (~context_mask).to(ctx_tokens.dtype).unsqueeze(-1)
            denom = valid_weights.sum(dim=1).clamp(min=1.0)
            ctx_pool = (ctx_tokens * valid_weights).sum(dim=1) / denom
            fused = torch.cat((parent_tok, ctx_pool, tgt_pos, arch_tok), dim=-1)
            raw_pred = self.mlp_head(fused)

        if self.config.normalize_output:
            return func.normalize(raw_pred, p=2, dim=-1)
        return raw_pred


def compute_jepa_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    config: JepaTrainConfig,
) -> torch.Tensor:
    """Compute Smooth-L1 + Cosine + VICReg variance/covariance latent prediction loss."""
    smooth_l1 = func.smooth_l1_loss(pred, target)
    cosine = (1.0 - func.cosine_similarity(pred, target, dim=-1)).mean()
    loss = config.smooth_l1_weight * smooth_l1 + config.cosine_weight * cosine

    batch_size, dim = pred.shape
    if batch_size >= 2 and (config.vicreg_var_weight > 0.0 or config.vicreg_cov_weight > 0.0):
        target_std = target.detach().std(dim=0, unbiased=False).clamp(min=1e-3)
        pred_std = torch.sqrt(pred.var(dim=0, unbiased=False) + 1e-6)
        var_loss = func.relu(target_std - pred_std).mean()

        centered = pred - pred.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / float(batch_size - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / float(dim)

        loss = loss + config.vicreg_var_weight * var_loss + config.vicreg_cov_weight * cov_loss

    return loss


def _bundle_to_examples(bundle: ObjectEmbeddingBundle) -> list[_JepaExample]:
    sorted_nodes = sorted(bundle.node_embeddings.values(), key=lambda n: n.node_id)
    if len(sorted_nodes) <= 1:
        return []

    examples: list[_JepaExample] = []
    parent_vec = bundle.parent_embedding.vector.astype(np.float32)

    for target in sorted_nodes:
        if target.node_id == bundle.parent_node_id:
            continue
        ctx_nodes = [n for n in sorted_nodes if n.node_id != target.node_id]
        if not ctx_nodes:
            ctx_nodes = [bundle.parent_embedding]
        ctx_embs = np.stack([n.vector for n in ctx_nodes], axis=0).astype(np.float32)
        ctx_geom = np.array(
            [[n.relative_center.x, n.relative_center.y, float(n.depth) / 4.0] for n in ctx_nodes],
            dtype=np.float32,
        )
        tgt_geom = np.array(
            [target.relative_center.x, target.relative_center.y, float(target.depth) / 4.0],
            dtype=np.float32,
        )
        examples.append(
            _JepaExample(
                object_class=bundle.object_class,
                bundle_id=bundle.graph_id,
                source_image_id=bundle.source_image_id,
                node_id=target.node_id,
                slot_id=target.slot_id,
                depth=target.depth,
                parent_emb=parent_vec,
                context_embs=ctx_embs,
                context_geom=ctx_geom,
                context_node_ids=tuple(n.node_id for n in ctx_nodes),
                target_geom=tgt_geom,
                target_emb=target.vector.astype(np.float32),
            )
        )
    return examples


def _collate_examples(
    examples: Sequence[_JepaExample],
    *,
    arch_to_idx: dict[str, int],
    unknown_arch_idx: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    batch_size = len(examples)
    dim = examples[0].parent_emb.shape[0]
    max_k = max(ex.context_embs.shape[0] for ex in examples)

    parent_arr = np.stack([ex.parent_emb for ex in examples], axis=0).astype(np.float32)
    ctx_emb_arr = np.zeros((batch_size, max_k, dim), dtype=np.float32)
    ctx_geom_arr = np.zeros((batch_size, max_k, 3), dtype=np.float32)
    ctx_mask_arr = np.ones((batch_size, max_k), dtype=bool)
    tgt_geom_arr = np.stack([ex.target_geom for ex in examples], axis=0).astype(np.float32)
    tgt_emb_arr = np.stack([ex.target_emb for ex in examples], axis=0).astype(np.float32)
    arch_arr = np.array(
        [arch_to_idx.get(ex.object_class, unknown_arch_idx) for ex in examples],
        dtype=np.int64,
    )

    for idx, ex in enumerate(examples):
        k = ex.context_embs.shape[0]
        ctx_emb_arr[idx, :k] = ex.context_embs
        ctx_geom_arr[idx, :k] = ex.context_geom
        ctx_mask_arr[idx, :k] = False

    return (
        torch.from_numpy(parent_arr).to(device),
        torch.from_numpy(ctx_emb_arr).to(device),
        torch.from_numpy(ctx_geom_arr).to(device),
        torch.from_numpy(ctx_mask_arr).to(device),
        torch.from_numpy(tgt_geom_arr).to(device),
        torch.from_numpy(arch_arr).to(device),
        torch.from_numpy(tgt_emb_arr).to(device),
    )


def _infer_archetype_slots(
    bundles: Sequence[ObjectEmbeddingBundle],
    *,
    geometry_tolerance: float,
) -> tuple[dict[str, SlotPrototypeMeta], dict[tuple[str, str], str]]:
    """Build per-archetype ``SlotPrototypeMeta`` and map ``(graph_id, node_id) -> slot_id``."""
    slot_entries: dict[str, list[NodeEmbedding]] = {}
    node_to_slot: dict[tuple[str, str], str] = {}

    has_explicit = any(
        n.slot_id is not None
        for b in bundles
        for n in b.node_embeddings.values()
        if n.node_id != b.parent_node_id
    )
    if has_explicit:
        for bundle in bundles:
            for node in bundle.node_embeddings.values():
                if node.node_id == bundle.parent_node_id:
                    continue
                sid = node.slot_id or f"depth_{node.depth}_{node.class_label}"
                slot_entries.setdefault(sid, []).append(node)
                node_to_slot[(bundle.graph_id, node.node_id)] = sid
    else:
        seed_bundle = max(bundles, key=lambda b: len(b.node_embeddings))
        seed_metas: dict[str, SlotPrototypeMeta] = {}
        depth_counters: dict[int, int] = {}
        for node in sorted(seed_bundle.node_embeddings.values(), key=lambda n: n.node_id):
            if node.node_id == seed_bundle.parent_node_id:
                continue
            idx = depth_counters.get(node.depth, 0)
            depth_counters[node.depth] = idx + 1
            sid = f"slot_d{node.depth}_{idx}"
            seed_metas[sid] = SlotPrototypeMeta(
                slot_id=sid,
                depth=node.depth,
                class_label=node.class_label,
                mean_relative_center=node.relative_center,
                sample_count=1,
            )
        for bundle in bundles:
            child_nodes = [
                n for n in bundle.node_embeddings.values() if n.node_id != bundle.parent_node_id
            ]
            assigned = match_nodes_to_slots(
                child_nodes,
                seed_metas,
                geometry_tolerance=geometry_tolerance,
            )
            for node in child_nodes:
                assigned_sid = assigned.get(node.node_id)
                if assigned_sid is not None:
                    slot_entries.setdefault(assigned_sid, []).append(node)
                    node_to_slot[(bundle.graph_id, node.node_id)] = assigned_sid

    slot_metas: dict[str, SlotPrototypeMeta] = {}
    for sid, items in sorted(slot_entries.items()):
        rep = items[0]
        mean_x = float(np.mean([n.relative_center.x for n in items]))
        mean_y = float(np.mean([n.relative_center.y for n in items]))
        slot_metas[sid] = SlotPrototypeMeta(
            slot_id=sid,
            depth=rep.depth,
            class_label=rep.class_label,
            mean_relative_center=Point2D(x=mean_x, y=mean_y),
            sample_count=len(items),
        )
    return slot_metas, node_to_slot


def _fit_predictor_weights(
    examples: Sequence[_JepaExample],
    *,
    jepa_config: JepaConfig,
    train_config: JepaTrainConfig,
    arch_to_idx: dict[str, int],
    device: torch.device,
) -> tuple[HierarchicalJepaPredictor, float]:
    torch.manual_seed(train_config.seed)
    np_rng = np.random.default_rng(train_config.seed)

    model = HierarchicalJepaPredictor(jepa_config, num_archetypes=len(arch_to_idx)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(train_config.epochs, 1),
        eta_min=train_config.learning_rate * 0.05,
    )

    n_total = len(examples)
    batch_size = min(train_config.batch_size, n_total)
    final_loss = 0.0

    model.train()
    for _ in range(train_config.epochs):
        perm = np_rng.permutation(n_total)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, n_total, batch_size):
            batch_idx = perm[start : start + batch_size]
            batch = [examples[int(i)] for i in batch_idx]
            (
                parent_emb,
                ctx_embs,
                ctx_geom,
                ctx_mask,
                tgt_geom,
                arch_idx,
                tgt_emb,
            ) = _collate_examples(
                batch,
                arch_to_idx=arch_to_idx,
                unknown_arch_idx=len(arch_to_idx),
                device=device,
            )
            if train_config.input_noise_std > 0.0:
                parent_in = parent_emb + torch.randn_like(parent_emb) * train_config.input_noise_std
                ctx_in = ctx_embs + torch.randn_like(ctx_embs) * train_config.input_noise_std
                if jepa_config.normalize_output:
                    parent_in = func.normalize(parent_in, p=2, dim=-1)
                    ctx_in = func.normalize(ctx_in, p=2, dim=-1)
            else:
                parent_in = parent_emb
                ctx_in = ctx_embs

            optimizer.zero_grad(set_to_none=True)
            pred = model(parent_in, ctx_in, ctx_geom, ctx_mask, tgt_geom, arch_idx)
            loss = compute_jepa_loss(pred, tgt_emb, config=train_config)
            loss_dyn: Any = loss
            loss_dyn.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            epoch_loss += float(loss.detach().cpu().item())
            steps += 1
        scheduler.step()
        final_loss = epoch_loss / max(steps, 1)

    model.eval()
    return model, final_loss


def _evaluate_examples(
    model: HierarchicalJepaPredictor,
    examples: Sequence[_JepaExample],
    *,
    arch_to_idx: dict[str, int],
    device: torch.device,
    train_config: JepaTrainConfig,
) -> tuple[float, NDArray[np.float32], NDArray[np.float32]]:
    if not examples:
        empty = np.empty(0, dtype=np.float32)
        return 0.0, empty, empty

    model.eval()
    l2_list: list[NDArray[np.float32]] = []
    cos_list: list[NDArray[np.float32]] = []
    total_loss = 0.0
    batches = 0
    batch_size = max(train_config.batch_size, 64)

    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            (
                parent_emb,
                ctx_embs,
                ctx_geom,
                ctx_mask,
                tgt_geom,
                arch_idx,
                tgt_emb,
            ) = _collate_examples(
                batch,
                arch_to_idx=arch_to_idx,
                unknown_arch_idx=len(arch_to_idx),
                device=device,
            )
            pred = model(parent_emb, ctx_embs, ctx_geom, ctx_mask, tgt_geom, arch_idx)
            loss = compute_jepa_loss(pred, tgt_emb, config=train_config)
            total_loss += float(loss.detach().cpu().item())
            batches += 1

            l2 = torch.linalg.vector_norm(pred - tgt_emb, dim=-1)
            cos = torch.clamp(1.0 - func.cosine_similarity(pred, tgt_emb, dim=-1), min=0.0, max=2.0)
            l2_list.append(l2.detach().cpu().numpy().astype(np.float32))
            cos_list.append(cos.detach().cpu().numpy().astype(np.float32))

    return (
        total_loss / max(batches, 1),
        np.concatenate(l2_list, axis=0),
        np.concatenate(cos_list, axis=0),
    )


def _build_calibrations_from_residuals(
    bundles: Sequence[ObjectEmbeddingBundle],
    examples: Sequence[_JepaExample],
    l2_residuals: NDArray[np.float32],
    *,
    slot_metas_by_arch: dict[str, dict[str, SlotPrototypeMeta]],
    train_config: JepaTrainConfig,
) -> dict[str, ArchetypeJepaCalibration]:
    bundles_by_cls: dict[str, list[ObjectEmbeddingBundle]] = {}
    for bundle in bundles:
        bundles_by_cls.setdefault(bundle.object_class, []).append(bundle)

    ex_by_cls: dict[str, list[tuple[_JepaExample, float]]] = {}
    for ex, res in zip(examples, l2_residuals.tolist(), strict=True):
        ex_by_cls.setdefault(ex.object_class, []).append((ex, float(res)))

    calibrations: dict[str, ArchetypeJepaCalibration] = {}
    for obj_cls, cls_bundles in sorted(bundles_by_cls.items()):
        slot_metas = slot_metas_by_arch[obj_cls]
        slot_residuals: dict[str, list[float]] = {sid: [] for sid in slot_metas}
        depth_residuals: dict[str, list[float]] = {}
        global_residuals: list[float] = []

        bundle_lookup = {b.graph_id: b for b in cls_bundles}
        node_to_slot: dict[tuple[str, str], str] = {}
        for b in cls_bundles:
            child_nodes = [n for n in b.node_embeddings.values() if n.node_id != b.parent_node_id]
            assigned = match_nodes_to_slots(
                child_nodes,
                slot_metas,
                geometry_tolerance=train_config.geometry_tolerance,
            )
            for nid, sid in assigned.items():
                if sid is not None:
                    node_to_slot[(b.graph_id, nid)] = sid

        for ex, res in ex_by_cls.get(obj_cls, ()):
            global_residuals.append(res)
            depth_residuals.setdefault(str(ex.depth), []).append(res)
            matched_sid = node_to_slot.get((ex.bundle_id, ex.node_id))
            if matched_sid is not None and matched_sid in slot_residuals:
                slot_residuals[matched_sid].append(res)
            elif ex.slot_id is not None and ex.slot_id in slot_residuals:
                slot_residuals[ex.slot_id].append(res)
            elif ex.bundle_id in bundle_lookup:
                # Best-effort fallback to global residuals when slot assignment missed
                pass

        n_samples = len(cls_bundles)
        global_stats = _compute_jepa_calibration_stats(
            global_residuals,
            sample_count=n_samples,
            config=train_config,
        )
        slot_stats: dict[str, CalibrationStats] = {}
        for sid, vals in sorted(slot_residuals.items()):
            st = _compute_jepa_calibration_stats(
                vals if vals else global_residuals,
                sample_count=n_samples,
                config=train_config,
            )
            if len(vals) < 6:
                bounded_floor = min(global_stats.p95 * 1.15, 0.35)
                st = st.model_copy(update={"threshold": max(st.threshold, bounded_floor)})
            slot_stats[sid] = st
        depth_stats = {
            d_key: _compute_jepa_calibration_stats(
                vals,
                sample_count=n_samples,
                config=train_config,
            )
            for d_key, vals in sorted(depth_residuals.items())
        }
        calibrations[obj_cls] = ArchetypeJepaCalibration(
            object_class=obj_cls,
            sample_count=n_samples,
            slot_metas=slot_metas,
            slot_stats=slot_stats,
            depth_stats=depth_stats,
            global_stats=global_stats,
        )
    return calibrations


class JepaPredictorRunner:
    """High-level Phase 4 JEPA latent predictor runner for scoring and persistence."""

    def __init__(
        self,
        model: HierarchicalJepaPredictor,
        manifest: JepaManifest,
        *,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.manifest = manifest
        self.device = (
            device if device is not None else resolve_torch_device(manifest.jepa_config.device)
        )
        self.model.to(self.device)
        self.model.eval()
        self._arch_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(manifest.archetype_vocab)
        }
        self._unknown_arch_idx = len(manifest.archetype_vocab)

    def score_bundle(
        self,
        bundle: ObjectEmbeddingBundle,
        *,
        canonical_crop: CanonicalParentCrop | None = None,
        image_size: tuple[int, int] | None = None,
        include_predicted_ref: bool = False,
    ) -> ObjectJepaScoreResult:
        """Score all non-root nodes in ``bundle`` using contextual JEPA predictions."""
        if bundle.dim != self.manifest.dim:
            msg = f"Embedding dim mismatch: expected {self.manifest.dim}, got {bundle.dim}."
            raise ValueError(msg)

        examples = _bundle_to_examples(bundle)
        if not examples:
            empty_c: NDArray[np.float32] | None = None
            empty_i: NDArray[np.float32] | None = None
            if canonical_crop is not None:
                c_size = canonical_crop.transform.canvas_size
                empty_c = np.zeros((c_size, c_size), dtype=np.float32)
                if image_size is not None:
                    empty_i = np.zeros((image_size[1], image_size[0]), dtype=np.float32)
            return ObjectJepaScoreResult(
                graph_id=bundle.graph_id,
                source_image_id=bundle.source_image_id,
                object_class=bundle.object_class,
                predictor_name=self.manifest.jepa_config.predictor_name,
                node_scores={},
                max_jepa_score=0.0,
                mean_jepa_score=0.0,
                is_anomalous=False,
                canonical_jepa_map=empty_c,
                image_jepa_map=empty_i,
            )

        calibration = self.manifest.calibrations.get(bundle.object_class)
        slot_assignments: dict[str, str | None] = {}
        if calibration is not None and calibration.slot_metas:
            child_nodes = [
                n for n in bundle.node_embeddings.values() if n.node_id != bundle.parent_node_id
            ]
            slot_assignments = match_nodes_to_slots(
                child_nodes,
                calibration.slot_metas,
                geometry_tolerance=self.manifest.train_config.geometry_tolerance,
            )

        (
            parent_emb,
            ctx_embs,
            ctx_geom,
            ctx_mask,
            tgt_geom,
            arch_idx,
            tgt_emb,
        ) = _collate_examples(
            examples,
            arch_to_idx=self._arch_to_idx,
            unknown_arch_idx=self._unknown_arch_idx,
            device=self.device,
        )

        use_amp = self.device.type == "cuda" and self.manifest.jepa_config.use_fp16_on_cuda
        with torch.inference_mode():
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred = self.model(parent_emb, ctx_embs, ctx_geom, ctx_mask, tgt_geom, arch_idx)
            else:
                pred = self.model(parent_emb, ctx_embs, ctx_geom, ctx_mask, tgt_geom, arch_idx)

        pred_np = pred.float().detach().cpu().numpy().astype(np.float32)
        tgt_np = tgt_emb.float().detach().cpu().numpy().astype(np.float32)

        min_scale = self.manifest.train_config.min_calibration_scale
        fallback_stats = CalibrationStats(
            sample_count=1,
            vector_count=1,
            median=0.0,
            mad=0.0,
            mean=0.0,
            std=0.0,
            p95=0.0,
            p99=0.0,
            threshold=max(min_scale * self.manifest.train_config.threshold_margin, 1e-4),
        )

        node_scores: dict[str, NodeJepaScore] = {}
        for row_idx, ex in enumerate(examples):
            pred_vec = pred_np[row_idx]
            tgt_vec = tgt_np[row_idx]
            l2_res = float(np.linalg.norm(tgt_vec - pred_vec))
            denom_norm = float(np.linalg.norm(tgt_vec) * np.linalg.norm(pred_vec)) + 1e-8
            cos_dist = float(np.clip(1.0 - float(np.dot(tgt_vec, pred_vec)) / denom_norm, 0.0, 2.0))

            matched_sid = slot_assignments.get(ex.node_id)
            if calibration is not None:
                if matched_sid is not None and matched_sid in calibration.slot_stats:
                    stats = calibration.slot_stats[matched_sid]
                elif str(ex.depth) in calibration.depth_stats:
                    stats = calibration.depth_stats[str(ex.depth)]
                else:
                    stats = calibration.global_stats
            else:
                stats = fallback_stats

            thresh = max(stats.threshold, min_scale)
            norm_score = max(0.0, l2_res / thresh)
            robust_scale = max(1.4826 * stats.mad, stats.std, min_scale)
            robust_z = max(0.0, (l2_res - stats.median) / robust_scale)

            pred_ref = (
                build_embedding_ref(
                    pred_vec,
                    model_name=self.manifest.jepa_config.predictor_name,
                    layer="jepa_pred",
                    index_key=f"{bundle.graph_id}:{ex.node_id}:jepa_pred",
                    inline_vector=True,
                )
                if include_predicted_ref
                else None
            )

            node_scores[ex.node_id] = NodeJepaScore(
                node_id=ex.node_id,
                matched_slot_id=matched_sid,
                l2_residual=l2_res,
                cosine_distance=cos_dist,
                jepa_residual_score=norm_score,
                robust_z=robust_z,
                threshold=thresh,
                is_anomalous=norm_score >= 1.0,
                context_node_ids=ex.context_node_ids,
                predicted_embedding_ref=pred_ref,
            )

        scores_vals = [s.jepa_residual_score for s in node_scores.values()]
        max_score = max(scores_vals, default=0.0)
        mean_score = float(np.mean(scores_vals)) if scores_vals else 0.0
        is_anomalous = any(s.is_anomalous for s in node_scores.values())

        canonical_map: NDArray[np.float32] | None = None
        image_map: NDArray[np.float32] | None = None
        if canonical_crop is not None:
            c_size = canonical_crop.transform.canvas_size
            parent_mask = canonical_crop.canonical_parent_mask > 0
            canonical_map = np.zeros((c_size, c_size), dtype=np.float32)
            sorted_children = sorted(
                (n for n in bundle.node_embeddings.values() if n.node_id in node_scores),
                key=lambda n: n.depth,
            )
            for child_emb in sorted_children:
                cmask = canonical_crop.canonical_child_masks.get(child_emb.node_id)
                if cmask is None:
                    continue
                val = float(node_scores[child_emb.node_id].jepa_residual_score)
                fg = cmask > 0
                canonical_map[fg] = np.maximum(canonical_map[fg], val)
            canonical_map[~parent_mask] = 0.0
            if image_size is not None:
                image_map = project_canonical_heatmap_to_image(
                    canonical_map,
                    canonical_crop.transform,
                    image_width=image_size[0],
                    image_height=image_size[1],
                )

        return ObjectJepaScoreResult(
            graph_id=bundle.graph_id,
            source_image_id=bundle.source_image_id,
            object_class=bundle.object_class,
            predictor_name=self.manifest.jepa_config.predictor_name,
            node_scores=node_scores,
            max_jepa_score=max_score,
            mean_jepa_score=mean_score,
            is_anomalous=is_anomalous,
            canonical_jepa_map=canonical_map,
            image_jepa_map=image_map,
        )

    def score_object(
        self,
        localized: LocalizedObjectResult,
        extractor: HierarchicalEmbeddingExtractor,
        *,
        include_predicted_ref: bool = False,
    ) -> tuple[ObjectEmbeddingBundle, ObjectJepaScoreResult]:
        """Extract embeddings for ``localized`` and compute contextual JEPA scores."""
        bundle = extractor.extract_object(localized)
        res = self.score_bundle(
            bundle,
            canonical_crop=localized.canonical_crop,
            image_size=(localized.graph.image_width, localized.graph.image_height),
            include_predicted_ref=include_predicted_ref,
        )
        return bundle, res

    def attach_residuals_to_graph(
        self,
        graph: HierarchyGraph,
        score_result: ObjectJepaScoreResult,
    ) -> HierarchyGraph:
        """Attach ``JepaResidual`` and ``StatisticalScores.jepa_residual_score`` to ``graph``."""
        updated_nodes: list[HierarchyNode] = []
        for node in graph.nodes:
            node_score = score_result.node_scores.get(node.node_id)
            if node_score is None:
                updated_nodes.append(node)
                continue
            jepa_payload = JepaResidual(
                predictor_name=score_result.predictor_name,
                l2_residual=node_score.l2_residual,
                cosine_distance=node_score.cosine_distance,
                context_node_ids=node_score.context_node_ids,
                predicted_embedding_ref=node_score.predicted_embedding_ref,
            )
            if node.statistical_scores is not None:
                new_stats = node.statistical_scores.model_copy(
                    update={"jepa_residual_score": node_score.jepa_residual_score}
                )
            else:
                new_stats = StatisticalScores(jepa_residual_score=node_score.jepa_residual_score)
            updated_nodes.append(
                node.model_copy(
                    update={
                        "jepa_residual": jepa_payload,
                        "statistical_scores": new_stats,
                    }
                )
            )
        return graph.model_copy(update={"nodes": tuple(updated_nodes)})

    def save(self, output_dir: Path) -> Path:
        """Persist ``jepa_manifest.json`` and pure tensor ``jepa_predictor.pt``."""
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_path = output_dir / "jepa_predictor.pt"
        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save(cpu_state, weights_path)

        manifest_path = output_dir / "jepa_manifest.json"
        manifest_path.write_text(self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return manifest_path

    @classmethod
    def load(cls, jepa_dir: Path, *, device: str = "auto") -> JepaPredictorRunner:
        """Load a persisted ``JepaPredictorRunner`` from ``jepa_dir`` (read-only safe)."""
        manifest_path = jepa_dir / "jepa_manifest.json"
        weights_path = jepa_dir / "jepa_predictor.pt"
        if not manifest_path.is_file():
            msg = f"JEPA manifest not found: {manifest_path}"
            raise FileNotFoundError(msg)
        if not weights_path.is_file():
            msg = f"JEPA weights not found: {weights_path}"
            raise FileNotFoundError(msg)

        manifest = JepaManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        resolved_device = resolve_torch_device(device)
        resolved_cfg = manifest.jepa_config.model_copy(update={"device": str(resolved_device)})
        updated_manifest = manifest.model_copy(update={"jepa_config": resolved_cfg})

        model = HierarchicalJepaPredictor(
            resolved_cfg,
            num_archetypes=len(manifest.archetype_vocab),
        )
        state_dict = torch.load(weights_path, map_location=resolved_device, weights_only=True)
        model.load_state_dict(state_dict)
        return cls(model, updated_manifest, device=resolved_device)


def train_jepa_predictor(
    train_bundles: Sequence[ObjectEmbeddingBundle],
    *,
    val_bundles: Sequence[ObjectEmbeddingBundle] | None = None,
    jepa_config: JepaConfig | None = None,
    train_config: JepaTrainConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
) -> tuple[JepaPredictorRunner, JepaTrainMetrics]:
    """Train ``HierarchicalJepaPredictor`` on nominal bundles and calibrate $S_{\\text{JEPA}}$."""
    if not train_bundles:
        msg = "Cannot train JEPA predictor on an empty train_bundles sequence."
        raise ValueError(msg)

    t_start = time.perf_counter()
    first = train_bundles[0]
    dim = first.dim
    for bundle in train_bundles[1:]:
        if bundle.dim != dim:
            msg = f"Embedding dim mismatch: expected {dim}, got {bundle.dim}."
            raise ValueError(msg)

    t_cfg = train_config if train_config is not None else JepaTrainConfig()
    base_j_cfg = jepa_config if jepa_config is not None else JepaConfig(embedding_dim=dim)
    j_cfg = base_j_cfg.model_copy(update={"embedding_dim": dim, "device": t_cfg.device})
    resolved_device = resolve_torch_device(t_cfg.device)
    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)

    all_examples = [ex for b in train_bundles for ex in _bundle_to_examples(b)]
    archetype_vocab = tuple(sorted({b.object_class for b in train_bundles}))
    if not all_examples:
        if not t_cfg.allow_empty_targets:
            msg = "Training bundles contain zero non-root child nodes for JEPA target prediction."
            raise ValueError(msg)
        noop_model = HierarchicalJepaPredictor(
            j_cfg,
            num_archetypes=len(archetype_vocab),
        ).to(resolved_device)
        noop_model.eval()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        peak_vram_mb: float | None = None
        if resolved_device.type == "cuda":
            peak_vram_mb = float(torch.cuda.max_memory_allocated(resolved_device)) / (
                1024.0 * 1024.0
            )
        noop_metrics = JepaTrainMetrics(
            epochs=0,
            train_samples=len(train_bundles),
            val_samples=len(val_bundles) if val_bundles else 0,
            target_count=0,
            final_train_loss=0.0,
            final_val_loss=0.0,
            mean_val_l2_residual=0.0,
            mean_val_cosine_distance=0.0,
            device=str(resolved_device),
            train_time_ms=float(elapsed_ms),
            peak_vram_mb=peak_vram_mb,
        )
        noop_manifest = JepaManifest(
            schema_version=SCHEMA_VERSION,
            dim=dim,
            model_name=first.model_name,
            layer=first.layer,
            archetype_vocab=archetype_vocab,
            jepa_config=j_cfg.model_copy(update={"device": str(resolved_device)}),
            train_config=t_cfg.model_copy(update={"device": str(resolved_device)}),
            embedding_config=embedding_config,
            calibrations={},
            train_metrics=noop_metrics,
        )
        return JepaPredictorRunner(noop_model, noop_manifest, device=resolved_device), noop_metrics

    arch_to_idx = {name: idx for idx, name in enumerate(archetype_vocab)}

    bundles_by_cls: dict[str, list[ObjectEmbeddingBundle]] = {}
    for b in train_bundles:
        bundles_by_cls.setdefault(b.object_class, []).append(b)
    slot_metas_by_arch: dict[str, dict[str, SlotPrototypeMeta]] = {}
    for obj_cls, cls_bundles in bundles_by_cls.items():
        metas, _ = _infer_archetype_slots(
            cls_bundles,
            geometry_tolerance=t_cfg.geometry_tolerance,
        )
        slot_metas_by_arch[obj_cls] = metas

    cal_bundles_used: Sequence[ObjectEmbeddingBundle]
    val_examples_used: list[_JepaExample]
    calibrations: dict[str, ArchetypeJepaCalibration]

    if val_bundles:
        for vb in val_bundles:
            if vb.dim != dim:
                msg = f"Validation bundle dim mismatch: expected {dim}, got {vb.dim}."
                raise ValueError(msg)
        final_model, final_train_loss = _fit_predictor_weights(
            all_examples,
            jepa_config=j_cfg,
            train_config=t_cfg,
            arch_to_idx=arch_to_idx,
            device=resolved_device,
        )
        val_examples_used = [ex for b in val_bundles for ex in _bundle_to_examples(b)]
        val_loss, val_l2, val_cos = _evaluate_examples(
            final_model,
            val_examples_used,
            arch_to_idx=arch_to_idx,
            device=resolved_device,
            train_config=t_cfg,
        )
        cal_bundles_used = val_bundles
        calibrations = _build_calibrations_from_residuals(
            val_bundles,
            val_examples_used,
            val_l2,
            slot_metas_by_arch=slot_metas_by_arch,
            train_config=t_cfg,
        )
        # Guard: ensure every training archetype exists in calibrations
        _, in_l2, _ = _evaluate_examples(
            final_model,
            all_examples,
            arch_to_idx=arch_to_idx,
            device=resolved_device,
            train_config=t_cfg,
        )
        in_cal = _build_calibrations_from_residuals(
            train_bundles,
            all_examples,
            in_l2,
            slot_metas_by_arch=slot_metas_by_arch,
            train_config=t_cfg,
        )
        for obj_cls, arch_in_cal in in_cal.items():
            arch_val_cal = calibrations.get(obj_cls)
            if arch_val_cal is None:
                calibrations[obj_cls] = arch_in_cal
            else:
                merged_slots = {
                    sid: _merge_calibration_stats(
                        arch_val_cal.slot_stats.get(sid, st),
                        st,
                    )
                    for sid, st in arch_in_cal.slot_stats.items()
                }
                merged_depths = {
                    d_k: _merge_calibration_stats(
                        arch_val_cal.depth_stats.get(d_k, st),
                        st,
                    )
                    for d_k, st in arch_in_cal.depth_stats.items()
                }
                merged_global = _merge_calibration_stats(
                    arch_val_cal.global_stats, arch_in_cal.global_stats
                )
                calibrations[obj_cls] = ArchetypeJepaCalibration(
                    object_class=obj_cls,
                    sample_count=arch_val_cal.sample_count,
                    slot_metas=arch_val_cal.slot_metas,
                    slot_stats=merged_slots,
                    depth_stats=merged_depths,
                    global_stats=merged_global,
                )
    else:
        holdout_train: list[ObjectEmbeddingBundle] = []
        holdout_val: list[ObjectEmbeddingBundle] = []
        can_holdout = t_cfg.val_fraction > 0.0 and any(
            len(cls_b) >= 4 for cls_b in bundles_by_cls.values()
        )
        if can_holdout:
            for cls_b in bundles_by_cls.values():
                if len(cls_b) >= 4:
                    n_val = max(1, min(len(cls_b) - 1, round(len(cls_b) * t_cfg.val_fraction)))
                    holdout_val.extend(cls_b[:n_val])
                    holdout_train.extend(cls_b[n_val:])
                else:
                    holdout_train.extend(cls_b)

        oos_cal: dict[str, ArchetypeJepaCalibration] = {}
        val_loss = 0.0
        val_l2 = np.empty(0, dtype=np.float32)
        val_cos = np.empty(0, dtype=np.float32)
        val_examples_used = []
        cal_bundles_used = train_bundles

        if holdout_train and holdout_val:
            oos_train_ex = [ex for b in holdout_train for ex in _bundle_to_examples(b)]
            oos_val_ex = [ex for b in holdout_val for ex in _bundle_to_examples(b)]
            if oos_train_ex and oos_val_ex:
                oos_model, _ = _fit_predictor_weights(
                    oos_train_ex,
                    jepa_config=j_cfg,
                    train_config=t_cfg,
                    arch_to_idx=arch_to_idx,
                    device=resolved_device,
                )
                val_loss, val_l2, val_cos = _evaluate_examples(
                    oos_model,
                    oos_val_ex,
                    arch_to_idx=arch_to_idx,
                    device=resolved_device,
                    train_config=t_cfg,
                )
                val_examples_used = oos_val_ex
                cal_bundles_used = holdout_val
                oos_cal = _build_calibrations_from_residuals(
                    holdout_val,
                    oos_val_ex,
                    val_l2,
                    slot_metas_by_arch=slot_metas_by_arch,
                    train_config=t_cfg,
                )

        final_model, final_train_loss = _fit_predictor_weights(
            all_examples,
            jepa_config=j_cfg,
            train_config=t_cfg,
            arch_to_idx=arch_to_idx,
            device=resolved_device,
        )
        in_loss, in_l2, in_cos = _evaluate_examples(
            final_model,
            all_examples,
            arch_to_idx=arch_to_idx,
            device=resolved_device,
            train_config=t_cfg,
        )
        in_cal = _build_calibrations_from_residuals(
            train_bundles,
            all_examples,
            in_l2,
            slot_metas_by_arch=slot_metas_by_arch,
            train_config=t_cfg,
        )
        if not oos_cal:
            val_loss = in_loss
            val_l2 = in_l2
            val_cos = in_cos
            calibrations = in_cal
        else:
            calibrations = {}
            for obj_cls, arch_in in in_cal.items():
                arch_oos = oos_cal.get(obj_cls)
                if arch_oos is None:
                    calibrations[obj_cls] = arch_in
                    continue
                merged_slots = {
                    sid: _merge_calibration_stats(
                        arch_oos.slot_stats.get(sid, st),
                        st,
                    )
                    for sid, st in arch_in.slot_stats.items()
                }
                merged_depths = {
                    d_k: _merge_calibration_stats(
                        arch_oos.depth_stats.get(d_k, st),
                        st,
                    )
                    for d_k, st in arch_in.depth_stats.items()
                }
                merged_global = _merge_calibration_stats(
                    arch_oos.global_stats, arch_in.global_stats
                )
                calibrations[obj_cls] = ArchetypeJepaCalibration(
                    object_class=obj_cls,
                    sample_count=arch_in.sample_count,
                    slot_metas=arch_in.slot_metas,
                    slot_stats=merged_slots,
                    depth_stats=merged_depths,
                    global_stats=merged_global,
                )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    peak_vram_mb = None
    if resolved_device.type == "cuda":
        peak_vram_mb = float(torch.cuda.max_memory_allocated(resolved_device)) / (1024.0 * 1024.0)

    metrics = JepaTrainMetrics(
        epochs=t_cfg.epochs,
        train_samples=len(train_bundles),
        val_samples=len(cal_bundles_used) if val_examples_used else 0,
        target_count=len(all_examples),
        final_train_loss=float(final_train_loss),
        final_val_loss=float(val_loss),
        mean_val_l2_residual=float(np.mean(val_l2)) if val_l2.size > 0 else 0.0,
        mean_val_cosine_distance=float(np.mean(val_cos)) if val_cos.size > 0 else 0.0,
        device=str(resolved_device),
        train_time_ms=float(elapsed_ms),
        peak_vram_mb=peak_vram_mb,
    )

    manifest = JepaManifest(
        schema_version=SCHEMA_VERSION,
        dim=dim,
        model_name=first.model_name,
        layer=first.layer,
        archetype_vocab=archetype_vocab,
        jepa_config=j_cfg.model_copy(update={"device": str(resolved_device)}),
        train_config=t_cfg.model_copy(update={"device": str(resolved_device)}),
        embedding_config=embedding_config,
        calibrations=calibrations,
        train_metrics=metrics,
    )
    return JepaPredictorRunner(final_model, manifest, device=resolved_device), metrics
