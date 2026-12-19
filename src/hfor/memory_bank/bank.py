"""Per-archetype, per-slot, and spatially grounded FAISS nominal memory bank."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.embeddings.extractor import HierarchicalEmbeddingExtractor, build_embedding_ref
from hfor.embeddings.types import EmbeddingConfig, NodeEmbedding, ObjectEmbeddingBundle
from hfor.localization.canonicalize import project_canonical_heatmap_to_image
from hfor.localization.tiling import reconstruct_tile_coverage_map
from hfor.localization.types import CanonicalParentCrop, LocalizedObjectResult
from hfor.memory_bank.coreset import match_nodes_to_slots, select_coreset_indices
from hfor.memory_bank.index import FaissVectorIndex
from hfor.memory_bank.types import (
    ArchetypeBankManifest,
    BankManifest,
    CalibrationStats,
    MemoryBankConfig,
    NodeMemoryScore,
    ObjectMemoryScoreResult,
    SlotPrototypeMeta,
    TileMemoryScore,
)
from hfor.schema.graph import (
    SCHEMA_VERSION,
    HierarchyGraph,
    HierarchyNode,
    Point2D,
    StatisticalScores,
)


def _sanitize_stem(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def _compute_calibration_stats(
    distances: NDArray[np.float32],
    *,
    sample_count: int,
    vector_count: int,
    config: MemoryBankConfig,
) -> CalibrationStats:
    valid = distances[distances >= 0.0]
    if valid.size == 0:
        return CalibrationStats(
            sample_count=sample_count,
            vector_count=vector_count,
            median=0.0,
            mad=0.0,
            mean=0.0,
            std=0.0,
            p95=0.0,
            p99=0.0,
            threshold=max(config.min_calibration_scale * config.threshold_margin, 1e-4),
        )

    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)))
    mean = float(np.mean(valid))
    std = float(np.std(valid))
    p95 = float(np.quantile(valid, 0.95))
    p99 = float(np.quantile(valid, 0.99))
    q_val = float(np.quantile(valid, config.calibration_quantile))
    robust_scale = max(1.4826 * mad, std, config.min_calibration_scale)
    threshold = (
        max(q_val, median + 3.0 * robust_scale, config.min_calibration_scale)
        * config.threshold_margin
    )
    return CalibrationStats(
        sample_count=sample_count,
        vector_count=vector_count,
        median=median,
        mad=mad,
        mean=mean,
        std=std,
        p95=p95,
        p99=p99,
        threshold=threshold,
    )


def _compute_mad_calibration_stats(
    distances: NDArray[np.float32],
    *,
    sample_count: int,
    vector_count: int,
    config: MemoryBankConfig,
    margin: float | None = None,
) -> CalibrationStats:
    """MAD-robust calibration preventing small-sample outliers from inflating thresholds."""
    valid = distances[distances >= 0.0]
    if valid.size == 0:
        return _compute_calibration_stats(
            distances,
            sample_count=sample_count,
            vector_count=vector_count,
            config=config,
        )

    eff_margin = config.threshold_margin if margin is None else margin
    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)))
    mean = float(np.mean(valid))
    std = float(np.std(valid))
    p95 = float(np.quantile(valid, 0.95))
    p99 = float(np.quantile(valid, 0.99))
    q_val = float(np.quantile(valid, config.calibration_quantile))
    mad_scale = max(1.4826 * mad, config.min_calibration_scale)
    # Apply a single margin rather than stacking median+3*sigma and threshold_margin.
    threshold = max(
        q_val * eff_margin,
        median + 1.5 * mad_scale,
        config.min_calibration_scale,
    )
    return CalibrationStats(
        sample_count=sample_count,
        vector_count=vector_count,
        median=median,
        mad=mad,
        mean=mean,
        std=std,
        p95=p95,
        p99=p99,
        threshold=threshold,
    )


def _calibrate_index(
    index: FaissVectorIndex,
    *,
    query_vectors: NDArray[np.float32],
    query_positions: NDArray[np.float32] | None,
    query_sample_ids: Sequence[str],
    sample_count: int,
    config: MemoryBankConfig,
) -> CalibrationStats:
    if len(index) == 0 or query_vectors.shape[0] == 0:
        return _compute_calibration_stats(
            np.empty(0, dtype=np.float32),
            sample_count=sample_count,
            vector_count=len(index),
            config=config,
        )
    dists, _ = index.search(
        query_vectors,
        k=config.k_neighbors,
        query_positions=query_positions,
        exclude_sample_ids=query_sample_ids,
        spatial_radius=config.spatial_radius if query_positions is not None else None,
    )
    return _compute_calibration_stats(
        dists,
        sample_count=sample_count,
        vector_count=len(index),
        config=config,
    )


def _build_subsampled_index(
    *,
    dim: int,
    vectors: NDArray[np.float32],
    positions: NDArray[np.float32] | None,
    keys: Sequence[str],
    sample_ids: Sequence[str],
    config: MemoryBankConfig,
    spatial_pos_weight: float,
) -> FaissVectorIndex:
    if vectors.shape[0] == 0:
        return FaissVectorIndex(
            dim=dim,
            metric=config.metric,
            spatial_pos_weight=spatial_pos_weight,
        )
    keep = select_coreset_indices(
        vectors,
        ratio=config.coreset_ratio,
        max_vectors=config.max_vectors_per_index,
        seed=config.seed,
    )
    kept_vecs = vectors[keep]
    kept_pos = positions[keep] if positions is not None else None
    kept_keys = [keys[int(i)] for i in keep]
    kept_sids = [sample_ids[int(i)] for i in keep]
    return FaissVectorIndex(
        dim=dim,
        metric=config.metric,
        spatial_pos_weight=spatial_pos_weight,
        vectors=kept_vecs,
        positions=kept_pos,
        keys=kept_keys,
        sample_ids=kept_sids,
    )


def _top_k_mean(values: NDArray[np.float32], top_k: int = 3) -> float:
    valid = values[values >= 0.0]
    if valid.size == 0:
        return -1.0
    k_eff = min(top_k, int(valid.size))
    top_vals = np.sort(valid)[-k_eff:]
    return float(np.mean(top_vals))


def _normalized_and_z(
    raw_dist: float,
    stats: CalibrationStats,
    *,
    min_scale: float,
) -> tuple[float, float]:
    denom = max(stats.threshold, min_scale)
    norm_score = max(0.0, raw_dist / denom)
    robust_scale = max(1.4826 * stats.mad, stats.std, min_scale)
    z_score = max(0.0, (raw_dist - stats.median) / robust_scale)
    return norm_score, z_score


@dataclass
class _ArchetypeBankState:
    object_class: str
    sample_count: int
    parent_index: FaissVectorIndex
    parent_stats: CalibrationStats
    slot_metas: dict[str, SlotPrototypeMeta]
    slot_indices: dict[str, FaissVectorIndex]
    slot_stats: dict[str, CalibrationStats]
    slot_patch_indices: dict[str, FaissVectorIndex]
    slot_patch_stats: dict[str, CalibrationStats]
    depth_indices: dict[int, FaissVectorIndex]
    depth_stats: dict[int, CalibrationStats]
    patch_indices: dict[int, FaissVectorIndex]
    patch_stats: dict[int, CalibrationStats]


class FaissNominalMemoryBank:
    """Three-tier FAISS nominal memory bank (parent, per-slot, multi-scale spatial patches)."""

    def __init__(
        self,
        *,
        dim: int,
        model_name: str,
        layer: str,
        embedding_config: EmbeddingConfig,
        config: MemoryBankConfig | None = None,
        canvas_size: int | None = None,
        tile_scales: tuple[int, ...] = (),
        archetypes: dict[str, _ArchetypeBankState] | None = None,
    ) -> None:
        self.dim = dim
        self.model_name = model_name
        self.layer = layer
        self.embedding_config = embedding_config
        self.config = config if config is not None else MemoryBankConfig()
        self.canvas_size = canvas_size
        self.tile_scales = tile_scales
        self._archetypes: dict[str, _ArchetypeBankState] = (
            archetypes if archetypes is not None else {}
        )

    @property
    def object_classes(self) -> tuple[str, ...]:
        """Sorted tuple of fitted object archetype names."""
        return tuple(sorted(self._archetypes.keys()))

    @classmethod
    def fit(
        cls,
        bundles: Sequence[ObjectEmbeddingBundle],
        *,
        embedding_config: EmbeddingConfig | None = None,
        config: MemoryBankConfig | None = None,
        canvas_size: int | None = None,
        tile_scales: tuple[int, ...] = (),
    ) -> FaissNominalMemoryBank:
        """Fit per-archetype parent, slot, depth, and spatial patch indices with LOO calibration."""
        if not bundles:
            msg = "Cannot fit FaissNominalMemoryBank on an empty bundle sequence."
            raise ValueError(msg)

        cfg = config if config is not None else MemoryBankConfig()
        emb_cfg = embedding_config if embedding_config is not None else EmbeddingConfig()
        first = bundles[0]
        dim = first.dim
        model_name = first.model_name
        layer = first.layer

        for bundle in bundles[1:]:
            if bundle.dim != dim:
                msg = f"Embedding dim mismatch: expected {dim}, got {bundle.dim}."
                raise ValueError(msg)

        by_class: dict[str, list[ObjectEmbeddingBundle]] = {}
        for bundle in bundles:
            by_class.setdefault(bundle.object_class, []).append(bundle)

        inferred_scales = tile_scales
        if not inferred_scales:
            scale_set = {t.spec.scale_level for bundle in bundles for t in bundle.tile_embeddings}
            inferred_scales = tuple(sorted(scale_set))

        archetypes: dict[str, _ArchetypeBankState] = {}
        for obj_cls, cls_bundles in sorted(by_class.items()):
            archetypes[obj_cls] = cls._fit_archetype(
                obj_cls,
                cls_bundles,
                dim=dim,
                config=cfg,
            )

        return cls(
            dim=dim,
            model_name=model_name,
            layer=layer,
            embedding_config=emb_cfg,
            config=cfg,
            canvas_size=canvas_size,
            tile_scales=inferred_scales,
            archetypes=archetypes,
        )

    @classmethod
    def _fit_archetype(
        cls,
        object_class: str,
        bundles: Sequence[ObjectEmbeddingBundle],
        *,
        dim: int,
        config: MemoryBankConfig,
    ) -> _ArchetypeBankState:
        sample_count = len(bundles)

        # 1. Parent index & LOO calibration
        p_vecs = np.stack([b.parent_embedding.vector for b in bundles], axis=0).astype(np.float32)
        p_keys = [b.parent_embedding.embedding_ref.index_key or b.graph_id for b in bundles]
        p_sids = [b.source_image_id for b in bundles]
        parent_index = _build_subsampled_index(
            dim=dim,
            vectors=p_vecs,
            positions=None,
            keys=p_keys,
            sample_ids=p_sids,
            config=config,
            spatial_pos_weight=0.0,
        )
        parent_stats = _calibrate_index(
            parent_index,
            query_vectors=p_vecs,
            query_positions=None,
            query_sample_ids=p_sids,
            sample_count=sample_count,
            config=config,
        )

        # 2. Cluster nodes into canonical slots (direct slot_id or geometric assignment)
        slot_records: dict[str, list[tuple[NodeEmbedding, str]]] = {}
        depth_records: dict[int, list[tuple[NodeEmbedding, str]]] = {}

        has_explicit_slots = any(
            n.slot_id is not None for b in bundles for n in b.node_embeddings.values()
        )
        if not has_explicit_slots:
            seed_bundle = max(bundles, key=lambda b: len(b.node_embeddings))
            seed_metas: dict[str, SlotPrototypeMeta] = {}
            depth_counters: dict[int, int] = {}
            for node in seed_bundle.node_embeddings.values():
                idx_at_depth = depth_counters.get(node.depth, 0)
                depth_counters[node.depth] = idx_at_depth + 1
                sid = f"slot_d{node.depth}_{idx_at_depth}"
                seed_metas[sid] = SlotPrototypeMeta(
                    slot_id=sid,
                    depth=node.depth,
                    class_label=node.class_label,
                    mean_relative_center=node.relative_center,
                    sample_count=1,
                )
            for bundle in bundles:
                nodes_list = list(bundle.node_embeddings.values())
                assigned = match_nodes_to_slots(
                    nodes_list,
                    seed_metas,
                    geometry_tolerance=config.geometry_tolerance,
                )
                for node in nodes_list:
                    depth_records.setdefault(node.depth, []).append((node, bundle.source_image_id))
                    slot_id = assigned.get(node.node_id)
                    if slot_id is not None:
                        slot_records.setdefault(slot_id, []).append((node, bundle.source_image_id))
        else:
            for bundle in bundles:
                for node in bundle.node_embeddings.values():
                    depth_records.setdefault(node.depth, []).append((node, bundle.source_image_id))
                    sid = node.slot_id or f"depth_{node.depth}_{node.class_label}"
                    slot_records.setdefault(sid, []).append((node, bundle.source_image_id))

        slot_metas: dict[str, SlotPrototypeMeta] = {}
        slot_indices: dict[str, FaissVectorIndex] = {}
        slot_stats: dict[str, CalibrationStats] = {}
        slot_patch_indices: dict[str, FaissVectorIndex] = {}
        slot_patch_stats: dict[str, CalibrationStats] = {}
        for sid, entries in sorted(slot_records.items()):
            vecs = np.stack([item[0].vector for item in entries], axis=0).astype(np.float32)
            keys = [
                item[0].embedding_ref.index_key or f"{sid}_{i}" for i, item in enumerate(entries)
            ]
            sids = [item[1] for item in entries]
            mean_x = float(np.mean([item[0].relative_center.x for item in entries]))
            mean_y = float(np.mean([item[0].relative_center.y for item in entries]))
            rep_node = entries[0][0]
            slot_metas[sid] = SlotPrototypeMeta(
                slot_id=sid,
                depth=rep_node.depth,
                class_label=rep_node.class_label,
                mean_relative_center=Point2D(x=mean_x, y=mean_y),
                sample_count=len(entries),
            )
            s_index = _build_subsampled_index(
                dim=dim,
                vectors=vecs,
                positions=None,
                keys=keys,
                sample_ids=sids,
                config=config,
                spatial_pos_weight=0.0,
            )
            slot_indices[sid] = s_index
            slot_stats[sid] = _calibrate_index(
                s_index,
                query_vectors=vecs,
                query_positions=None,
                query_sample_ids=sids,
                sample_count=sample_count,
                config=config,
            )

            patch_vecs_list: list[NDArray[np.float32]] = []
            patch_pos_list: list[NDArray[np.float32]] = []
            patch_keys: list[str] = []
            patch_sids: list[str] = []
            per_entry_ranges: list[tuple[int, int, str]] = []
            cursor = 0
            all_have_pos = True
            for idx_e, (node_emb, sample_id) in enumerate(entries):
                if node_emb.patch_vectors is None or node_emb.patch_vectors.shape[0] == 0:
                    continue
                p_arr = np.asarray(node_emb.patch_vectors, dtype=np.float32)
                n_p = p_arr.shape[0]
                patch_vecs_list.append(p_arr)
                if node_emb.patch_positions is not None and node_emb.patch_positions.shape == (
                    n_p,
                    2,
                ):
                    patch_pos_list.append(np.asarray(node_emb.patch_positions, dtype=np.float32))
                else:
                    all_have_pos = False
                base_k = node_emb.embedding_ref.index_key or f"{sid}_{idx_e}"
                patch_keys.extend(f"{base_k}:p{pi}" for pi in range(n_p))
                patch_sids.extend([sample_id] * n_p)
                per_entry_ranges.append((cursor, cursor + n_p, sample_id))
                cursor += n_p

            if patch_vecs_list:
                all_p_vecs = np.concatenate(patch_vecs_list, axis=0).astype(np.float32)
                all_p_pos: NDArray[np.float32] | None = None
                sp_weight = 0.0
                sp_radius: float | None = None
                if all_have_pos and len(patch_pos_list) == len(patch_vecs_list):
                    all_p_pos = np.concatenate(patch_pos_list, axis=0).astype(np.float32)
                    sp_weight = config.slot_patch_spatial_weight
                    sp_radius = config.slot_patch_spatial_radius
                sp_index = _build_subsampled_index(
                    dim=dim,
                    vectors=all_p_vecs,
                    positions=all_p_pos,
                    keys=patch_keys,
                    sample_ids=patch_sids,
                    config=config,
                    spatial_pos_weight=sp_weight,
                )
                loo_dists_raw, _ = sp_index.search(
                    all_p_vecs,
                    k=config.k_neighbors,
                    query_positions=all_p_pos,
                    exclude_sample_ids=patch_sids,
                    spatial_radius=sp_radius,
                )
                top_k_eff = (
                    config.dense_patch_top_k if rep_node.depth == 0 else config.slot_patch_top_k
                )
                node_top_dists = np.array(
                    [
                        _top_k_mean(loo_dists_raw[s:e], top_k=top_k_eff)
                        for s, e, _ in per_entry_ranges
                    ],
                    dtype=np.float32,
                )
                slot_patch_indices[sid] = sp_index
                if config.use_mad_slot_patch_calibration:
                    eff_margin = (
                        config.threshold_margin if rep_node.depth == 0 else config.slot_patch_margin
                    )
                    slot_patch_stats[sid] = _compute_mad_calibration_stats(
                        node_top_dists,
                        sample_count=sample_count,
                        vector_count=len(sp_index),
                        config=config,
                        margin=eff_margin,
                    )
                else:
                    slot_patch_stats[sid] = _compute_calibration_stats(
                        node_top_dists,
                        sample_count=sample_count,
                        vector_count=len(sp_index),
                        config=config,
                    )

        # 3. Depth-level fallback indices
        depth_indices: dict[int, FaissVectorIndex] = {}
        depth_stats: dict[int, CalibrationStats] = {}
        for depth, entries in sorted(depth_records.items()):
            vecs = np.stack([item[0].vector for item in entries], axis=0).astype(np.float32)
            keys = [
                item[0].embedding_ref.index_key or f"d{depth}_{i}" for i, item in enumerate(entries)
            ]
            sids = [item[1] for item in entries]
            d_index = _build_subsampled_index(
                dim=dim,
                vectors=vecs,
                positions=None,
                keys=keys,
                sample_ids=sids,
                config=config,
                spatial_pos_weight=0.0,
            )
            depth_indices[depth] = d_index
            depth_stats[depth] = _calibrate_index(
                d_index,
                query_vectors=vecs,
                query_positions=None,
                query_sample_ids=sids,
                sample_count=sample_count,
                config=config,
            )

        # 4. Multi-scale spatially grounded patch indices
        patch_records: dict[int, list[tuple[NDArray[np.float32], Point2D, str, str]]] = {}
        for bundle in bundles:
            for tile in bundle.tile_embeddings:
                key = tile.embedding_ref.index_key or f"{bundle.graph_id}:{tile.spec.tile_id}"
                patch_records.setdefault(tile.spec.scale_level, []).append(
                    (tile.vector, tile.spec.relative_center, key, bundle.source_image_id)
                )

        patch_indices: dict[int, FaissVectorIndex] = {}
        patch_stats: dict[int, CalibrationStats] = {}
        for scale_level, p_entries in sorted(patch_records.items()):
            vecs = np.stack([e[0] for e in p_entries], axis=0).astype(np.float32)
            pos = np.array([[e[1].x, e[1].y] for e in p_entries], dtype=np.float32)
            keys = [e[2] for e in p_entries]
            sids = [e[3] for e in p_entries]
            t_index = _build_subsampled_index(
                dim=dim,
                vectors=vecs,
                positions=pos,
                keys=keys,
                sample_ids=sids,
                config=config,
                spatial_pos_weight=config.spatial_pos_weight,
            )
            patch_indices[scale_level] = t_index
            patch_stats[scale_level] = _calibrate_index(
                t_index,
                query_vectors=vecs,
                query_positions=pos,
                query_sample_ids=sids,
                sample_count=sample_count,
                config=config,
            )

        return _ArchetypeBankState(
            object_class=object_class,
            sample_count=sample_count,
            parent_index=parent_index,
            parent_stats=parent_stats,
            slot_metas=slot_metas,
            slot_indices=slot_indices,
            slot_stats=slot_stats,
            slot_patch_indices=slot_patch_indices,
            slot_patch_stats=slot_patch_stats,
            depth_indices=depth_indices,
            depth_stats=depth_stats,
            patch_indices=patch_indices,
            patch_stats=patch_stats,
        )

    def _fuse_node_and_tile(self, slot_score: float, tile_score: float | None) -> float:
        if tile_score is None:
            return slot_score
        mode = self.config.node_tile_fusion
        if mode == "max":
            return max(slot_score, tile_score)
        if mode == "mean":
            return 0.5 * (slot_score + tile_score)
        w = self.config.node_tile_weight
        return (1.0 - w) * slot_score + w * tile_score

    def score_bundle(
        self,
        bundle: ObjectEmbeddingBundle,
        *,
        canonical_crop: CanonicalParentCrop | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> ObjectMemoryScoreResult:
        """Score an ``ObjectEmbeddingBundle`` against the fitted nominal memory bank."""
        if bundle.object_class not in self._archetypes:
            msg = (
                f"Object class {bundle.object_class!r} not present in memory bank "
                f"(available: {self.object_classes})."
            )
            raise KeyError(msg)
        arch = self._archetypes[bundle.object_class]
        cfg = self.config

        # 1. Score all tiles grouped by scale_level
        tile_scores_list: list[TileMemoryScore] = []
        if bundle.tile_embeddings and arch.patch_indices:
            available_scales = sorted(arch.patch_indices.keys())
            tiles_by_scale: dict[int, list[int]] = {}
            for idx, tile in enumerate(bundle.tile_embeddings):
                target_scale = (
                    tile.spec.scale_level
                    if tile.spec.scale_level in arch.patch_indices
                    else min(available_scales, key=lambda s: abs(s - tile.spec.scale_level))
                )
                tiles_by_scale.setdefault(target_scale, []).append(idx)

            scored_by_idx: dict[int, TileMemoryScore] = {}
            for scale_level, idxs in tiles_by_scale.items():
                p_index = arch.patch_indices[scale_level]
                p_stats = arch.patch_stats[scale_level]
                q_vecs = np.stack([bundle.tile_embeddings[i].vector for i in idxs], axis=0).astype(
                    np.float32
                )
                q_pos = np.array(
                    [
                        [
                            bundle.tile_embeddings[i].spec.relative_center.x,
                            bundle.tile_embeddings[i].spec.relative_center.y,
                        ]
                        for i in idxs
                    ],
                    dtype=np.float32,
                )
                dists, keys_list = p_index.search(
                    q_vecs,
                    k=cfg.k_neighbors,
                    query_positions=q_pos,
                    spatial_radius=cfg.spatial_radius,
                )
                for row_i, orig_idx in enumerate(idxs):
                    tile_emb = bundle.tile_embeddings[orig_idx]
                    raw_d = max(0.0, float(dists[row_i]))
                    norm_s, z_s = _normalized_and_z(
                        raw_d, p_stats, min_scale=cfg.min_calibration_scale
                    )
                    scored_by_idx[orig_idx] = TileMemoryScore(
                        tile_id=tile_emb.spec.tile_id,
                        scale_level=tile_emb.spec.scale_level,
                        canonical_bbox=tile_emb.spec.canonical_bbox,
                        image_bbox=tile_emb.spec.image_bbox,
                        relative_center=tile_emb.spec.relative_center,
                        primary_child_id=tile_emb.spec.primary_child_id,
                        overlapping_child_ids=tile_emb.spec.overlapping_child_ids,
                        raw_distance=raw_d,
                        normalized_score=norm_s,
                        robust_z=z_s,
                        threshold=p_stats.threshold,
                        is_anomalous=norm_s >= 1.0,
                        nearest_keys=keys_list[row_i],
                    )
            tile_scores_list = [scored_by_idx[i] for i in range(len(bundle.tile_embeddings))]

        # Map overlapping tile normalized scores to nodes
        node_tile_norms: dict[str, list[float]] = {}
        for ts in tile_scores_list:
            if ts.overlapping_child_ids:
                for cid in ts.overlapping_child_ids:
                    node_tile_norms.setdefault(cid, []).append(ts.normalized_score)
            else:
                node_tile_norms.setdefault(bundle.parent_node_id, []).append(ts.normalized_score)

        # 2. Match & score hierarchy nodes
        all_nodes = list(bundle.node_embeddings.values())
        slot_assignments = match_nodes_to_slots(
            all_nodes,
            arch.slot_metas,
            geometry_tolerance=cfg.geometry_tolerance,
        )

        node_scores: dict[str, NodeMemoryScore] = {}
        subpatch_boxes: list[tuple[tuple[float, float, float, float], float]] = []
        for node in all_nodes:
            matched_sid = slot_assignments.get(node.node_id)
            if matched_sid is not None and matched_sid in arch.slot_indices:
                n_index = arch.slot_indices[matched_sid]
                n_stats = arch.slot_stats[matched_sid]
                fallback = False
            elif node.depth in arch.depth_indices:
                n_index = arch.depth_indices[node.depth]
                n_stats = arch.depth_stats[node.depth]
                fallback = True
            else:
                n_index = arch.parent_index
                n_stats = arch.parent_stats
                fallback = True

            q_vec = node.vector.reshape(1, -1).astype(np.float32)
            dists, keys_list = n_index.search(q_vec, k=cfg.k_neighbors)
            raw_d = max(0.0, float(dists[0]))
            slot_norm, z_s = _normalized_and_z(raw_d, n_stats, min_scale=cfg.min_calibration_scale)

            use_subpatch = (
                matched_sid is not None
                and matched_sid in arch.slot_patch_indices
                and node.patch_vectors is not None
                and node.patch_vectors.shape[0] > 0
                and (node.depth > 0 or cfg.enable_dense_parent_grid)
            )
            if use_subpatch and matched_sid is not None and node.patch_vectors is not None:
                sp_index = arch.slot_patch_indices[matched_sid]
                sp_stats = arch.slot_patch_stats[matched_sid]
                q_sp_pos: NDArray[np.float32] | None = None
                q_sp_radius: float | None = None
                if (
                    sp_index.positions is not None
                    and node.patch_positions is not None
                    and node.patch_positions.shape == (node.patch_vectors.shape[0], 2)
                ):
                    q_sp_pos = np.asarray(node.patch_positions, dtype=np.float32)
                    q_sp_radius = cfg.slot_patch_spatial_radius
                sp_dists, _ = sp_index.search(
                    np.asarray(node.patch_vectors, dtype=np.float32),
                    k=cfg.k_neighbors,
                    query_positions=q_sp_pos,
                    spatial_radius=q_sp_radius,
                )
                top_k_eff = cfg.dense_patch_top_k if node.depth == 0 else cfg.slot_patch_top_k
                sp_raw = _top_k_mean(sp_dists, top_k=top_k_eff)
                if sp_raw >= 0.0:
                    sp_norm, sp_z = _normalized_and_z(
                        sp_raw, sp_stats, min_scale=cfg.min_calibration_scale
                    )
                    slot_norm = max(slot_norm, sp_norm)
                    z_s = max(z_s, sp_z)
                if (
                    canonical_crop is not None
                    and node.patch_canonical_bboxes is not None
                    and node.patch_canonical_bboxes.shape == (sp_dists.shape[0], 4)
                ):
                    denom = max(sp_stats.threshold, cfg.min_calibration_scale)
                    for j in range(sp_dists.shape[0]):
                        d_val = float(sp_dists[j])
                        if d_val < 0.0:
                            continue
                        b = node.patch_canonical_bboxes[j]
                        subpatch_boxes.append(
                            (
                                (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                                max(0.0, d_val / denom),
                            )
                        )

            overlapping_norms = node_tile_norms.get(node.node_id, [])
            tile_norm = float(max(overlapping_norms)) if overlapping_norms else None
            fused_mem = self._fuse_node_and_tile(slot_norm, tile_norm)

            node_scores[node.node_id] = NodeMemoryScore(
                node_id=node.node_id,
                matched_slot_id=matched_sid,
                slot_match_fallback=fallback,
                raw_distance=raw_d,
                slot_normalized_score=slot_norm,
                tile_normalized_score=tile_norm,
                memory_bank_score=fused_mem,
                robust_z=z_s,
                threshold=n_stats.threshold,
                is_anomalous=fused_mem >= 1.0,
                nearest_keys=keys_list[0],
            )

        parent_score = node_scores[bundle.parent_node_id]
        max_node_score = max((s.memory_bank_score for s in node_scores.values()), default=0.0)
        max_tile_score = max((t.normalized_score for t in tile_scores_list), default=0.0)
        is_anomalous = any(s.is_anomalous for s in node_scores.values()) or any(
            t.is_anomalous for t in tile_scores_list
        )

        canonical_score_map: NDArray[np.float32] | None = None
        image_score_map: NDArray[np.float32] | None = None
        if canonical_crop is not None:
            canonical_score_map = self._reconstruct_canonical_score_map(
                canonical_crop=canonical_crop,
                tile_scores=tile_scores_list,
                fallback_score=parent_score.memory_bank_score,
                subpatch_boxes=subpatch_boxes,
            )
            if image_size is not None:
                image_score_map = project_canonical_heatmap_to_image(
                    canonical_score_map,
                    canonical_crop.transform,
                    image_width=image_size[0],
                    image_height=image_size[1],
                )

        return ObjectMemoryScoreResult(
            graph_id=bundle.graph_id,
            source_image_id=bundle.source_image_id,
            object_class=bundle.object_class,
            parent_score=parent_score,
            node_scores=node_scores,
            tile_scores=tuple(tile_scores_list),
            max_node_score=max_node_score,
            max_tile_score=max_tile_score,
            is_anomalous=is_anomalous,
            canonical_score_map=canonical_score_map,
            image_score_map=image_score_map,
        )

    @staticmethod
    def _reconstruct_canonical_score_map(
        *,
        canonical_crop: CanonicalParentCrop,
        tile_scores: Sequence[TileMemoryScore],
        fallback_score: float,
        subpatch_boxes: Sequence[tuple[tuple[float, float, float, float], float]] = (),
    ) -> NDArray[np.float32]:
        c_size = canonical_crop.transform.canvas_size
        parent_mask = canonical_crop.canonical_parent_mask > 0
        if not tile_scores and not subpatch_boxes:
            out = np.zeros((c_size, c_size), dtype=np.float32)
            out[parent_mask] = float(fallback_score)
            return out

        tile_map = np.zeros((c_size, c_size), dtype=np.float32)
        if tile_scores:
            score_accum = np.zeros((c_size, c_size), dtype=np.float32)
            weight_accum = np.zeros((c_size, c_size), dtype=np.float32)
            for ts in tile_scores:
                bbox = ts.canonical_bbox
                x0 = max(0, round(bbox.x_min))
                y0 = max(0, round(bbox.y_min))
                x1 = min(c_size, round(bbox.x_max))
                y1 = min(c_size, round(bbox.y_max))
                if x1 <= x0 or y1 <= y0:
                    continue
                # Weight finer-scale tiles higher so micro-defects stay sharply localized.
                weight = 64.0 / max(float(bbox.width), 1.0)
                score_accum[y0:y1, x0:x1] += float(ts.normalized_score) * weight
                weight_accum[y0:y1, x0:x1] += weight
            covered = weight_accum > 1e-6
            tile_map[covered] = score_accum[covered] / weight_accum[covered]

        if subpatch_boxes:
            subpatch_map = np.zeros((c_size, c_size), dtype=np.float32)
            for (bx0, by0, bx1, by1), sc in subpatch_boxes:
                ix0 = max(0, round(bx0))
                iy0 = max(0, round(by0))
                ix1 = min(c_size, max(ix0 + 1, round(bx1)))
                iy1 = min(c_size, max(iy0 + 1, round(by1)))
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                subpatch_map[iy0:iy1, ix0:ix1] = np.maximum(
                    subpatch_map[iy0:iy1, ix0:ix1],
                    float(sc),
                )
            subpatch_map = np.asarray(
                cv2.GaussianBlur(subpatch_map, (3, 3), sigmaX=1.0),
                dtype=np.float32,
            )
            score_map = np.maximum(tile_map, subpatch_map)
        else:
            score_map = tile_map
        score_map[~parent_mask] = 0.0
        return score_map

    def score_object(
        self,
        localized: LocalizedObjectResult,
        extractor: HierarchicalEmbeddingExtractor,
    ) -> tuple[ObjectEmbeddingBundle, ObjectMemoryScoreResult]:
        """Extract embeddings for ``localized`` and score them against the memory bank."""
        bundle = extractor.extract_object(localized)
        score_res = self.score_bundle(
            bundle,
            canonical_crop=localized.canonical_crop,
            image_size=(localized.graph.image_width, localized.graph.image_height),
        )
        return bundle, score_res

    def attach_scores_to_graph(
        self,
        graph: HierarchyGraph,
        score_result: ObjectMemoryScoreResult,
        *,
        bundle: ObjectEmbeddingBundle | None = None,
        inline_vectors: bool | None = None,
    ) -> HierarchyGraph:
        """Attach ``StatisticalScores.memory_bank_score`` (and optional ``EmbeddingRef``)."""
        updated_nodes: list[HierarchyNode] = []
        for node in graph.nodes:
            updates: dict[str, object] = {}
            node_score = score_result.node_scores.get(node.node_id)
            if node_score is not None:
                if node.statistical_scores is not None:
                    new_stats = node.statistical_scores.model_copy(
                        update={"memory_bank_score": node_score.memory_bank_score}
                    )
                else:
                    new_stats = StatisticalScores(memory_bank_score=node_score.memory_bank_score)
                updates["statistical_scores"] = new_stats

            if bundle is not None:
                node_emb = bundle.node_embeddings.get(node.node_id)
                if node_emb is not None:
                    if inline_vectors is None:
                        updates["embedding_ref"] = node_emb.embedding_ref
                    else:
                        updates["embedding_ref"] = build_embedding_ref(
                            node_emb.vector,
                            model_name=bundle.model_name,
                            layer=bundle.layer,
                            index_key=node_emb.embedding_ref.index_key,
                            uri=node_emb.embedding_ref.uri,
                            inline_vector=inline_vectors,
                        )

            updated_nodes.append(node.model_copy(update=updates) if updates else node)

        return graph.model_copy(update={"nodes": tuple(updated_nodes)})

    def save(self, output_dir: Path) -> Path:
        """Persist manifest and all FAISS indices under ``output_dir``."""
        output_dir.mkdir(parents=True, exist_ok=True)
        arch_manifests: dict[str, ArchetypeBankManifest] = {}

        for obj_cls, arch in sorted(self._archetypes.items()):
            arch_dir = output_dir / "indices" / _sanitize_stem(obj_cls)
            arch_dir.mkdir(parents=True, exist_ok=True)
            arch.parent_index.save(arch_dir, "parent")
            for sid, s_idx in arch.slot_indices.items():
                s_idx.save(arch_dir, f"slot_{_sanitize_stem(sid)}")
            for sid, sp_idx in arch.slot_patch_indices.items():
                sp_idx.save(arch_dir, f"slot_patch_{_sanitize_stem(sid)}")
            for depth, d_idx in arch.depth_indices.items():
                d_idx.save(arch_dir, f"depth_{depth}")
            for scale, p_idx in arch.patch_indices.items():
                p_idx.save(arch_dir, f"patch_s{scale}")

            arch_manifests[obj_cls] = ArchetypeBankManifest(
                object_class=obj_cls,
                sample_count=arch.sample_count,
                parent_stats=arch.parent_stats,
                slot_metas=arch.slot_metas,
                slot_stats=arch.slot_stats,
                slot_patch_stats=arch.slot_patch_stats,
                depth_levels=tuple(sorted(arch.depth_indices.keys())),
                depth_stats={str(k): v for k, v in arch.depth_stats.items()},
                patch_scales=tuple(sorted(arch.patch_indices.keys())),
                patch_stats={str(k): v for k, v in arch.patch_stats.items()},
            )

        manifest = BankManifest(
            schema_version=SCHEMA_VERSION,
            dim=self.dim,
            model_name=self.model_name,
            layer=self.layer,
            embedding_config=self.embedding_config,
            bank_config=self.config,
            canvas_size=self.canvas_size,
            tile_scales=self.tile_scales,
            archetypes=arch_manifests,
        )
        manifest_path = output_dir / "bank_manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return manifest_path

    @classmethod
    def load(cls, bank_dir: Path) -> FaissNominalMemoryBank:
        """Load a persisted ``FaissNominalMemoryBank`` from ``bank_dir`` (read-only safe)."""
        manifest_path = bank_dir / "bank_manifest.json"
        if not manifest_path.is_file():
            msg = f"Memory bank manifest not found: {manifest_path}"
            raise FileNotFoundError(msg)
        manifest = BankManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

        archetypes: dict[str, _ArchetypeBankState] = {}
        for obj_cls, arch_m in manifest.archetypes.items():
            arch_dir = bank_dir / "indices" / _sanitize_stem(obj_cls)
            parent_index = FaissVectorIndex.load(arch_dir, "parent")
            slot_indices = {
                sid: FaissVectorIndex.load(arch_dir, f"slot_{_sanitize_stem(sid)}")
                for sid in arch_m.slot_metas
            }
            slot_patch_indices = {
                sid: FaissVectorIndex.load(arch_dir, f"slot_patch_{_sanitize_stem(sid)}")
                for sid in arch_m.slot_patch_stats
            }
            depth_indices = {
                depth: FaissVectorIndex.load(arch_dir, f"depth_{depth}")
                for depth in arch_m.depth_levels
            }
            patch_indices = {
                scale: FaissVectorIndex.load(arch_dir, f"patch_s{scale}")
                for scale in arch_m.patch_scales
            }
            archetypes[obj_cls] = _ArchetypeBankState(
                object_class=obj_cls,
                sample_count=arch_m.sample_count,
                parent_index=parent_index,
                parent_stats=arch_m.parent_stats,
                slot_metas=dict(arch_m.slot_metas),
                slot_indices=slot_indices,
                slot_stats=dict(arch_m.slot_stats),
                slot_patch_indices=slot_patch_indices,
                slot_patch_stats=dict(arch_m.slot_patch_stats),
                depth_indices=depth_indices,
                depth_stats={int(k): v for k, v in arch_m.depth_stats.items()},
                patch_indices=patch_indices,
                patch_stats={int(k): v for k, v in arch_m.patch_stats.items()},
            )

        return cls(
            dim=manifest.dim,
            model_name=manifest.model_name,
            layer=manifest.layer,
            embedding_config=manifest.embedding_config,
            config=manifest.bank_config,
            canvas_size=manifest.canvas_size,
            tile_scales=manifest.tile_scales,
            archetypes=archetypes,
        )


def compute_tile_coverage_overlay(localized: LocalizedObjectResult) -> NDArray[np.float32]:
    """Return canonical tile coverage counts for ``localized`` using Phase 2 helper."""
    return reconstruct_tile_coverage_map(localized.tile_grid)
