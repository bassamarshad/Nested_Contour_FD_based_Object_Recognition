"""Fused Phase 4 micro-anomaly scorer combining S_mem, S_JEPA, and S_struct."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.anomaly.types import (
    FusedScorerConfig,
    NodeFusedScore,
    ObjectFusedAnomalyResult,
    ObjectStructuralScoreResult,
    StageTimingMs,
)
from hfor.embeddings.extractor import build_embedding_ref
from hfor.embeddings.types import ObjectEmbeddingBundle
from hfor.jepa.types import ObjectJepaScoreResult
from hfor.localization.canonicalize import project_canonical_heatmap_to_image
from hfor.localization.types import CanonicalFrameTransform, LocalizedObjectResult
from hfor.memory_bank.types import ObjectMemoryScoreResult
from hfor.schema.graph import (
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    HierarchyNode,
    JepaResidual,
    StatisticalScores,
)


class FusedAnomalyScorer:
    """Fuse S_mem, S_JEPA, and S_struct into HierarchyGraph and spatial heatmaps."""

    def __init__(self, config: FusedScorerConfig | None = None) -> None:
        self.config = config if config is not None else FusedScorerConfig()

    def _severity(self, score: float) -> AnomalySeverity:
        cfg = self.config
        if score < cfg.subtle_upper:
            return AnomalySeverity.SUBTLE
        if score < cfg.moderate_upper:
            return AnomalySeverity.MODERATE
        return AnomalySeverity.SEVERE

    def score(
        self,
        localized: LocalizedObjectResult,
        *,
        bundle: ObjectEmbeddingBundle,
        memory_result: ObjectMemoryScoreResult,
        jepa_result: ObjectJepaScoreResult,
        structural_result: ObjectStructuralScoreResult,
        inline_vectors: bool = False,
        timing_ms: StageTimingMs | None = None,
    ) -> ObjectFusedAnomalyResult:
        """Combine modality scores, attribute failure modes, and build ``HierarchyGraph``."""
        cfg = self.config
        graph = localized.graph
        node_scores: dict[str, NodeFusedScore] = {}
        node_flags_map: dict[str, list[AnomalyFlag]] = {n.node_id: [] for n in graph.nodes}
        summary_flags: list[AnomalyFlag] = []

        # Missing child slots detected structurally belong on their parent node + summary
        for miss in structural_result.missing_slots:
            node_flags_map.setdefault(miss.parent_node_id, []).append(miss.flag)
            summary_flags.append(miss.flag)

        for node in graph.nodes:
            nid = node.node_id
            mem_node = memory_result.node_scores.get(nid)
            jepa_node = jepa_result.node_scores.get(nid)
            struct_node = structural_result.node_scores.get(nid)

            s_mem = mem_node.memory_bank_score if mem_node is not None else 0.0
            s_jepa = jepa_node.jepa_residual_score if jepa_node is not None else 0.0
            s_struct = struct_node.structural_delta_score if struct_node is not None else 0.0

            s_total = cfg.w_mem * s_mem + cfg.w_jepa * s_jepa + cfg.w_struct * s_struct
            matched_sid = (
                struct_node.matched_slot_id
                if struct_node is not None and struct_node.matched_slot_id is not None
                else (
                    mem_node.matched_slot_id
                    if mem_node is not None
                    else (jepa_node.matched_slot_id if jepa_node is not None else None)
                )
            )

            slot_mem = mem_node.slot_normalized_score if mem_node is not None else 0.0
            mem_fired = s_mem >= cfg.mem_trigger or (
                node.parent_id is not None and slot_mem >= cfg.slot_mem_trigger
            )
            jepa_fired = s_jepa >= cfg.jepa_trigger
            struct_fired = s_struct >= cfg.struct_trigger and struct_node is not None
            is_node_anomalous = (
                s_total >= cfg.fused_threshold or mem_fired or jepa_fired or struct_fired
            )

            emitted_flags: list[AnomalyFlag] = []
            primary_modality: str = "nominal"
            primary_type: AnomalyType | None = None

            if is_node_anomalous:
                struct_flags = list(struct_node.flags) if struct_node is not None else []
                only_shape_struct = bool(struct_flags) and all(
                    fl.anomaly_type == AnomalyType.SHAPE_DEFECT for fl in struct_flags
                )
                # When a motif_swap triggers both shape and a dominant JEPA contextual mismatch,
                # attribute JEPA_CONTEXT_MISMATCH as primary failure mode.
                jepa_overrides_shape = (
                    only_shape_struct
                    and jepa_fired
                    and s_jepa >= cfg.jepa_dominant_ratio * max(s_struct, 1e-6)
                )
                jepa_flag = AnomalyFlag(
                    anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
                    severity=self._severity(max(s_jepa, s_total)),
                    reason=(
                        f"Node '{nid}' latent embedding violates parent-conditioned "
                        f"JEPA expectation (S_JEPA={s_jepa:.2f}, S_mem={s_mem:.2f})."
                    ),
                    target_slot_id=matched_sid,
                    expected_value=1.0,
                    observed_value=s_jepa,
                    delta=s_jepa - 1.0,
                )

                if struct_flags and not jepa_overrides_shape:
                    primary_modality = "structural"
                    emitted_flags.extend(struct_flags)
                    if only_shape_struct and jepa_fired:
                        emitted_flags.append(jepa_flag)
                    primary_type = struct_flags[0].anomaly_type
                elif jepa_fired and (
                    jepa_overrides_shape
                    or not mem_fired
                    or s_jepa >= s_mem
                    or (s_jepa >= 1.25 and s_mem < 2.2 * s_jepa)
                ):
                    primary_modality = "jepa"
                    primary_type = AnomalyType.JEPA_CONTEXT_MISMATCH
                    emitted_flags.append(jepa_flag)
                    if jepa_overrides_shape:
                        emitted_flags.extend(struct_flags)
                elif mem_fired or s_mem >= s_jepa:
                    primary_modality = "memory_bank"
                    primary_type = AnomalyType.APPEARANCE_DEFECT
                    emitted_flags.append(
                        AnomalyFlag(
                            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
                            severity=self._severity(max(s_mem, s_total)),
                            reason=(
                                f"Node '{nid}' exhibits localized appearance deviation from "
                                f"nominal memory bank (S_mem={s_mem:.2f}, S_total={s_total:.2f})."
                            ),
                            target_slot_id=matched_sid,
                            expected_value=1.0,
                            observed_value=s_mem,
                            delta=s_mem - 1.0,
                        )
                    )
                else:
                    primary_modality = "jepa"
                    primary_type = AnomalyType.JEPA_CONTEXT_MISMATCH
                    emitted_flags.append(
                        AnomalyFlag(
                            anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
                            severity=self._severity(s_total),
                            reason=(
                                f"Node '{nid}' fused contextual anomaly score "
                                f"S_total={s_total:.2f} > threshold {cfg.fused_threshold:.2f}."
                            ),
                            target_slot_id=matched_sid,
                            expected_value=cfg.fused_threshold,
                            observed_value=s_total,
                            delta=s_total - cfg.fused_threshold,
                        )
                    )

            node_flags_map[nid].extend(emitted_flags)
            summary_flags.extend(emitted_flags)

            node_scores[nid] = NodeFusedScore(
                node_id=nid,
                matched_slot_id=matched_sid,
                memory_bank_score=s_mem,
                jepa_residual_score=s_jepa,
                structural_delta_score=s_struct,
                fused_anomaly_score=s_total,
                primary_modality=primary_modality,  # type: ignore[arg-type]
                primary_anomaly_type=primary_type,
                is_anomalous=is_node_anomalous,
                flags=tuple(node_flags_map[nid]),
            )

        # Also check tile-level memory bank trigger when node-level pooling stayed below 1.0
        anomalous_tiles = tuple(
            ts.image_bbox
            for ts in memory_result.tile_scores
            if ts.normalized_score >= cfg.mem_trigger
        )
        if not summary_flags and anomalous_tiles:
            top_tile = max(memory_result.tile_scores, key=lambda ts: ts.normalized_score)
            target_nid = top_tile.primary_child_id or graph.root_node_id
            tile_flag = AnomalyFlag(
                anomaly_type=AnomalyType.APPEARANCE_DEFECT,
                severity=self._severity(top_tile.normalized_score),
                reason=(
                    f"Localized patch tile '{top_tile.tile_id}' exceeds memory bank threshold "
                    f"(S_mem={top_tile.normalized_score:.2f})."
                ),
                target_slot_id=node_scores[target_nid].matched_slot_id
                if target_nid in node_scores
                else None,
                expected_value=1.0,
                observed_value=top_tile.normalized_score,
                delta=top_tile.normalized_score - 1.0,
            )
            node_flags_map.setdefault(target_nid, []).append(tile_flag)
            summary_flags.append(tile_flag)
            if target_nid in node_scores:
                prev = node_scores[target_nid]
                node_scores[target_nid] = prev.model_copy(
                    update={
                        "is_anomalous": True,
                        "primary_modality": "memory_bank",
                        "primary_anomaly_type": AnomalyType.APPEARANCE_DEFECT,
                        "flags": tuple(node_flags_map[target_nid]),
                    }
                )

        # Build updated HierarchyGraph v1.0.0
        updated_nodes: list[HierarchyNode] = []
        for node in graph.nodes:
            nid = node.node_id
            f_node = node_scores[nid]
            n_stats = StatisticalScores(
                structural_delta_score=f_node.structural_delta_score,
                memory_bank_score=f_node.memory_bank_score,
                jepa_residual_score=f_node.jepa_residual_score,
                fused_anomaly_score=f_node.fused_anomaly_score,
            )
            node_emb = bundle.node_embeddings.get(nid)
            emb_ref = (
                build_embedding_ref(
                    node_emb.vector,
                    model_name=bundle.model_name,
                    layer=bundle.layer,
                    index_key=node_emb.embedding_ref.index_key,
                    uri=node_emb.embedding_ref.uri,
                    inline_vector=inline_vectors,
                )
                if node_emb is not None
                else node.embedding_ref
            )
            jepa_node = jepa_result.node_scores.get(nid)
            jepa_res = (
                JepaResidual(
                    predictor_name=jepa_result.predictor_name,
                    l2_residual=jepa_node.l2_residual,
                    cosine_distance=jepa_node.cosine_distance,
                    context_node_ids=jepa_node.context_node_ids,
                    predicted_embedding_ref=jepa_node.predicted_embedding_ref,
                )
                if jepa_node is not None
                else node.jepa_residual
            )
            updated_nodes.append(
                node.model_copy(
                    update={
                        "statistical_scores": n_stats,
                        "anomaly_flags": tuple(node_flags_map.get(nid, ())),
                        "embedding_ref": emb_ref,
                        "jepa_residual": jepa_res,
                    }
                )
            )

        is_graph_anomalous = any(ns.is_anomalous for ns in node_scores.values()) or bool(
            structural_result.missing_slots
        )
        updated_graph = graph.model_copy(
            update={
                "nodes": tuple(updated_nodes),
                "is_anomalous": is_graph_anomalous,
                "anomaly_summary": tuple(summary_flags),
            }
        )

        # Determine top overall primary anomaly type across summary_flags
        primary_overall: AnomalyType | None = None
        if summary_flags:
            best_rank: tuple[float, float] = (-1.0, -1.0)
            for ns in node_scores.values():
                if ns.is_anomalous and ns.primary_anomaly_type is not None:
                    peak = max(
                        ns.fused_anomaly_score,
                        ns.memory_bank_score,
                        ns.jepa_residual_score,
                        ns.structural_delta_score,
                    )
                    rank = (ns.fused_anomaly_score, peak)
                    if rank > best_rank:
                        best_rank = rank
                        primary_overall = ns.primary_anomaly_type
            for miss in structural_result.missing_slots:
                miss_rank = (miss.structural_delta_score, miss.structural_delta_score)
                if miss_rank > best_rank:
                    best_rank = miss_rank
                    primary_overall = AnomalyType.MISSING_CHILD
            if primary_overall is None:
                primary_overall = summary_flags[0].anomaly_type

        # Combine canonical & image residual heatmaps
        c_size = localized.canonical_crop.transform.canvas_size
        parent_mask = localized.canonical_crop.canonical_parent_mask > 0
        m_map = (
            memory_result.canonical_score_map
            if memory_result.canonical_score_map is not None
            else np.zeros((c_size, c_size), dtype=np.float32)
        )
        j_map = (
            jepa_result.canonical_jepa_map
            if jepa_result.canonical_jepa_map is not None
            else np.zeros((c_size, c_size), dtype=np.float32)
        )
        s_map = (
            structural_result.canonical_struct_map
            if structural_result.canonical_struct_map is not None
            else np.zeros((c_size, c_size), dtype=np.float32)
        )
        weighted_map = cfg.w_mem * m_map + cfg.w_jepa * j_map + cfg.w_struct * s_map
        peak_map = np.maximum(np.maximum(m_map, j_map), s_map) * 0.85
        canonical_fused = np.maximum(weighted_map, peak_map).astype(np.float32)
        canonical_fused[~parent_mask] = 0.0
        image_fused = project_canonical_heatmap_to_image(
            canonical_fused,
            localized.canonical_crop.transform,
            image_width=graph.image_width,
            image_height=graph.image_height,
        )

        # Extract tight connected-component micro-defect boxes for appearance anomalies
        localized_defect_bboxes: tuple[BoundingBox, ...] = ()
        if is_graph_anomalous and memory_result.canonical_score_map is not None:
            app_node_ids = [
                nid
                for nid, ns in node_scores.items()
                if ns.is_anomalous and ns.primary_anomaly_type == AnomalyType.APPEARANCE_DEFECT
            ]
            region_mask: NDArray[np.uint8] | None = None
            if app_node_ids:
                crop = localized.canonical_crop
                union_mask = np.zeros_like(crop.canonical_parent_mask, dtype=np.uint8)
                has_child_mask = False
                for nid in app_node_ids:
                    if nid == graph.root_node_id:
                        union_mask = np.maximum(union_mask, crop.canonical_parent_mask)
                        has_child_mask = True
                    elif nid in crop.canonical_child_masks:
                        union_mask = np.maximum(union_mask, crop.canonical_child_masks[nid])
                        has_child_mask = True
                region_mask = union_mask if has_child_mask else crop.canonical_parent_mask
            elif anomalous_tiles:
                region_mask = localized.canonical_crop.canonical_parent_mask

            if region_mask is not None and np.any(region_mask > 0):
                localized_defect_bboxes = extract_residual_defect_bboxes(
                    memory_result.canonical_score_map,
                    localized.canonical_crop.transform,
                    region_mask=region_mask,
                    score_threshold=cfg.residual_box_threshold,
                    peak_fraction=cfg.residual_box_peak_fraction,
                    min_area_px=cfg.residual_box_min_area_px,
                    max_boxes=cfg.residual_box_max_boxes,
                )

        max_fused = max((ns.fused_anomaly_score for ns in node_scores.values()), default=0.0)
        return ObjectFusedAnomalyResult(
            graph=updated_graph,
            node_scores=node_scores,
            missing_slots=structural_result.missing_slots,
            max_fused_score=max_fused,
            max_memory_score=max(memory_result.max_node_score, memory_result.max_tile_score),
            max_jepa_score=jepa_result.max_jepa_score,
            max_structural_score=structural_result.max_structural_score,
            is_anomalous=is_graph_anomalous,
            primary_anomaly_type=primary_overall,
            canonical_fused_map=canonical_fused,
            image_fused_map=image_fused,
            canonical_mem_map=m_map,
            canonical_jepa_map=j_map,
            canonical_struct_map=s_map,
            anomalous_tile_bboxes=anomalous_tiles,
            localized_defect_bboxes=localized_defect_bboxes,
            timing_ms=timing_ms if timing_ms is not None else StageTimingMs(),
        )


def extract_residual_defect_bboxes(
    canonical_score_map: NDArray[np.float32],
    transform: CanonicalFrameTransform,
    *,
    region_mask: NDArray[np.uint8] | None = None,
    score_threshold: float = 0.85,
    peak_fraction: float = 0.55,
    min_area_px: int = 8,
    max_boxes: int = 3,
) -> tuple[BoundingBox, ...]:
    """Extract tight image-space defect boxes from a canonical residual score map."""
    if canonical_score_map.ndim != 2:
        msg = f"Expected 2D canonical_score_map, got shape {canonical_score_map.shape}."
        raise ValueError(msg)
    masked = np.asarray(canonical_score_map, dtype=np.float32).copy()
    if region_mask is not None:
        if region_mask.shape != masked.shape:
            msg = f"region_mask shape {region_mask.shape} != score map shape {masked.shape}."
            raise ValueError(msg)
        masked[region_mask == 0] = 0.0

    peak = float(np.max(masked)) if masked.size > 0 else 0.0
    if peak < score_threshold:
        return ()

    thr = max(score_threshold, peak * peak_fraction)
    hot = (masked >= thr).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    hot = np.asarray(cv2.morphologyEx(hot, cv2.MORPH_CLOSE, kernel), dtype=np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
    if num_labels <= 1:
        return ()

    candidates: list[tuple[float, BoundingBox]] = []
    fallback_cands: list[tuple[int, float, BoundingBox]] = []
    for comp_id in range(1, num_labels):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        left = int(stats[comp_id, cv2.CC_STAT_LEFT])
        top = int(stats[comp_id, cv2.CC_STAT_TOP])
        width = max(1, int(stats[comp_id, cv2.CC_STAT_WIDTH]))
        height = max(1, int(stats[comp_id, cv2.CC_STAT_HEIGHT]))
        comp_peak = float(np.max(masked[labels == comp_id]))
        c_bbox = BoundingBox(x=float(left), y=float(top), width=float(width), height=float(height))
        img_bbox = transform.to_image_bbox(c_bbox)
        fallback_cands.append((area, comp_peak, img_bbox))
        if area >= min_area_px:
            candidates.append((comp_peak, img_bbox))

    if candidates:
        candidates.sort(key=lambda item: -item[0])
        return tuple(box for _, box in candidates[:max_boxes])
    if fallback_cands:
        fallback_cands.sort(key=lambda item: (-item[0], -item[1]))
        return (fallback_cands[0][2],)
    return ()


def collect_predicted_anomaly_bboxes(result: ObjectFusedAnomalyResult) -> tuple[BoundingBox, ...]:
    """Collect predicted image-space bounding boxes for localization evaluation."""
    boxes: list[BoundingBox] = []
    node_map = {n.node_id: n for n in result.graph.nodes}

    for miss in result.missing_slots:
        boxes.append(miss.expected_image_bbox)

    has_appearance_box_consumer = False
    appearance_fallback_boxes: list[BoundingBox] = []
    for nid, n_score in result.node_scores.items():
        if not n_score.is_anomalous:
            continue
        node = node_map.get(nid)
        if node is None:
            continue
        if n_score.primary_anomaly_type == AnomalyType.APPEARANCE_DEFECT:
            has_appearance_box_consumer = True
            if node.parent_id is not None:
                appearance_fallback_boxes.append(node.bbox)
        elif node.parent_id is not None:
            boxes.append(node.bbox)

    if result.localized_defect_bboxes and (
        has_appearance_box_consumer or result.anomalous_tile_bboxes
    ):
        boxes.extend(result.localized_defect_bboxes)
    else:
        boxes.extend(appearance_fallback_boxes)
        if result.anomalous_tile_bboxes:
            boxes.extend(result.anomalous_tile_bboxes[:3])

    if not boxes and result.is_anomalous:
        root_node = node_map.get(result.graph.root_node_id)
        if root_node is not None:
            boxes.append(root_node.bbox)

    return tuple(boxes)


def summarize_fused_results(results: Sequence[ObjectFusedAnomalyResult]) -> dict[str, object]:
    """Return a JSON-serializable summary payload across inspected objects."""
    return {
        "object_count": len(results),
        "anomalous_count": sum(1 for r in results if r.is_anomalous),
        "objects": [
            {
                "graph_id": r.graph.graph_id,
                "object_class": r.graph.object_class,
                "is_anomalous": r.is_anomalous,
                "primary_anomaly_type": (
                    r.primary_anomaly_type.value if r.primary_anomaly_type is not None else None
                ),
                "max_fused_score": round(r.max_fused_score, 4),
                "max_memory_score": round(r.max_memory_score, 4),
                "max_jepa_score": round(r.max_jepa_score, 4),
                "max_structural_score": round(r.max_structural_score, 4),
                "anomaly_flag_count": len(r.graph.anomaly_summary),
            }
            for r in results
        ],
    }
