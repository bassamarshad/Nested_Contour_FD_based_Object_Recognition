"""Structural, geometric, and statistical micro-anomaly scoring pipeline."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.anomaly.matcher import MatcherConfig, identify_best_archetype, match_graph_to_archetype
from hfor.extraction.pipeline import (
    ExtractionConfig,
    extract_all_hierarchy_graphs,
    extract_hierarchy_graph,
)
from hfor.models.features import (
    compute_node_area,
    compute_symmetry_aware_procrustes_metrics,
    extract_shape_feature_vector,
    rotate_points_xy,
)
from hfor.models.reference_bank import ArchetypeReferenceModel, NominalReferenceBank, SlotPrototype
from hfor.models.scorers import SlotStatisticalScorer
from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    HierarchyGraph,
    HierarchyNode,
    Point2D,
    StatisticalScores,
)

ShapeScorerMode: TypeAlias = Literal["consensus", "mahalanobis", "iforest", "ocsvm"]
CompiledBankScorers: TypeAlias = dict[str, dict[str, SlotStatisticalScorer]]


class ScoringConfig(BaseModel):
    """Thresholds and mode selection for Pass 1 micro-anomaly detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shape_scorer_mode: ShapeScorerMode = "consensus"
    spatial_drift_min_threshold: float = Field(default=0.045, gt=0.0, allow_inf_nan=False)
    spatial_drift_sigma_multiplier: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    scale_shift_min_threshold: float = Field(default=0.10, gt=0.0, allow_inf_nan=False)
    scale_shift_sigma_multiplier: float = Field(default=4.5, gt=0.0, allow_inf_nan=False)
    rotation_shift_min_deg: float = Field(default=12.0, gt=0.0, allow_inf_nan=False)
    rotation_shift_sigma_multiplier: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    rotation_nc_gain_min: float = Field(default=0.18, gt=0.0, allow_inf_nan=False)
    procrustes_disparity_min_threshold: float = Field(default=0.015, gt=0.0, allow_inf_nan=False)
    procrustes_disparity_sigma_multiplier: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    severe_score_threshold: float = Field(default=2.0, gt=1.0, allow_inf_nan=False)
    moderate_score_threshold: float = Field(default=1.25, gt=1.0, allow_inf_nan=False)


class LocalizedAnomalyRegion(BaseModel):
    """Pixel-space localized anomaly region for downstream reporting and rendering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    anomaly_type: AnomalyType
    severity: AnomalySeverity
    slot_id: str | None = None
    node_id: str | None = None
    bbox: BoundingBox
    contour_points: tuple[Point2D, ...] = ()
    expected_center: Point2D | None = None
    observed_center: Point2D | None = None
    score: float = Field(ge=0.0, allow_inf_nan=False)
    reason: str = Field(min_length=1)


class InspectionReport(BaseModel):
    """Complete Pass 1 inspection output containing scored graph and localized regions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    object_class: str = Field(min_length=1)
    is_anomalous: bool
    max_fused_score: float = Field(ge=0.0, allow_inf_nan=False)
    aligned_root_angle_deg: float = Field(allow_inf_nan=False)
    matched_slot_count: int = Field(ge=0)
    expected_slot_count: int = Field(ge=1)
    missing_slot_ids: tuple[str, ...] = ()
    extra_node_ids: tuple[str, ...] = ()
    abnormal_depth_node_ids: tuple[str, ...] = ()
    scored_graph: HierarchyGraph
    localized_regions: tuple[LocalizedAnomalyRegion, ...] = ()


def _severity_from_ratio(ratio: float, cfg: ScoringConfig) -> AnomalySeverity:
    """Map a normalized threshold ratio (>= 1.0) to qualitative severity."""
    if ratio >= cfg.severe_score_threshold:
        return AnomalySeverity.SEVERE
    if ratio >= cfg.moderate_score_threshold:
        return AnomalySeverity.MODERATE
    return AnomalySeverity.SUBTLE


def _project_expected_center(
    parent_node: HierarchyNode,
    slot: SlotPrototype,
    *,
    root_angle_deg: float,
) -> Point2D:
    """Project a child slot's canonical parent-relative center into image pixels."""
    parent_scale = math.sqrt(max(compute_node_area(parent_node), 1e-6))
    offset_local = np.array(
        [[slot.canonical_parent_offset.x, slot.canonical_parent_offset.y]],
        dtype=np.float64,
    )
    offset_img = rotate_points_xy(offset_local, root_angle_deg)[0] * parent_scale
    return Point2D(
        x=parent_node.pose.center.x + float(offset_img[0]),
        y=parent_node.pose.center.y + float(offset_img[1]),
    )


def _project_missing_slot_geometry(
    parent_node: HierarchyNode,
    slot: SlotPrototype,
    *,
    root_angle_deg: float,
    root_scale: float,
) -> tuple[Point2D, BoundingBox, tuple[Point2D, ...]]:
    """Project a missing prototype slot's center, bbox, and contour into image pixels."""
    expected_center = _project_expected_center(
        parent_node,
        slot,
        root_angle_deg=root_angle_deg,
    )
    canon_arr = np.asarray(
        [(pt.x, pt.y) for pt in slot.canonical_contour_points],
        dtype=np.float64,
    )
    rotated_pts = rotate_points_xy(canon_arr, root_angle_deg) * root_scale
    img_pts = rotated_pts + np.array([expected_center.x, expected_center.y], dtype=np.float64)

    min_xy = np.min(img_pts, axis=0)
    max_xy = np.max(img_pts, axis=0)
    bbox = BoundingBox(
        x=float(min_xy[0]),
        y=float(min_xy[1]),
        width=max(float(max_xy[0] - min_xy[0]), 1e-3),
        height=max(float(max_xy[1] - min_xy[1]), 1e-3),
    )
    contour = tuple(Point2D(x=float(pt[0]), y=float(pt[1])) for pt in img_pts)
    return (expected_center, bbox, contour)


def compile_bank_scorers(bank: NominalReferenceBank) -> CompiledBankScorers:
    """Pre-compile per-archetype, per-slot ``SlotStatisticalScorer`` objects once."""
    return {
        object_class: {
            slot_id: SlotStatisticalScorer.from_parameters(slot.scorer_params)
            for slot_id, slot in archetype.slots.items()
        }
        for object_class, archetype in bank.archetypes.items()
    }


def inspect_graph(
    graph: HierarchyGraph,
    bank: NominalReferenceBank,
    *,
    object_class: str | None = None,
    matcher_config: MatcherConfig | None = None,
    scoring_config: ScoringConfig | None = None,
    compiled_scorers: Mapping[str, Mapping[str, SlotStatisticalScorer]] | None = None,
) -> InspectionReport:
    """Match ``graph`` against ``bank``, score every node, and localize micro-anomalies."""
    cfg = scoring_config if scoring_config is not None else ScoringConfig()
    if object_class is not None:
        archetype: ArchetypeReferenceModel = bank.get_archetype(object_class)
        match_result = match_graph_to_archetype(
            graph,
            archetype,
            config=matcher_config,
            feature_config=bank.feature_config,
        )
    else:
        _, match_result = identify_best_archetype(graph, bank, config=matcher_config)
        archetype = bank.get_archetype(match_result.object_class)

    if compiled_scorers is not None and archetype.object_class in compiled_scorers:
        scorers = compiled_scorers[archetype.object_class]
    else:
        scorers = {
            slot_id: SlotStatisticalScorer.from_parameters(slot.scorer_params)
            for slot_id, slot in archetype.slots.items()
        }

    root_node = graph.get_node(graph.root_node_id)
    root_scale = math.sqrt(max(compute_node_area(root_node), 1e-6))
    theta = match_result.aligned_root_angle_deg

    missing_by_parent: dict[str, list[str]] = {}
    for parent_nid, missing_sid in match_result.missing_slots:
        missing_by_parent.setdefault(parent_nid, []).append(missing_sid)

    extra_set = set(match_result.extra_node_ids)
    abnormal_depth_set = set(match_result.abnormal_depth_node_ids)

    node_flags_map: dict[str, list[AnomalyFlag]] = {node.node_id: [] for node in graph.nodes}
    node_scores_map: dict[str, StatisticalScores] = {}
    summary_flags: list[AnomalyFlag] = []
    localized_regions: list[LocalizedAnomalyRegion] = []

    for node in graph.nodes:
        nid = node.node_id
        if nid in match_result.node_to_slot:
            slot_id = match_result.node_to_slot[nid]
            slot = archetype.get_slot(slot_id)
            feat = extract_shape_feature_vector(node, bank.feature_config)
            score_out = scorers[slot_id].score(feat)
            mahal_ratio = score_out.mahalanobis_ratio

            signed_rot, abs_rot, rot_nc_gain, rot_free_disp, is_iso = (
                compute_symmetry_aware_procrustes_metrics(
                    node.contour_points,
                    slot.canonical_contour_points,
                    root_angle_deg=theta,
                )
            )
            procrustes_thresh = max(
                cfg.procrustes_disparity_min_threshold,
                slot.nominal_procrustes_mean
                + cfg.procrustes_disparity_sigma_multiplier * slot.nominal_procrustes_std,
            )
            procrustes_ratio = rot_free_disp / procrustes_thresh

            drift_ratio = 0.0
            scale_ratio_score = 0.0
            rot_ratio = 0.0
            geom_trigger_ratios: list[float] = []

            if node.parent_id is not None:
                parent_node = graph.get_node(node.parent_id)
                parent_area = max(compute_node_area(parent_node), 1e-6)
                parent_scale = math.sqrt(parent_area)
                node_area = max(compute_node_area(node), 1e-6)

                delta_parent = np.array(
                    [
                        [
                            node.pose.center.x - parent_node.pose.center.x,
                            node.pose.center.y - parent_node.pose.center.y,
                        ]
                    ],
                    dtype=np.float64,
                )
                obs_parent_off = rotate_points_xy(delta_parent, -theta)[0] / parent_scale
                drift = math.hypot(
                    float(obs_parent_off[0]) - slot.canonical_parent_offset.x,
                    float(obs_parent_off[1]) - slot.canonical_parent_offset.y,
                )
                drift_thresh = max(
                    cfg.spatial_drift_min_threshold,
                    slot.nominal_drift_mean
                    + cfg.spatial_drift_sigma_multiplier * slot.nominal_drift_std,
                )
                drift_ratio = drift / drift_thresh
                if drift_ratio >= 1.0:
                    sev = _severity_from_ratio(drift_ratio, cfg)
                    reason = (
                        f"Slot '{slot_id}' drifted by {drift:.3f} normalized units "
                        f"(threshold {drift_thresh:.3f})."
                    )
                    flag = AnomalyFlag(
                        anomaly_type=AnomalyType.SPATIAL_DRIFT,
                        severity=sev,
                        reason=reason,
                        target_slot_id=slot_id,
                        expected_value=0.0,
                        observed_value=drift,
                        delta=drift,
                    )
                    node_flags_map[nid].append(flag)
                    summary_flags.append(flag)
                    geom_trigger_ratios.append(drift_ratio)
                    expected_center = _project_expected_center(
                        parent_node,
                        slot,
                        root_angle_deg=theta,
                    )
                    localized_regions.append(
                        LocalizedAnomalyRegion(
                            anomaly_type=AnomalyType.SPATIAL_DRIFT,
                            severity=sev,
                            slot_id=slot_id,
                            node_id=nid,
                            bbox=node.bbox,
                            contour_points=node.contour_points,
                            expected_center=expected_center,
                            observed_center=node.pose.center,
                            score=drift_ratio,
                            reason=reason,
                        )
                    )

                obs_scale_ratio = math.sqrt(node_area / parent_area)
                rel_scale_err = abs(obs_scale_ratio / max(slot.mean_scale_ratio, 1e-6) - 1.0)
                scale_thresh = max(
                    cfg.scale_shift_min_threshold,
                    cfg.scale_shift_sigma_multiplier
                    * (slot.std_scale_ratio / max(slot.mean_scale_ratio, 1e-6)),
                )
                scale_ratio_score = rel_scale_err / scale_thresh
                if scale_ratio_score >= 1.0:
                    sev = _severity_from_ratio(scale_ratio_score, cfg)
                    reason = (
                        f"Slot '{slot_id}' relative scale {obs_scale_ratio:.3f} deviates "
                        f"from nominal {slot.mean_scale_ratio:.3f} ({rel_scale_err:.1%})."
                    )
                    flag = AnomalyFlag(
                        anomaly_type=AnomalyType.SCALE_SHIFT,
                        severity=sev,
                        reason=reason,
                        target_slot_id=slot_id,
                        expected_value=slot.mean_scale_ratio,
                        observed_value=obs_scale_ratio,
                        delta=obs_scale_ratio - slot.mean_scale_ratio,
                    )
                    node_flags_map[nid].append(flag)
                    summary_flags.append(flag)
                    geom_trigger_ratios.append(scale_ratio_score)
                    localized_regions.append(
                        LocalizedAnomalyRegion(
                            anomaly_type=AnomalyType.SCALE_SHIFT,
                            severity=sev,
                            slot_id=slot_id,
                            node_id=nid,
                            bbox=node.bbox,
                            contour_points=node.contour_points,
                            score=scale_ratio_score,
                            reason=reason,
                        )
                    )

                if not slot.is_rotationally_isotropic and not is_iso:
                    rot_thresh = max(
                        cfg.rotation_shift_min_deg,
                        slot.nominal_rot_mean_deg
                        + cfg.rotation_shift_sigma_multiplier * slot.nominal_rot_std_deg,
                    )
                    rot_ratio = abs_rot / rot_thresh
                    if rot_ratio >= 1.0 and rot_nc_gain >= cfg.rotation_nc_gain_min:
                        sev = _severity_from_ratio(rot_ratio, cfg)
                        reason = (
                            f"Slot '{slot_id}' rotated by {signed_rot:+.1f} deg "
                            f"(gain={rot_nc_gain:.2f})."
                        )
                        flag = AnomalyFlag(
                            anomaly_type=AnomalyType.ROTATION_SHIFT,
                            severity=sev,
                            reason=reason,
                            target_slot_id=slot_id,
                            expected_value=0.0,
                            observed_value=signed_rot,
                            delta=signed_rot,
                        )
                        node_flags_map[nid].append(flag)
                        summary_flags.append(flag)
                        geom_trigger_ratios.append(rot_ratio)
                        localized_regions.append(
                            LocalizedAnomalyRegion(
                                anomaly_type=AnomalyType.ROTATION_SHIFT,
                                severity=sev,
                                slot_id=slot_id,
                                node_id=nid,
                                bbox=node.bbox,
                                contour_points=node.contour_points,
                                score=rot_ratio,
                                reason=reason,
                            )
                        )

            scale_triggered = scale_ratio_score >= 1.0
            if cfg.shape_scorer_mode == "mahalanobis":
                shape_triggered = mahal_ratio >= 1.0
            elif cfg.shape_scorer_mode == "iforest":
                shape_triggered = score_out.iforest_anomalous
            elif cfg.shape_scorer_mode == "ocsvm":
                shape_triggered = score_out.ocsvm_anomalous
            elif scale_triggered:
                # Guard scaled contours against rasterization ripple unless defect is strong.
                shape_triggered = procrustes_ratio >= 1.5 and mahal_ratio >= 1.5
            else:
                shape_triggered = (
                    mahal_ratio >= 1.0
                    and (
                        procrustes_ratio >= 0.85
                        or score_out.iforest_anomalous
                        or score_out.ocsvm_anomalous
                        or mahal_ratio >= 1.5
                    )
                ) or procrustes_ratio >= 1.5

            if shape_triggered:
                shape_score_ratio = max(1.0, mahal_ratio, procrustes_ratio)
                sev = _severity_from_ratio(shape_score_ratio, cfg)
                reason = (
                    f"Slot '{slot_id}' shape anomaly (mahal={score_out.mahalanobis_distance:.2f}, "
                    f"procrustes={rot_free_disp:.4f})."
                )
                flag = AnomalyFlag(
                    anomaly_type=AnomalyType.SHAPE_DEFECT,
                    severity=sev,
                    reason=reason,
                    target_slot_id=slot_id,
                    expected_value=slot.nominal_procrustes_mean,
                    observed_value=rot_free_disp,
                    delta=rot_free_disp - slot.nominal_procrustes_mean,
                )
                node_flags_map[nid].append(flag)
                summary_flags.append(flag)
                localized_regions.append(
                    LocalizedAnomalyRegion(
                        anomaly_type=AnomalyType.SHAPE_DEFECT,
                        severity=sev,
                        slot_id=slot_id,
                        node_id=nid,
                        bbox=node.bbox,
                        contour_points=node.contour_points,
                        score=shape_score_ratio,
                        reason=reason,
                    )
                )
            else:
                shape_score_ratio = min(0.95, 0.5 * mahal_ratio)

            missing_children = missing_by_parent.get(nid, [])
            for missing_sid in missing_children:
                missing_slot = archetype.get_slot(missing_sid)
                reason = f"Expected child slot '{missing_sid}' is missing from parent '{slot_id}'."
                flag = AnomalyFlag(
                    anomaly_type=AnomalyType.MISSING_CHILD,
                    severity=AnomalySeverity.SEVERE,
                    reason=reason,
                    target_slot_id=missing_sid,
                    expected_value=1.0,
                    observed_value=0.0,
                    delta=-1.0,
                )
                node_flags_map[nid].append(flag)
                summary_flags.append(flag)
                exp_center, proj_bbox, proj_contour = _project_missing_slot_geometry(
                    node,
                    missing_slot,
                    root_angle_deg=theta,
                    root_scale=root_scale,
                )
                localized_regions.append(
                    LocalizedAnomalyRegion(
                        anomaly_type=AnomalyType.MISSING_CHILD,
                        severity=AnomalySeverity.SEVERE,
                        slot_id=missing_sid,
                        node_id=nid,
                        bbox=proj_bbox,
                        contour_points=proj_contour,
                        expected_center=exp_center,
                        score=2.0,
                        reason=reason,
                    )
                )

            missing_score = 2.0 * len(missing_children)
            if geom_trigger_ratios or missing_children:
                struct_score = max([*geom_trigger_ratios, missing_score])
            else:
                struct_score = 0.5 * min(0.95, max(drift_ratio, scale_ratio_score, rot_ratio))

            has_any_flag = bool(node_flags_map[nid])
            if has_any_flag:
                fused_score = max(1.0, shape_score_ratio, struct_score)
            else:
                fused_score = min(0.95, max(shape_score_ratio, struct_score))

            node_scores_map[nid] = StatisticalScores(
                mahalanobis_distance=score_out.mahalanobis_distance,
                isolation_forest_score=score_out.isolation_forest_score,
                ocsvm_score=score_out.ocsvm_score,
                structural_delta_score=struct_score,
                memory_bank_score=None,
                jepa_residual_score=None,
                fused_anomaly_score=fused_score,
            )
            continue

        if nid in abnormal_depth_set:
            reason = (
                f"Node '{nid}' at depth {node.depth} exceeds expected hierarchy depth "
                f"(max_depth={archetype.max_depth})."
            )
            flag = AnomalyFlag(
                anomaly_type=AnomalyType.ABNORMAL_DEPTH,
                severity=AnomalySeverity.SEVERE,
                reason=reason,
                target_slot_id=None,
                expected_value=float(archetype.max_depth),
                observed_value=float(node.depth),
                delta=float(node.depth - archetype.max_depth),
            )
            node_flags_map[nid].append(flag)
            summary_flags.append(flag)
            node_scores_map[nid] = StatisticalScores(
                structural_delta_score=2.0,
                fused_anomaly_score=2.0,
            )
            localized_regions.append(
                LocalizedAnomalyRegion(
                    anomaly_type=AnomalyType.ABNORMAL_DEPTH,
                    severity=AnomalySeverity.SEVERE,
                    slot_id=None,
                    node_id=nid,
                    bbox=node.bbox,
                    contour_points=node.contour_points,
                    observed_center=node.pose.center,
                    score=2.0,
                    reason=reason,
                )
            )
            continue

        if nid in extra_set:
            parent_slot_label = (
                match_result.node_to_slot.get(node.parent_id, node.parent_id)
                if node.parent_id is not None
                else "root"
            )
            reason = f"Unexpected extra child '{nid}' detected under '{parent_slot_label}'."
            flag = AnomalyFlag(
                anomaly_type=AnomalyType.EXTRA_CHILD,
                severity=AnomalySeverity.SEVERE,
                reason=reason,
                target_slot_id=None,
                expected_value=0.0,
                observed_value=1.0,
                delta=1.0,
            )
            node_flags_map[nid].append(flag)
            summary_flags.append(flag)
            node_scores_map[nid] = StatisticalScores(
                structural_delta_score=2.0,
                fused_anomaly_score=2.0,
            )
            localized_regions.append(
                LocalizedAnomalyRegion(
                    anomaly_type=AnomalyType.EXTRA_CHILD,
                    severity=AnomalySeverity.SEVERE,
                    slot_id=None,
                    node_id=nid,
                    bbox=node.bbox,
                    contour_points=node.contour_points,
                    observed_center=node.pose.center,
                    score=2.0,
                    reason=reason,
                )
            )

    updated_nodes: list[HierarchyNode] = []
    max_fused = 0.0
    for node in graph.nodes:
        nid = node.node_id
        matched_slot_id = match_result.node_to_slot.get(nid)
        if matched_slot_id is not None:
            class_label = archetype.get_slot(matched_slot_id).class_label
        elif nid in abnormal_depth_set:
            class_label = "abnormal_depth_node"
        elif nid in extra_set:
            class_label = "extra_child"
        else:
            class_label = node.class_label

        scores = node_scores_map.get(nid)
        if scores is not None and scores.fused_anomaly_score is not None:
            max_fused = max(max_fused, scores.fused_anomaly_score)

        updated_nodes.append(
            node.model_copy(
                update={
                    "slot_id": matched_slot_id,
                    "class_label": class_label,
                    "statistical_scores": scores,
                    "anomaly_flags": tuple(node_flags_map[nid]),
                }
            )
        )

    canonical_frame = (
        graph.canonical_frame.model_copy(update={"angle_deg": theta})
        if graph.canonical_frame is not None
        else root_node.pose.model_copy(update={"angle_deg": theta})
    )
    is_anomalous = len(summary_flags) > 0
    scored_graph = graph.model_copy(
        update={
            "object_class": archetype.object_class,
            "canonical_frame": canonical_frame,
            "nodes": tuple(updated_nodes),
            "is_anomalous": is_anomalous,
            "anomaly_summary": tuple(summary_flags),
        }
    )

    return InspectionReport(
        schema_version=SCHEMA_VERSION,
        object_class=archetype.object_class,
        is_anomalous=is_anomalous,
        max_fused_score=max_fused,
        aligned_root_angle_deg=theta,
        matched_slot_count=len(match_result.matches),
        expected_slot_count=len(archetype.slots),
        missing_slot_ids=tuple(sid for _, sid in match_result.missing_slots),
        extra_node_ids=match_result.extra_node_ids,
        abnormal_depth_node_ids=match_result.abnormal_depth_node_ids,
        scored_graph=scored_graph,
        localized_regions=tuple(localized_regions),
    )


def inspect_image(
    image: NDArray[np.uint8],
    bank: NominalReferenceBank,
    *,
    source_image_id: str = "unknown",
    object_class: str | None = None,
    extraction_config: ExtractionConfig | None = None,
    matcher_config: MatcherConfig | None = None,
    scoring_config: ScoringConfig | None = None,
    compiled_scorers: Mapping[str, Mapping[str, SlotStatisticalScorer]] | None = None,
) -> InspectionReport:
    """Extract a ``HierarchyGraph`` from ``image`` and inspect it against ``bank``."""
    e_cfg = extraction_config if extraction_config is not None else bank.extraction_config
    graph = extract_hierarchy_graph(
        image,
        source_image_id=source_image_id,
        object_class=object_class if object_class is not None else "unknown",
        config=e_cfg,
    )
    return inspect_graph(
        graph,
        bank,
        object_class=object_class,
        matcher_config=matcher_config,
        scoring_config=scoring_config,
        compiled_scorers=compiled_scorers,
    )


def inspect_scene(
    image: NDArray[np.uint8],
    bank: NominalReferenceBank,
    *,
    source_image_id: str = "unknown",
    object_class: str | None = None,
    extraction_config: ExtractionConfig | None = None,
    matcher_config: MatcherConfig | None = None,
    scoring_config: ScoringConfig | None = None,
    compiled_scorers: Mapping[str, Mapping[str, SlotStatisticalScorer]] | None = None,
) -> list[InspectionReport]:
    """Extract all valid contour trees from ``image`` and inspect each against ``bank``."""
    e_cfg = extraction_config if extraction_config is not None else bank.extraction_config
    graphs = extract_all_hierarchy_graphs(
        image,
        source_image_id=source_image_id,
        object_class=object_class if object_class is not None else "unknown",
        config=e_cfg,
    )
    return [
        inspect_graph(
            graph,
            bank,
            object_class=object_class,
            matcher_config=matcher_config,
            scoring_config=scoring_config,
            compiled_scorers=compiled_scorers,
        )
        for graph in graphs
    ]


class BankInspector:
    """Reusable inspector caching compiled per-slot statistical scorers for a bank."""

    def __init__(
        self,
        bank: NominalReferenceBank,
        *,
        extraction_config: ExtractionConfig | None = None,
        matcher_config: MatcherConfig | None = None,
        scoring_config: ScoringConfig | None = None,
    ) -> None:
        self._bank = bank
        self._extraction_config = (
            extraction_config if extraction_config is not None else bank.extraction_config
        )
        self._matcher_config = matcher_config
        self._scoring_config = scoring_config
        t0 = time.perf_counter()
        self._compiled_scorers = compile_bank_scorers(bank)
        self._compile_time_ms = (time.perf_counter() - t0) * 1000.0

    @property
    def bank(self) -> NominalReferenceBank:
        """Return the underlying immutable ``NominalReferenceBank``."""
        return self._bank

    @property
    def compiled_scorers(self) -> CompiledBankScorers:
        """Return the pre-compiled per-archetype, per-slot statistical scorers."""
        return self._compiled_scorers

    @property
    def compile_time_ms(self) -> float:
        """Return time spent compiling the reference bank scorers in milliseconds."""
        return self._compile_time_ms

    def inspect_graph(
        self,
        graph: HierarchyGraph,
        *,
        object_class: str | None = None,
        matcher_config: MatcherConfig | None = None,
        scoring_config: ScoringConfig | None = None,
    ) -> InspectionReport:
        """Inspect a pre-extracted ``HierarchyGraph`` using cached scorers."""
        return inspect_graph(
            graph,
            self._bank,
            object_class=object_class,
            matcher_config=matcher_config if matcher_config is not None else self._matcher_config,
            scoring_config=scoring_config if scoring_config is not None else self._scoring_config,
            compiled_scorers=self._compiled_scorers,
        )

    def inspect_image(
        self,
        image: NDArray[np.uint8],
        *,
        source_image_id: str = "unknown",
        object_class: str | None = None,
        extraction_config: ExtractionConfig | None = None,
        matcher_config: MatcherConfig | None = None,
        scoring_config: ScoringConfig | None = None,
    ) -> InspectionReport:
        """Extract and inspect the primary object in ``image`` using cached scorers."""
        return inspect_image(
            image,
            self._bank,
            source_image_id=source_image_id,
            object_class=object_class,
            extraction_config=(
                extraction_config if extraction_config is not None else self._extraction_config
            ),
            matcher_config=matcher_config if matcher_config is not None else self._matcher_config,
            scoring_config=scoring_config if scoring_config is not None else self._scoring_config,
            compiled_scorers=self._compiled_scorers,
        )

    def inspect_scene(
        self,
        image: NDArray[np.uint8],
        *,
        source_image_id: str = "unknown",
        object_class: str | None = None,
        extraction_config: ExtractionConfig | None = None,
        matcher_config: MatcherConfig | None = None,
        scoring_config: ScoringConfig | None = None,
    ) -> list[InspectionReport]:
        """Extract and inspect all objects in ``image`` using cached scorers."""
        return inspect_scene(
            image,
            self._bank,
            source_image_id=source_image_id,
            object_class=object_class,
            extraction_config=(
                extraction_config if extraction_config is not None else self._extraction_config
            ),
            matcher_config=matcher_config if matcher_config is not None else self._matcher_config,
            scoring_config=scoring_config if scoring_config is not None else self._scoring_config,
            compiled_scorers=self._compiled_scorers,
        )
