"""Symmetry-aware hierarchical slot matching and multi-archetype recognition."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import linear_sum_assignment

from hfor.extraction.canonicalize import normalize_angle_deg
from hfor.models.features import (
    ShapeFeatureConfig,
    compute_node_area,
    extract_shape_feature_vector,
    rotate_points_xy,
)
from hfor.models.reference_bank import ArchetypeReferenceModel, NominalReferenceBank
from hfor.schema.graph import HierarchyGraph, HierarchyNode


class MatcherConfig(BaseModel):
    """Configuration for rotational-symmetry-aware hierarchical slot assignment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    position_weight: float = Field(default=7.0, ge=0.0, allow_inf_nan=False)
    scale_weight: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)
    descriptor_weight: float = Field(default=1.5, ge=0.0, allow_inf_nan=False)
    subtree_mismatch_penalty: float = Field(default=0.75, ge=0.0, allow_inf_nan=False)
    max_match_cost: float = Field(default=1.85, gt=0.0, allow_inf_nan=False)
    unmatched_slot_penalty: float = Field(default=2.5, gt=0.0, allow_inf_nan=False)
    unmatched_node_penalty: float = Field(default=2.5, gt=0.0, allow_inf_nan=False)
    off_center_min_radius: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)
    angle_dedup_tol_deg: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    coarse_angle_step_deg: float = Field(default=10.0, gt=0.0, allow_inf_nan=False)


class SlotMatch(BaseModel):
    """Single matched pair linking an observed graph node to a prototype slot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    depth: int = Field(ge=0)
    match_cost: float = Field(ge=0.0, allow_inf_nan=False)
    position_error: float = Field(ge=0.0, allow_inf_nan=False)
    scale_log_error: float = Field(ge=0.0, allow_inf_nan=False)
    descriptor_distance: float = Field(ge=0.0, allow_inf_nan=False)


class TreeMatchResult(BaseModel):
    """Complete hierarchical alignment result between a graph and an archetype."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_class: str = Field(min_length=1)
    aligned_root_angle_deg: float = Field(allow_inf_nan=False)
    matches: tuple[SlotMatch, ...]
    node_to_slot: dict[str, str]
    slot_to_node: dict[str, str]
    missing_slots: tuple[tuple[str, str], ...] = ()
    extra_node_ids: tuple[str, ...] = ()
    abnormal_depth_node_ids: tuple[str, ...] = ()
    total_cost: float = Field(ge=0.0, allow_inf_nan=False)
    root_descriptor_distance: float = Field(ge=0.0, allow_inf_nan=False)
    matched_slot_ratio: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


@dataclass(frozen=True)
class _AngleEvaluation:
    """Internal result of evaluating hierarchical assignment at one candidate angle."""

    angle_deg: float
    matches: tuple[SlotMatch, ...]
    node_to_slot: dict[str, str]
    slot_to_node: dict[str, str]
    missing_slots: tuple[tuple[str, str], ...]
    extra_node_ids: tuple[str, ...]
    abnormal_depth_node_ids: tuple[str, ...]
    total_cost: float
    root_descriptor_distance: float


def _circular_angle_diff_deg(a: float, b: float) -> float:
    """Return absolute shortest angular difference in ``[0, 180]`` degrees."""
    return abs(normalize_angle_deg(a - b))


def _deduplicate_angles(angles: list[float], tol_deg: float) -> list[float]:
    """Deduplicate candidate angles on the circle within ``tol_deg``."""
    unique: list[float] = []
    for raw in angles:
        ang = normalize_angle_deg(raw)
        if not any(_circular_angle_diff_deg(ang, existing) < tol_deg for existing in unique):
            unique.append(ang)
    return unique


def _collect_subtree_ids(graph: HierarchyGraph, start_node_id: str) -> list[str]:
    """Return ``start_node_id`` and all descendant node IDs in BFS order."""
    collected: list[str] = []
    queue: deque[str] = deque([start_node_id])
    while queue:
        nid = queue.popleft()
        collected.append(nid)
        for child in graph.children_of(nid):
            queue.append(child.node_id)
    return collected


def _generate_candidate_angles(
    graph: HierarchyGraph,
    archetype: ArchetypeReferenceModel,
    obs_root_offsets: dict[str, NDArray[np.float64]],
    cfg: MatcherConfig,
) -> list[float]:
    """Generate exact multi-depth constellation candidate angles plus grid fallback."""
    root = graph.get_node(graph.root_node_id)
    candidates: list[float] = [
        normalize_angle_deg(root.pose.angle_deg + 90.0 * k) for k in range(4)
    ]

    for depth in range(1, archetype.max_depth + 1):
        obs_nodes = graph.nodes_at_depth(depth)
        proto_slots = archetype.slots_at_depth(depth)
        for node in obs_nodes:
            off = obs_root_offsets[node.node_id]
            if float(np.hypot(off[0], off[1])) < cfg.off_center_min_radius:
                continue
            obs_ang = math.degrees(math.atan2(float(off[1]), float(off[0])))
            for pslot in proto_slots:
                px = pslot.canonical_root_offset.x
                py = pslot.canonical_root_offset.y
                if math.hypot(px, py) < cfg.off_center_min_radius:
                    continue
                ref_ang = math.degrees(math.atan2(py, px))
                candidates.append(normalize_angle_deg(obs_ang - ref_ang))

    step = max(cfg.coarse_angle_step_deg, 1.0)
    grid_count = max(1, round(360.0 / step))
    for k in range(grid_count):
        candidates.append(normalize_angle_deg(-180.0 + k * (360.0 / grid_count)))

    return _deduplicate_angles(candidates, cfg.angle_dedup_tol_deg)


def _evaluate_candidate_angle(
    theta_deg: float,
    *,
    graph: HierarchyGraph,
    archetype: ArchetypeReferenceModel,
    obs_root_offsets: dict[str, NDArray[np.float64]],
    obs_features: dict[str, NDArray[np.float64]],
    obs_areas: dict[str, float],
    proto_means: dict[str, NDArray[np.float64]],
    cfg: MatcherConfig,
) -> _AngleEvaluation:
    """Solve top-down level-by-level gated Hungarian assignment at ``theta_deg``."""
    root_id = graph.root_node_id
    root_slot_id = archetype.root_slot_id
    root_feat = obs_features[root_id]
    root_proto_mean = proto_means[root_slot_id]
    root_desc_dist = float(np.linalg.norm(root_feat - root_proto_mean) / math.sqrt(len(root_feat)))

    matches: list[SlotMatch] = [
        SlotMatch(
            node_id=root_id,
            slot_id=root_slot_id,
            depth=0,
            match_cost=cfg.descriptor_weight * root_desc_dist,
            position_error=0.0,
            scale_log_error=0.0,
            descriptor_distance=root_desc_dist,
        )
    ]
    node_to_slot: dict[str, str] = {root_id: root_slot_id}
    slot_to_node: dict[str, str] = {root_slot_id: root_id}
    missing_slots: list[tuple[str, str]] = []
    extra_node_ids: list[str] = []
    abnormal_depth_node_ids: list[str] = []

    queue: deque[tuple[str, str]] = deque([(root_id, root_slot_id)])
    while queue:
        obs_parent_id, proto_parent_id = queue.popleft()
        obs_children = graph.children_of(obs_parent_id)
        proto_children = archetype.children_of(proto_parent_id)

        if not proto_children:
            for child in obs_children:
                for sub_id in _collect_subtree_ids(graph, child.node_id):
                    abnormal_depth_node_ids.append(sub_id)
            continue

        if not obs_children:
            for pslot in proto_children:
                missing_slots.append((obs_parent_id, pslot.slot_id))
            continue

        n_obs = len(obs_children)
        n_proto = len(proto_children)
        parent_area = max(obs_areas[obs_parent_id], 1e-6)

        raw_offsets = np.vstack([obs_root_offsets[child.node_id] for child in obs_children])
        rotated_offsets = rotate_points_xy(raw_offsets, -theta_deg)

        cost_mat = np.zeros((n_obs, n_proto), dtype=np.float64)
        pos_errs = np.zeros((n_obs, n_proto), dtype=np.float64)
        scale_errs = np.zeros((n_obs, n_proto), dtype=np.float64)
        desc_dists = np.zeros((n_obs, n_proto), dtype=np.float64)

        for r, child in enumerate(obs_children):
            c_area = max(obs_areas[child.node_id], 1e-6)
            obs_scale_ratio = math.sqrt(c_area / parent_area)
            c_feat = obs_features[child.node_id]
            c_has_children = bool(child.child_ids)

            for c, pslot in enumerate(proto_children):
                pos_err = math.hypot(
                    float(rotated_offsets[r, 0]) - pslot.canonical_root_offset.x,
                    float(rotated_offsets[r, 1]) - pslot.canonical_root_offset.y,
                )
                scale_err = abs(
                    math.log(max(obs_scale_ratio, 1e-6) / max(pslot.mean_scale_ratio, 1e-6))
                )
                p_mean = proto_means[pslot.slot_id]
                desc_dist = float(np.linalg.norm(c_feat - p_mean) / math.sqrt(len(c_feat)))
                subtree_pen = (
                    cfg.subtree_mismatch_penalty
                    if c_has_children != bool(pslot.child_slot_ids)
                    else 0.0
                )

                pos_errs[r, c] = pos_err
                scale_errs[r, c] = scale_err
                desc_dists[r, c] = desc_dist
                cost_mat[r, c] = (
                    cfg.position_weight * pos_err
                    + cfg.scale_weight * scale_err
                    + cfg.descriptor_weight * desc_dist
                    + subtree_pen
                )

        # Pad with per-row dummy unmatched columns so extra nodes do not steal missing slots.
        aug = np.full((n_obs, n_proto + n_obs), cfg.max_match_cost + 1e6, dtype=np.float64)
        aug[:, :n_proto] = cost_mat
        for r in range(n_obs):
            aug[r, n_proto + r] = cfg.max_match_cost + 1e-9

        row_ind, col_ind = linear_sum_assignment(aug)
        matched_rows: set[int] = set()
        matched_cols: set[int] = set()

        for r_idx, c_idx in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
            if c_idx < n_proto and float(cost_mat[r_idx, c_idx]) <= cfg.max_match_cost:
                child_node = obs_children[r_idx]
                pslot = proto_children[c_idx]
                matched_rows.add(r_idx)
                matched_cols.add(c_idx)
                node_to_slot[child_node.node_id] = pslot.slot_id
                slot_to_node[pslot.slot_id] = child_node.node_id
                matches.append(
                    SlotMatch(
                        node_id=child_node.node_id,
                        slot_id=pslot.slot_id,
                        depth=child_node.depth,
                        match_cost=float(cost_mat[r_idx, c_idx]),
                        position_error=float(pos_errs[r_idx, c_idx]),
                        scale_log_error=float(scale_errs[r_idx, c_idx]),
                        descriptor_distance=float(desc_dists[r_idx, c_idx]),
                    )
                )
                queue.append((child_node.node_id, pslot.slot_id))

        for c_idx, pslot in enumerate(proto_children):
            if c_idx not in matched_cols:
                missing_slots.append((obs_parent_id, pslot.slot_id))

        for r_idx, child_node in enumerate(obs_children):
            if r_idx not in matched_rows:
                for sub_id in _collect_subtree_ids(graph, child_node.node_id):
                    sub_node = graph.get_node(sub_id)
                    if sub_node.depth > archetype.max_depth:
                        abnormal_depth_node_ids.append(sub_id)
                    else:
                        extra_node_ids.append(sub_id)

    total_cost = (
        sum(m.match_cost for m in matches)
        + float(len(missing_slots)) * cfg.unmatched_slot_penalty
        + float(len(extra_node_ids) + len(abnormal_depth_node_ids)) * cfg.unmatched_node_penalty
    )

    return _AngleEvaluation(
        angle_deg=normalize_angle_deg(theta_deg),
        matches=tuple(matches),
        node_to_slot=node_to_slot,
        slot_to_node=slot_to_node,
        missing_slots=tuple(missing_slots),
        extra_node_ids=tuple(extra_node_ids),
        abnormal_depth_node_ids=tuple(abnormal_depth_node_ids),
        total_cost=total_cost,
        root_descriptor_distance=root_desc_dist,
    )


def _refine_root_angle(
    base_eval: _AngleEvaluation,
    *,
    archetype: ArchetypeReferenceModel,
    obs_root_offsets: dict[str, NDArray[np.float64]],
    cfg: MatcherConfig,
) -> float:
    """Refine root orientation using outlier-resistant trimmed residuals across off-center nodes."""
    residuals: list[tuple[float, float]] = []
    for match in base_eval.matches:
        if match.depth == 0:
            continue
        off = obs_root_offsets[match.node_id]
        obs_r = float(np.hypot(off[0], off[1]))
        pslot = archetype.get_slot(match.slot_id)
        ref_r = math.hypot(pslot.canonical_root_offset.x, pslot.canonical_root_offset.y)
        if obs_r < cfg.off_center_min_radius or ref_r < cfg.off_center_min_radius:
            continue
        obs_ang = math.degrees(math.atan2(float(off[1]), float(off[0])))
        ref_ang = math.degrees(
            math.atan2(pslot.canonical_root_offset.y, pslot.canonical_root_offset.x)
        )
        delta = normalize_angle_deg(obs_ang - ref_ang - base_eval.angle_deg)
        residuals.append((delta, ref_r))

    if not residuals:
        return base_eval.angle_deg

    if len(residuals) >= 3:
        # Drop the single largest angular outlier (e.g. a spatially drifted child).
        worst_idx = max(range(len(residuals)), key=lambda idx: abs(residuals[idx][0]))
        kept = [item for idx, item in enumerate(residuals) if idx != worst_idx]
    else:
        kept = residuals

    total_weight = sum(w for _, w in kept)
    if total_weight <= 1e-12:
        return base_eval.angle_deg
    weighted_delta = sum(d * w for d, w in kept) / total_weight
    return normalize_angle_deg(base_eval.angle_deg + weighted_delta)


def match_graph_to_archetype(
    graph: HierarchyGraph,
    archetype: ArchetypeReferenceModel,
    *,
    config: MatcherConfig | None = None,
    feature_config: ShapeFeatureConfig | None = None,
) -> TreeMatchResult:
    """Align ``graph`` to ``archetype`` resolving parent rotational symmetries."""
    cfg = config if config is not None else MatcherConfig()
    f_cfg = feature_config if feature_config is not None else ShapeFeatureConfig()

    root: HierarchyNode = graph.get_node(graph.root_node_id)
    obs_areas: dict[str, float] = {node.node_id: compute_node_area(node) for node in graph.nodes}
    root_scale = math.sqrt(max(obs_areas[root.node_id], 1e-6))

    obs_root_offsets: dict[str, NDArray[np.float64]] = {}
    obs_features: dict[str, NDArray[np.float64]] = {}
    for node in graph.nodes:
        obs_root_offsets[node.node_id] = np.array(
            [
                (node.pose.center.x - root.pose.center.x) / root_scale,
                (node.pose.center.y - root.pose.center.y) / root_scale,
            ],
            dtype=np.float64,
        )
        obs_features[node.node_id] = extract_shape_feature_vector(node, f_cfg)

    proto_means: dict[str, NDArray[np.float64]] = {
        slot_id: np.asarray(slot.scorer_params.mean, dtype=np.float64)
        for slot_id, slot in archetype.slots.items()
    }

    candidates = _generate_candidate_angles(graph, archetype, obs_root_offsets, cfg)
    best_eval: _AngleEvaluation | None = None
    for theta in candidates:
        cand_eval = _evaluate_candidate_angle(
            theta,
            graph=graph,
            archetype=archetype,
            obs_root_offsets=obs_root_offsets,
            obs_features=obs_features,
            obs_areas=obs_areas,
            proto_means=proto_means,
            cfg=cfg,
        )
        if best_eval is None or cand_eval.total_cost < best_eval.total_cost:
            best_eval = cand_eval

    assert best_eval is not None

    refined_theta = _refine_root_angle(
        best_eval,
        archetype=archetype,
        obs_root_offsets=obs_root_offsets,
        cfg=cfg,
    )
    if _circular_angle_diff_deg(refined_theta, best_eval.angle_deg) > 1e-6:
        refined_eval = _evaluate_candidate_angle(
            refined_theta,
            graph=graph,
            archetype=archetype,
            obs_root_offsets=obs_root_offsets,
            obs_features=obs_features,
            obs_areas=obs_areas,
            proto_means=proto_means,
            cfg=cfg,
        )
        if refined_eval.total_cost <= best_eval.total_cost + 0.1:
            best_eval = refined_eval

    expected_slots = max(len(archetype.slots), 1)
    matched_ratio = min(1.0, len(best_eval.matches) / expected_slots)

    return TreeMatchResult(
        object_class=archetype.object_class,
        aligned_root_angle_deg=best_eval.angle_deg,
        matches=best_eval.matches,
        node_to_slot=best_eval.node_to_slot,
        slot_to_node=best_eval.slot_to_node,
        missing_slots=best_eval.missing_slots,
        extra_node_ids=best_eval.extra_node_ids,
        abnormal_depth_node_ids=best_eval.abnormal_depth_node_ids,
        total_cost=best_eval.total_cost,
        root_descriptor_distance=best_eval.root_descriptor_distance,
        matched_slot_ratio=matched_ratio,
    )


def identify_best_archetype(
    graph: HierarchyGraph,
    bank: NominalReferenceBank,
    *,
    config: MatcherConfig | None = None,
) -> tuple[str, TreeMatchResult]:
    """Identify the best-matching archetype in ``bank`` for an unlabeled ``graph``."""
    if not bank.archetypes:
        msg = "NominalReferenceBank contains zero archetypes."
        raise ValueError(msg)

    best_class: str | None = None
    best_result: TreeMatchResult | None = None
    for object_class in bank.list_object_classes():
        archetype = bank.get_archetype(object_class)
        res = match_graph_to_archetype(
            graph,
            archetype,
            config=config,
            feature_config=bank.feature_config,
        )
        if best_result is None:
            best_class = object_class
            best_result = res
            continue
        if res.total_cost < best_result.total_cost - 1e-9 or (
            abs(res.total_cost - best_result.total_cost) <= 1e-9
            and res.matched_slot_ratio > best_result.matched_slot_ratio
        ):
            best_class = object_class
            best_result = res

    assert best_class is not None and best_result is not None
    return (best_class, best_result)
