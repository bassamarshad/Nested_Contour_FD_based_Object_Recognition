"""Structural hierarchy delta model ($S_{\\text{struct}}$) using canonical radial profiles."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.anomaly.types import (
    ArchetypeStructuralModel,
    MissingSlotDetection,
    NodeStructuralScore,
    ObjectStructuralScoreResult,
    SlotStructuralPrototype,
    StructuralConfig,
    StructuralModelManifest,
)
from hfor.localization.canonicalize import project_canonical_heatmap_to_image
from hfor.localization.hierarchy import _rotate_delta, normalize_angle_deg
from hfor.localization.types import CanonicalParentCrop
from hfor.memory_bank.coreset import _solve_exact_assignment
from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    HierarchyGraph,
    HierarchyNode,
    Point2D,
)


@dataclass(frozen=True)
class _ShapeDescriptor:
    aspect_ratio: float
    solidity: float
    circularity: float
    radial_profile: NDArray[np.float32]
    radial_contrast: float


def _resample_closed_polygon(
    pts: NDArray[np.float64],
    num_samples: int,
) -> NDArray[np.float64]:
    """Uniformly resample a closed 2D polygon along its perimeter."""
    closed = np.vstack((pts, pts[0:1]))
    diffs = np.diff(closed, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-6:
        return np.repeat(pts[0:1], num_samples, axis=0)
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    sample_s = np.linspace(0.0, total_len, num=num_samples, endpoint=False)
    xs = np.interp(sample_s, cum_len, closed[:, 0])
    ys = np.interp(sample_s, cum_len, closed[:, 1])
    return np.column_stack((xs, ys))


def _compute_contour_shape_descriptor(
    contour_points: Sequence[Point2D],
    parent_pose_angle_deg: float,
    *,
    canonical_mask: NDArray[np.uint8] | None = None,
    radial_bins: int = 72,
) -> _ShapeDescriptor:
    """Compute canonical-frame shape invariants and a normalized radial profile."""
    pts: NDArray[np.float64] | None = None
    if len(contour_points) >= 3:
        raw = np.array([[p.x, p.y] for p in contour_points], dtype=np.float64)
        theta = math.radians(-parent_pose_angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
        pts = raw @ rot.T
    elif canonical_mask is not None and np.count_nonzero(canonical_mask) >= 9:
        binary = np.where(canonical_mask > 0, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if len(largest) >= 3:
                pts = largest.reshape(-1, 2).astype(np.float64)
    if pts is None:
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

    pts_f32 = pts.astype(np.float32)
    area = max(float(cv2.contourArea(pts_f32)), 1.0)
    perimeter = max(float(cv2.arcLength(pts_f32, closed=True)), 1.0)
    hull = cv2.convexHull(pts_f32)
    hull_area = max(float(cv2.contourArea(hull)), area)
    solidity = float(np.clip(area / hull_area, 0.0, 1.0))
    circularity = float(np.clip(4.0 * math.pi * area / (perimeter * perimeter), 0.0, 1.0))

    (_, _), (rw, rh), _ = cv2.minAreaRect(pts_f32)
    major = max(float(rw), float(rh), 1.0)
    minor = max(min(float(rw), float(rh)), 1.0)
    aspect_ratio = major / minor

    dense = _resample_closed_polygon(pts, max(288, radial_bins * 4))
    centroid = np.mean(dense, axis=0)
    rel = dense - centroid
    radii = np.hypot(rel[:, 0], rel[:, 1])
    angles = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2.0 * math.pi)
    bin_idx = np.floor(angles / (2.0 * math.pi) * radial_bins).astype(np.int64) % radial_bins

    profile = np.zeros(radial_bins, dtype=np.float64)
    counts = np.zeros(radial_bins, dtype=np.int64)
    np.add.at(profile, bin_idx, radii)
    np.add.at(counts, bin_idx, 1)

    valid_mask = counts > 0
    if np.any(valid_mask):
        profile[valid_mask] /= counts[valid_mask]
        if not np.all(valid_mask):
            valid_x = np.nonzero(valid_mask)[0].astype(np.float64)
            valid_y = profile[valid_mask]
            # Wrap-around circular interpolation for any sparse angular bin
            ext_x = np.concatenate((valid_x - radial_bins, valid_x, valid_x + radial_bins))
            ext_y = np.concatenate((valid_y, valid_y, valid_y))
            missing = np.nonzero(~valid_mask)[0].astype(np.float64)
            profile[~valid_mask] = np.interp(missing, ext_x, ext_y)
    else:
        profile.fill(1.0)

    mean_r = max(float(np.mean(profile)), 1e-6)
    norm_profile = (profile / mean_r).astype(np.float32)
    radial_contrast = float(np.std(norm_profile))
    return _ShapeDescriptor(
        aspect_ratio=aspect_ratio,
        solidity=solidity,
        circularity=circularity,
        radial_profile=norm_profile,
        radial_contrast=radial_contrast,
    )


def _compare_radial_profiles(
    obs_profile: NDArray[np.float32],
    ref_profile: NDArray[np.float32],
) -> tuple[float, float]:
    """Return ``(best_rotation_deg, aligned_l2_rmse)`` via circular cross-correlation."""
    n_bins = int(ref_profile.shape[0])
    shifts = np.arange(n_bins, dtype=np.int64)
    idx = (np.arange(n_bins)[None, :] + shifts[:, None]) % n_bins
    shifted = obs_profile[idx]
    rmses = np.sqrt(np.mean((shifted - ref_profile[None, :]) ** 2, axis=1))
    min_rmse = float(np.min(rmses))

    # Among symmetry-equivalent shifts near the minimum, pick smallest rotation angle.
    near_best = np.nonzero(rmses <= min_rmse + 0.015)[0]
    best_shift = int(min(near_best, key=lambda s: min(int(s), n_bins - int(s))))
    signed_shift = best_shift if best_shift <= n_bins // 2 else best_shift - n_bins
    shift_deg = float(signed_shift) * (360.0 / float(n_bins))
    return normalize_angle_deg(shift_deg), float(rmses[best_shift])


def _match_graph_nodes_to_slots(
    nodes: Sequence[HierarchyNode],
    prototypes: Mapping[str, SlotStructuralPrototype],
    *,
    geometry_tolerance: float,
) -> dict[str, str | None]:
    """Match non-root ``HierarchyNode``s one-to-one to ``SlotStructuralPrototype``s."""
    assignments: dict[str, str | None] = {n.node_id: None for n in nodes}
    used_slots: set[str] = set()

    # Pass 1: explicit slot_id matches
    for node in nodes:
        if (
            node.slot_id is not None
            and node.slot_id in prototypes
            and node.slot_id not in used_slots
        ):
            assignments[node.node_id] = node.slot_id
            used_slots.add(node.slot_id)

    # Pass 2: geometric bipartite assignment per depth level
    unmatched_by_depth: dict[int, list[HierarchyNode]] = {}
    for node in nodes:
        if assignments[node.node_id] is None:
            unmatched_by_depth.setdefault(node.depth, []).append(node)

    slots_by_depth: dict[int, list[SlotStructuralPrototype]] = {}
    for sid, proto in prototypes.items():
        if sid not in used_slots and proto.depth > 0:
            slots_by_depth.setdefault(proto.depth, []).append(proto)

    for depth, depth_nodes in unmatched_by_depth.items():
        depth_slots = slots_by_depth.get(depth, [])
        if not depth_slots:
            continue
        n_rows = len(depth_nodes)
        n_cols = len(depth_slots)
        cost_matrix = np.full((n_rows, n_cols), fill_value=1e9, dtype=np.float64)
        for r, node in enumerate(depth_nodes):
            for c, proto in enumerate(depth_slots):
                dist = math.hypot(
                    node.relative_geometry.offset.x - proto.mean_offset.x,
                    node.relative_geometry.offset.y - proto.mean_offset.y,
                )
                label_pen = 0.0 if node.class_label == proto.class_label else 0.15
                cost_matrix[r, c] = dist + label_pen

        if n_rows <= 8 and n_cols <= 8:
            matched = _solve_exact_assignment(cost_matrix, geometry_tolerance)
            for r, c in matched.items():
                sid = depth_slots[c].slot_id
                assignments[depth_nodes[r].node_id] = sid
                used_slots.add(sid)
        else:
            candidates = sorted(
                (float(cost_matrix[r, c]), r, c)
                for r in range(n_rows)
                for c in range(n_cols)
                if float(cost_matrix[r, c]) <= geometry_tolerance
            )
            taken_r: set[int] = set()
            taken_c: set[int] = set()
            for _, r, c in candidates:
                if r in taken_r or c in taken_c:
                    continue
                taken_r.add(r)
                taken_c.add(c)
                sid = depth_slots[c].slot_id
                assignments[depth_nodes[r].node_id] = sid
                used_slots.add(sid)

    return assignments


def _reconstruct_expected_image_bbox(
    proto: SlotStructuralPrototype,
    *,
    parent_node: HierarchyNode,
    image_width: int,
    image_height: int,
) -> BoundingBox:
    """Invert ``compute_relative_geometry`` to localize an expected missing slot in image space."""
    contour_arr = np.array([[p.x, p.y] for p in parent_node.contour_points], np.float32)
    parent_area = max(
        float(cv2.contourArea(contour_arr)),
        parent_node.pose.width * parent_node.pose.height * 0.5,
        1.0,
    )
    parent_scale = math.sqrt(parent_area)
    dx_local = proto.mean_offset.x * parent_scale
    dy_local = proto.mean_offset.y * parent_scale
    dx_img, dy_img = _rotate_delta(dx_local, dy_local, parent_node.pose.angle_deg)
    cx = parent_node.pose.center.x + dx_img
    cy = parent_node.pose.center.y + dy_img

    expected_area = max(proto.mean_area_ratio * parent_area, 4.0)
    aspect = max(proto.mean_aspect_ratio, 1.0)
    box_h = max(math.sqrt(expected_area / aspect), 4.0)
    box_w = max(box_h * aspect, 4.0)

    x_min = float(np.clip(cx - box_w / 2.0, 0.0, max(float(image_width) - 2.0, 0.0)))
    y_min = float(np.clip(cy - box_h / 2.0, 0.0, max(float(image_height) - 2.0, 0.0)))
    x_max = float(np.clip(cx + box_w / 2.0, x_min + 2.0, float(image_width)))
    y_max = float(np.clip(cy + box_h / 2.0, y_min + 2.0, float(image_height)))
    return BoundingBox(
        x=x_min,
        y=y_min,
        width=max(x_max - x_min, 2.0),
        height=max(y_max - y_min, 2.0),
    )


def _severity_from_score(score: float) -> AnomalySeverity:
    if score < 1.35:
        return AnomalySeverity.SUBTLE
    if score < 2.20:
        return AnomalySeverity.MODERATE
    return AnomalySeverity.SEVERE


class NominalStructuralModel:
    """Per-archetype structural geometry and contour radial-profile model ($S_{\\text{struct}}$)."""

    def __init__(
        self,
        *,
        config: StructuralConfig | None = None,
        archetypes: Mapping[str, ArchetypeStructuralModel] | None = None,
    ) -> None:
        self.config = config if config is not None else StructuralConfig()
        self._archetypes: dict[str, ArchetypeStructuralModel] = (
            dict(archetypes) if archetypes is not None else {}
        )

    @property
    def object_classes(self) -> tuple[str, ...]:
        """Sorted tuple of fitted object archetype names."""
        return tuple(sorted(self._archetypes.keys()))

    @classmethod
    def fit(
        cls,
        graphs: Sequence[HierarchyGraph],
        *,
        canonical_crops: Sequence[CanonicalParentCrop] | None = None,
        config: StructuralConfig | None = None,
    ) -> NominalStructuralModel:
        """Fit per-archetype nominal slot prototypes from anomaly-free ``HierarchyGraph``s."""
        if not graphs:
            msg = "Cannot fit NominalStructuralModel on an empty graph sequence."
            raise ValueError(msg)
        if canonical_crops is not None and len(canonical_crops) != len(graphs):
            msg = "canonical_crops length must match graphs length when provided."
            raise ValueError(msg)

        cfg = config if config is not None else StructuralConfig()
        by_class: dict[str, list[tuple[HierarchyGraph, CanonicalParentCrop | None]]] = {}
        for idx, graph in enumerate(graphs):
            crop = canonical_crops[idx] if canonical_crops is not None else None
            by_class.setdefault(graph.object_class, []).append((graph, crop))

        archetypes: dict[str, ArchetypeStructuralModel] = {}
        for obj_cls, items in sorted(by_class.items()):
            archetypes[obj_cls] = cls._fit_archetype(obj_cls, items, config=cfg)
        return cls(config=cfg, archetypes=archetypes)

    @classmethod
    def _fit_archetype(
        cls,
        object_class: str,
        items: Sequence[tuple[HierarchyGraph, CanonicalParentCrop | None]],
        *,
        config: StructuralConfig,
    ) -> ArchetypeStructuralModel:
        sample_count = len(items)
        max_depth = max(g.max_depth for g, _ in items)

        has_explicit = any(
            n.slot_id is not None for g, _ in items for n in g.nodes if n.parent_id is not None
        )

        # Build initial slot records: (graph, node, desc, parent_slot_id)
        records_by_slot: dict[
            str, list[tuple[HierarchyGraph, HierarchyNode, _ShapeDescriptor, str | None]]
        ] = {}

        if has_explicit:
            for graph, crop in items:
                node_map = {n.node_id: n for n in graph.nodes}
                parent_pose = graph.canonical_frame or graph.get_node(graph.root_node_id).pose
                for node in graph.nodes:
                    if node.parent_id is None:
                        continue
                    sid = node.slot_id or f"depth_{node.depth}_{node.class_label}"
                    parent_node = node_map[node.parent_id]
                    parent_sid = None if parent_node.parent_id is None else parent_node.slot_id
                    cmask = (
                        crop.canonical_child_masks.get(node.node_id) if crop is not None else None
                    )
                    desc = _compute_contour_shape_descriptor(
                        node.contour_points,
                        parent_pose.angle_deg,
                        canonical_mask=cmask,
                        radial_bins=config.radial_bins,
                    )
                    records_by_slot.setdefault(sid, []).append((graph, node, desc, parent_sid))
        else:
            seed_graph, _ = max(items, key=lambda pair: len(pair[0].nodes))
            seed_protos: dict[str, SlotStructuralPrototype] = {}
            depth_counters: dict[int, int] = {}
            dummy_profile = tuple([1.0] * config.radial_bins)
            for node in sorted(seed_graph.nodes, key=lambda n: n.node_id):
                if node.parent_id is None:
                    continue
                idx = depth_counters.get(node.depth, 0)
                depth_counters[node.depth] = idx + 1
                sid = f"slot_d{node.depth}_{idx}"
                seed_protos[sid] = SlotStructuralPrototype(
                    slot_id=sid,
                    parent_slot_id=None,
                    depth=node.depth,
                    class_label=node.class_label,
                    presence_rate=1.0,
                    sample_count=1,
                    mean_offset=node.relative_geometry.offset,
                    std_offset=0.0,
                    mean_scale_ratio=node.relative_geometry.scale_ratio,
                    std_scale_ratio=0.0,
                    mean_area_ratio=node.relative_geometry.area_ratio,
                    std_area_ratio=0.0,
                    mean_aspect_ratio=1.0,
                    std_aspect_ratio=0.0,
                    mean_solidity=1.0,
                    std_solidity=0.0,
                    mean_circularity=1.0,
                    std_circularity=0.0,
                    mean_radial_profile=dummy_profile,
                    std_aligned_profile_l2=0.0,
                    std_rotation_deg=0.0,
                    is_rotationally_isotropic=False,
                )

            for graph, crop in items:
                child_nodes = [n for n in graph.nodes if n.parent_id is not None]
                assigned = _match_graph_nodes_to_slots(
                    child_nodes,
                    seed_protos,
                    geometry_tolerance=config.geometry_tolerance,
                )
                parent_pose = graph.canonical_frame or graph.get_node(graph.root_node_id).pose
                for node in child_nodes:
                    assigned_sid = assigned.get(node.node_id)
                    if assigned_sid is None:
                        continue
                    parent_sid = assigned.get(node.parent_id) if node.parent_id else None
                    cmask = (
                        crop.canonical_child_masks.get(node.node_id) if crop is not None else None
                    )
                    desc = _compute_contour_shape_descriptor(
                        node.contour_points,
                        parent_pose.angle_deg,
                        canonical_mask=cmask,
                        radial_bins=config.radial_bins,
                    )
                    records_by_slot.setdefault(assigned_sid, []).append(
                        (graph, node, desc, parent_sid)
                    )

        slots: dict[str, SlotStructuralPrototype] = {}
        for sid, entries in sorted(records_by_slot.items()):
            rep_node = entries[0][1]
            parent_sids = [e[3] for e in entries if e[3] is not None]
            rep_parent_sid = parent_sids[0] if parent_sids else None

            offsets_x = np.array(
                [e[1].relative_geometry.offset.x for e in entries], dtype=np.float64
            )
            offsets_y = np.array(
                [e[1].relative_geometry.offset.y for e in entries], dtype=np.float64
            )
            mean_ox = float(np.mean(offsets_x))
            mean_oy = float(np.mean(offsets_y))
            offset_dists = np.hypot(offsets_x - mean_ox, offsets_y - mean_oy)

            scales = np.array(
                [e[1].relative_geometry.scale_ratio for e in entries], dtype=np.float64
            )
            areas = np.array([e[1].relative_geometry.area_ratio for e in entries], dtype=np.float64)
            aspects = np.array([e[2].aspect_ratio for e in entries], dtype=np.float64)
            solidities = np.array([e[2].solidity for e in entries], dtype=np.float64)
            circularities = np.array([e[2].circularity for e in entries], dtype=np.float64)

            profiles = np.stack([e[2].radial_profile for e in entries], axis=0)
            anchor_profile = profiles[0]
            aligned_profiles: list[NDArray[np.float32]] = []
            n_bins = int(anchor_profile.shape[0])
            for prof in profiles:
                r_deg, _ = _compare_radial_profiles(prof, anchor_profile)
                shift_bins = round(r_deg / (360.0 / float(n_bins)))
                aligned_profiles.append(np.roll(prof, -shift_bins))

            mean_profile = np.mean(np.stack(aligned_profiles, axis=0), axis=0).astype(np.float32)
            # Re-align each nominal profile to the mean to measure residual noise & rotation spread
            aligned_l2s: list[float] = []
            rot_deltas: list[float] = []
            for prof in profiles:
                r_deg, l2_val = _compare_radial_profiles(prof, mean_profile)
                rot_deltas.append(abs(r_deg))
                aligned_l2s.append(l2_val)

            mean_contrast = float(np.std(mean_profile))
            is_isotropic = mean_contrast < config.isotropic_contrast_threshold

            slots[sid] = SlotStructuralPrototype(
                slot_id=sid,
                parent_slot_id=rep_parent_sid,
                depth=rep_node.depth,
                class_label=rep_node.class_label,
                presence_rate=min(1.0, float(len(entries)) / float(sample_count)),
                sample_count=len(entries),
                mean_offset=Point2D(x=mean_ox, y=mean_oy),
                std_offset=float(np.std(offset_dists)),
                mean_scale_ratio=float(np.mean(scales)),
                std_scale_ratio=float(np.std(scales)),
                mean_area_ratio=float(np.mean(areas)),
                std_area_ratio=float(np.std(areas)),
                mean_aspect_ratio=float(np.mean(aspects)),
                std_aspect_ratio=float(np.std(aspects)),
                mean_solidity=float(np.mean(solidities)),
                std_solidity=float(np.std(solidities)),
                mean_circularity=float(np.mean(circularities)),
                std_circularity=float(np.std(circularities)),
                mean_radial_profile=tuple(float(v) for v in mean_profile.tolist()),
                mean_aligned_profile_l2=float(np.mean(aligned_l2s)),
                std_aligned_profile_l2=float(np.std(aligned_l2s)),
                std_rotation_deg=float(np.std(rot_deltas)),
                is_rotationally_isotropic=is_isotropic,
            )

        return ArchetypeStructuralModel(
            object_class=object_class,
            sample_count=sample_count,
            max_depth=max_depth,
            slots=slots,
        )

    def score_graph(
        self,
        graph: HierarchyGraph,
        *,
        canonical_crop: CanonicalParentCrop | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> ObjectStructuralScoreResult:
        """Score hierarchy topology, relative pose, and contour shape on ``graph``."""
        arch = self._archetypes.get(graph.object_class)
        if arch is None:
            msg = (
                f"Object class {graph.object_class!r} not present in structural model "
                f"(available: {self.object_classes})."
            )
            raise KeyError(msg)

        cfg = self.config
        node_map = {n.node_id: n for n in graph.nodes}
        root_node = node_map[graph.root_node_id]
        parent_pose = graph.canonical_frame or root_node.pose
        child_nodes = [n for n in graph.nodes if n.parent_id is not None]

        assignments = _match_graph_nodes_to_slots(
            child_nodes,
            arch.slots,
            geometry_tolerance=cfg.geometry_tolerance,
        )

        node_scores: dict[str, NodeStructuralScore] = {
            root_node.node_id: NodeStructuralScore(
                node_id=root_node.node_id,
                matched_slot_id=root_node.slot_id,
                drift_score=0.0,
                scale_score=0.0,
                rotation_score=0.0,
                shape_score=0.0,
                structural_delta_score=0.0,
            )
        }
        matched_slot_to_node: dict[str, HierarchyNode] = {}

        for node in child_nodes:
            matched_sid = assignments.get(node.node_id)
            if matched_sid is None:
                flag = AnomalyFlag(
                    anomaly_type=AnomalyType.EXTRA_CHILD,
                    severity=_severity_from_score(cfg.extra_child_score),
                    reason=(
                        f"Unexpected extra child '{node.node_id}' ({node.class_label}) "
                        f"at depth {node.depth}."
                    ),
                    target_slot_id=node.slot_id,
                    expected_value=0.0,
                    observed_value=1.0,
                    delta=1.0,
                )
                node_scores[node.node_id] = NodeStructuralScore(
                    node_id=node.node_id,
                    matched_slot_id=None,
                    drift_score=0.0,
                    scale_score=0.0,
                    rotation_score=0.0,
                    shape_score=0.0,
                    structural_delta_score=cfg.extra_child_score,
                    is_extra=True,
                    is_anomalous=True,
                    flags=(flag,),
                )
                continue

            matched_slot_to_node[matched_sid] = node
            proto = arch.slots[matched_sid]
            flags: list[AnomalyFlag] = []

            abnormal_depth = node.depth != proto.depth or node.depth > arch.max_depth
            depth_score = cfg.abnormal_depth_score if abnormal_depth else 0.0
            if abnormal_depth:
                flags.append(
                    AnomalyFlag(
                        anomaly_type=AnomalyType.ABNORMAL_DEPTH,
                        severity=_severity_from_score(depth_score),
                        reason=(
                            f"Node '{node.node_id}' matched slot '{matched_sid}' at depth "
                            f"{node.depth}, expected depth {proto.depth}."
                        ),
                        target_slot_id=matched_sid,
                        expected_value=float(proto.depth),
                        observed_value=float(node.depth),
                        delta=float(node.depth - proto.depth),
                    )
                )

            # 1. Spatial drift in parent-normalized coordinates
            drift_dist = math.hypot(
                node.relative_geometry.offset.x - proto.mean_offset.x,
                node.relative_geometry.offset.y - proto.mean_offset.y,
            )
            drift_tol = max(cfg.offset_std_mult * proto.std_offset, cfg.min_offset_tol)
            drift_score = drift_dist / drift_tol
            if drift_score >= 1.0:
                flags.append(
                    AnomalyFlag(
                        anomaly_type=AnomalyType.SPATIAL_DRIFT,
                        severity=_severity_from_score(drift_score),
                        reason=(
                            f"Slot '{matched_sid}' drifted by {drift_dist:.3f} canonical units "
                            f"(tol={drift_tol:.3f})."
                        ),
                        target_slot_id=matched_sid,
                        expected_value=0.0,
                        observed_value=drift_dist,
                        delta=drift_dist,
                    )
                )

            # 2. Scale shift
            rel_scale_diff = abs(node.relative_geometry.scale_ratio - proto.mean_scale_ratio) / max(
                proto.mean_scale_ratio, 1e-6
            )
            scale_tol = max(
                cfg.scale_std_mult * proto.std_scale_ratio / max(proto.mean_scale_ratio, 1e-6),
                cfg.min_scale_tol,
            )
            scale_score = rel_scale_diff / scale_tol
            if scale_score >= 1.0:
                flags.append(
                    AnomalyFlag(
                        anomaly_type=AnomalyType.SCALE_SHIFT,
                        severity=_severity_from_score(scale_score),
                        reason=(
                            f"Slot '{matched_sid}' scale_ratio="
                            f"{node.relative_geometry.scale_ratio:.3f} "
                            f"deviates from nominal {proto.mean_scale_ratio:.3f}."
                        ),
                        target_slot_id=matched_sid,
                        expected_value=proto.mean_scale_ratio,
                        observed_value=node.relative_geometry.scale_ratio,
                        delta=node.relative_geometry.scale_ratio - proto.mean_scale_ratio,
                    )
                )

            # 3. Symmetry-aware contour radial-profile alignment (Rotation vs. Shape)
            cmask = (
                canonical_crop.canonical_child_masks.get(node.node_id)
                if canonical_crop is not None
                else None
            )
            desc = _compute_contour_shape_descriptor(
                node.contour_points,
                parent_pose.angle_deg,
                canonical_mask=cmask,
                radial_bins=cfg.radial_bins,
            )
            ref_profile = np.asarray(proto.mean_radial_profile, dtype=np.float32)
            rot_deg, aligned_l2 = _compare_radial_profiles(desc.radial_profile, ref_profile)

            if proto.is_rotationally_isotropic:
                rotation_score = 0.0
                rot_deg = 0.0
            else:
                rot_tol = max(
                    cfg.rotation_std_mult * proto.std_rotation_deg,
                    cfg.min_rotation_tol_deg,
                )
                rotation_score = abs(rot_deg) / rot_tol

            if rotation_score >= 1.0:
                flags.append(
                    AnomalyFlag(
                        anomaly_type=AnomalyType.ROTATION_SHIFT,
                        severity=_severity_from_score(rotation_score),
                        reason=(
                            f"Slot '{matched_sid}' rotated by {rot_deg:+.1f} deg from nominal "
                            "canonical orientation."
                        ),
                        target_slot_id=matched_sid,
                        expected_value=0.0,
                        observed_value=rot_deg,
                        delta=rot_deg,
                    )
                )

            profile_tol = max(
                proto.mean_aligned_profile_l2 + cfg.shape_std_mult * proto.std_aligned_profile_l2,
                cfg.min_shape_tol,
            )
            profile_score = aligned_l2 / profile_tol
            aspect_score = abs(desc.aspect_ratio - proto.mean_aspect_ratio) / max(
                cfg.aspect_tol, cfg.shape_std_mult * proto.std_aspect_ratio
            )
            solidity_score = abs(desc.solidity - proto.mean_solidity) / max(
                cfg.solidity_tol, cfg.shape_std_mult * proto.std_solidity
            )
            shape_score = max(profile_score, aspect_score, solidity_score)
            if shape_score >= 1.0:
                flags.append(
                    AnomalyFlag(
                        anomaly_type=AnomalyType.SHAPE_DEFECT,
                        severity=_severity_from_score(shape_score),
                        reason=(
                            f"Slot '{matched_sid}' contour shape deviates from nominal "
                            f"(aligned_l2={aligned_l2:.3f}, aspect={desc.aspect_ratio:.2f}, "
                            f"solidity={desc.solidity:.2f})."
                        ),
                        target_slot_id=matched_sid,
                        expected_value=0.0,
                        observed_value=aligned_l2,
                        delta=aligned_l2,
                    )
                )

            struct_total = max(depth_score, drift_score, scale_score, rotation_score, shape_score)
            flags.sort(
                key=lambda fl: {
                    AnomalyType.ABNORMAL_DEPTH: depth_score,
                    AnomalyType.SPATIAL_DRIFT: drift_score,
                    AnomalyType.SCALE_SHIFT: scale_score,
                    AnomalyType.ROTATION_SHIFT: rotation_score,
                    AnomalyType.SHAPE_DEFECT: shape_score,
                }.get(fl.anomaly_type, 0.0),
                reverse=True,
            )
            node_scores[node.node_id] = NodeStructuralScore(
                node_id=node.node_id,
                matched_slot_id=matched_sid,
                drift_score=drift_score,
                scale_score=scale_score,
                rotation_score=rotation_score,
                shape_score=shape_score,
                structural_delta_score=struct_total,
                observed_rotation_deg=rot_deg,
                abnormal_depth=abnormal_depth,
                is_anomalous=struct_total >= 1.0,
                flags=tuple(flags),
            )

        # 4. Missing expected child slots
        missing_slots: list[MissingSlotDetection] = []
        for sid, proto in sorted(arch.slots.items()):
            if proto.depth == 0 or proto.presence_rate < cfg.presence_threshold:
                continue
            if sid in matched_slot_to_node:
                continue
            parent_node = (
                matched_slot_to_node.get(proto.parent_slot_id, root_node)
                if proto.parent_slot_id is not None
                else root_node
            )
            expected_bbox = _reconstruct_expected_image_bbox(
                proto,
                parent_node=parent_node,
                image_width=graph.image_width,
                image_height=graph.image_height,
            )
            miss_flag = AnomalyFlag(
                anomaly_type=AnomalyType.MISSING_CHILD,
                severity=_severity_from_score(cfg.missing_child_score),
                reason=(
                    f"Expected child slot '{sid}' ({proto.class_label}) is missing from "
                    f"parent '{parent_node.node_id}'."
                ),
                target_slot_id=sid,
                expected_value=1.0,
                observed_value=0.0,
                delta=-1.0,
            )
            missing_slots.append(
                MissingSlotDetection(
                    slot_id=sid,
                    parent_node_id=parent_node.node_id,
                    expected_offset=proto.mean_offset,
                    expected_image_bbox=expected_bbox,
                    structural_delta_score=cfg.missing_child_score,
                    flag=miss_flag,
                )
            )

        node_max = max((s.structural_delta_score for s in node_scores.values()), default=0.0)
        miss_max = max((m.structural_delta_score for m in missing_slots), default=0.0)
        max_struct = max(node_max, miss_max)
        is_anomalous = any(s.is_anomalous for s in node_scores.values()) or bool(missing_slots)

        canonical_map: NDArray[np.float32] | None = None
        image_map: NDArray[np.float32] | None = None
        if canonical_crop is not None:
            c_size = canonical_crop.transform.canvas_size
            parent_mask = canonical_crop.canonical_parent_mask > 0
            canonical_map = np.zeros((c_size, c_size), dtype=np.float32)
            for node in sorted(child_nodes, key=lambda n: n.depth):
                cmask = canonical_crop.canonical_child_masks.get(node.node_id)
                if cmask is None:
                    continue
                val = float(node_scores[node.node_id].structural_delta_score)
                fg = cmask > 0
                canonical_map[fg] = np.maximum(canonical_map[fg], val)
            for miss in missing_slots:
                c_box = canonical_crop.transform.to_canonical_bbox(miss.expected_image_bbox)
                x0 = max(0, round(c_box.x_min))
                y0 = max(0, round(c_box.y_min))
                x1 = min(c_size, round(c_box.x_max))
                y1 = min(c_size, round(c_box.y_max))
                if x1 > x0 and y1 > y0:
                    canonical_map[y0:y1, x0:x1] = np.maximum(
                        canonical_map[y0:y1, x0:x1],
                        float(miss.structural_delta_score),
                    )
            canonical_map[~parent_mask] = 0.0
            if image_size is not None:
                image_map = project_canonical_heatmap_to_image(
                    canonical_map,
                    canonical_crop.transform,
                    image_width=image_size[0],
                    image_height=image_size[1],
                )

        return ObjectStructuralScoreResult(
            graph_id=graph.graph_id,
            source_image_id=graph.source_image_id,
            object_class=graph.object_class,
            node_scores=node_scores,
            missing_slots=tuple(missing_slots),
            max_structural_score=max_struct,
            is_anomalous=is_anomalous,
            canonical_struct_map=canonical_map,
            image_struct_map=image_map,
        )

    def save(self, path: Path) -> Path:
        """Persist ``NominalStructuralModel`` as UTF-8 JSON (read-only load compatible)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest = StructuralModelManifest(
            schema_version=SCHEMA_VERSION,
            config=self.config,
            archetypes=self._archetypes,
        )
        path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> NominalStructuralModel:
        """Load a persisted ``NominalStructuralModel`` from JSON."""
        if not path.is_file():
            msg = f"Structural model file not found: {path}"
            raise FileNotFoundError(msg)
        manifest = StructuralModelManifest.model_validate_json(path.read_text(encoding="utf-8"))
        return cls(config=manifest.config, archetypes=manifest.archetypes)
