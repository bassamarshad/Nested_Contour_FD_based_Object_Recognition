"""Mask-to-contour extraction, containment tree assembly, and HierarchyGraph builder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.localization.types import DetectedRegion, LocalizationBackend
from hfor.schema.graph import (
    SCHEMA_VERSION,
    BoundingBox,
    HierarchyGraph,
    HierarchyNode,
    MetadataScalar,
    OrientedPose,
    Point2D,
    RelativeGeometry,
)


@dataclass(frozen=True)
class ResolvedTreeNode:
    """Single node inside an intermediate resolved parent-child hierarchy tree."""

    region: DetectedRegion
    area: float
    parent_index: int | None
    depth: int


@dataclass(frozen=True)
class ResolvedTree:
    """Intermediate tree of detected regions rooted at a single parent assembly."""

    nodes: tuple[ResolvedTreeNode, ...]


def normalize_angle_deg(angle_deg: float) -> float:
    """Normalize an angle in degrees into ``[-180.0, 180.0)``."""
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def normalize_axis_angle_deg(angle_deg: float) -> float:
    """Normalize a line/major-axis angle in degrees into ``[-90.0, 90.0)``."""
    return ((float(angle_deg) + 90.0) % 180.0) - 90.0


def _rotate_delta(dx: float, dy: float, angle_deg: float) -> tuple[float, float]:
    """Rotate a 2D vector around the origin by ``angle_deg`` (matching generator.py)."""
    if abs(angle_deg) < 1e-12:
        return (dx, dy)
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    return (dx * cos_t - dy * sin_t, dx * sin_t + dy * cos_t)


def normalize_oriented_pose(
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    angle_deg: float,
) -> OrientedPose:
    """Normalize ``minAreaRect`` dimensions and angle so ``width >= height``."""
    w = max(float(width), 1.0)
    h = max(float(height), 1.0)
    ang = float(angle_deg)
    if w < h:
        w, h = h, w
        ang += 90.0
    ang = normalize_axis_angle_deg(ang)
    return OrientedPose(
        center=Point2D(x=float(center_x), y=float(center_y)),
        width=w,
        height=h,
        angle_deg=ang,
    )


def _downsample_contour(
    contour_xy: NDArray[np.float64],
    max_contour_points: int,
) -> NDArray[np.float64]:
    """Simplify or evenly subsample a closed contour while keeping at least 3 vertices."""
    if len(contour_xy) <= max_contour_points:
        return contour_xy
    perimeter = float(cv2.arcLength(contour_xy.reshape(-1, 1, 2).astype(np.float32), closed=True))
    approx = cv2.approxPolyDP(
        contour_xy.reshape(-1, 1, 2).astype(np.float32),
        epsilon=max(0.5, 0.005 * perimeter),
        closed=True,
    ).reshape(-1, 2)
    if 3 <= len(approx) <= max_contour_points:
        return np.asarray(approx, dtype=np.float64)
    indices = np.linspace(0, len(contour_xy) - 1, num=max(3, max_contour_points), dtype=np.int64)
    return np.asarray(contour_xy[indices], dtype=np.float64)


def mask_to_contour_and_pose(
    mask: NDArray[np.uint8],
    *,
    min_area: float = 16.0,
    max_contour_points: int = 128,
) -> tuple[tuple[Point2D, ...], BoundingBox, OrientedPose, float]:
    """Extract contour points, tight bbox, normalized pose, and pixel area from a binary mask."""
    if mask.ndim != 2:
        msg = f"Expected 2D binary mask, got shape {mask.shape}."
        raise ValueError(msg)
    binary = (mask > 0).astype(np.uint8) * 255
    mask_area = float(np.count_nonzero(binary))
    if mask_area < min_area:
        msg = f"Mask foreground area {mask_area:.1f} is below min_area={min_area:.1f}."
        raise ValueError(msg)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        msg = "No external contours found in binary mask."
        raise ValueError(msg)

    largest = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(largest))
    if contour_area < min_area and mask_area < min_area:
        msg = f"Largest contour area {contour_area:.1f} is below min_area={min_area:.1f}."
        raise ValueError(msg)

    pts = largest.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        x, y, w, h = cv2.boundingRect(largest)
        pts = np.array(
            [
                [float(x), float(y)],
                [float(x + max(w, 1)), float(y)],
                [float(x + max(w, 1)), float(y + max(h, 1))],
                [float(x), float(y + max(h, 1))],
            ],
            dtype=np.float64,
        )
    else:
        pts = _downsample_contour(pts, max_contour_points=max_contour_points)

    x_min = float(np.min(pts[:, 0]))
    y_min = float(np.min(pts[:, 1]))
    x_max = float(np.max(pts[:, 0]))
    y_max = float(np.max(pts[:, 1]))
    bbox = BoundingBox(
        x=x_min,
        y=y_min,
        width=max(x_max - x_min, 1.0),
        height=max(y_max - y_min, 1.0),
    )

    rect = cv2.minAreaRect(largest.astype(np.float32))
    (cx, cy), (rw, rh), angle_deg = rect
    pose = normalize_oriented_pose(cx, cy, rw, rh, angle_deg)
    contour_points = tuple(Point2D(x=float(pt[0]), y=float(pt[1])) for pt in pts)
    return (contour_points, bbox, pose, max(mask_area, contour_area))


def compute_mask_iou(mask_a: NDArray[np.uint8], mask_b: NDArray[np.uint8]) -> float:
    """Compute pixel Intersection-over-Union between two binary ``(H, W)`` masks."""
    a_bool = mask_a > 0
    b_bool = mask_b > 0
    union = int(np.count_nonzero(a_bool | b_bool))
    if union == 0:
        return 0.0
    intersection = int(np.count_nonzero(a_bool & b_bool))
    return float(intersection) / float(union)


def compute_mask_containment(
    child_mask: NDArray[np.uint8],
    parent_mask: NDArray[np.uint8],
) -> float:
    """Compute fraction of ``child_mask`` pixels lying inside ``parent_mask``."""
    child_bool = child_mask > 0
    child_area = int(np.count_nonzero(child_bool))
    if child_area == 0:
        return 0.0
    parent_bool = parent_mask > 0
    intersection = int(np.count_nonzero(child_bool & parent_bool))
    return float(intersection) / float(child_area)


def deduplicate_regions_nms(
    regions: Sequence[DetectedRegion],
    *,
    iou_threshold: float = 0.80,
) -> list[DetectedRegion]:
    """Suppress near-duplicate overlapping masks, preserving highest-confidence detections."""
    ordered = sorted(
        regions,
        key=lambda r: (-r.confidence, -int(np.count_nonzero(r.mask)), r.region_id),
    )
    kept: list[DetectedRegion] = []
    for candidate in ordered:
        duplicate = False
        for existing in kept:
            compatible_role = (
                candidate.role == existing.role
                or candidate.role == "unknown"
                or existing.role == "unknown"
            )
            if compatible_role and compute_mask_iou(candidate.mask, existing.mask) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def compute_relative_geometry(
    child_pose: OrientedPose,
    child_area: float,
    parent_pose: OrientedPose,
    parent_area: float,
) -> RelativeGeometry:
    """Compute child ``RelativeGeometry`` in ``parent_pose`` frame (matching generator.py)."""
    safe_parent_area = max(float(parent_area), 1e-6)
    safe_child_area = max(float(child_area), 1e-6)
    parent_scale = math.sqrt(safe_parent_area)
    dx = child_pose.center.x - parent_pose.center.x
    dy = child_pose.center.y - parent_pose.center.y
    aligned_x, aligned_y = _rotate_delta(dx, dy, -parent_pose.angle_deg)
    return RelativeGeometry(
        offset=Point2D(x=aligned_x / parent_scale, y=aligned_y / parent_scale),
        scale_ratio=math.sqrt(safe_child_area / safe_parent_area),
        orientation_delta_deg=normalize_angle_deg(child_pose.angle_deg - parent_pose.angle_deg),
        area_ratio=safe_child_area / safe_parent_area,
    )


def resolve_parent_child_trees(
    regions: Sequence[DetectedRegion],
    *,
    containment_threshold: float = 0.65,
    nms_iou_threshold: float = 0.80,
    max_depth: int = 3,
) -> list[ResolvedTree]:
    """Group deduplicated regions into rooted multi-level parent-child containment trees."""
    deduped = deduplicate_regions_nms(regions, iou_threshold=nms_iou_threshold)
    if not deduped:
        return []

    with_areas = [
        (region, float(np.count_nonzero(region.mask > 0)))
        for region in deduped
        if np.count_nonzero(region.mask > 0) > 0
    ]
    with_areas.sort(key=lambda item: (-item[1], -item[0].confidence, item[0].region_id))

    has_explicit_parents = any(region.role == "parent" for region, _ in with_areas)
    trees_nodes: list[list[ResolvedTreeNode]] = []
    # Map (tree_idx, local_idx) for every accepted node so children can attach to depth>=1 nodes
    accepted: list[tuple[int, int, DetectedRegion, float, int]] = []

    for region, area in with_areas:
        best_parent: tuple[int, int, float, int] | None = None
        for tree_idx, local_idx, cand_region, cand_area, cand_depth in accepted:
            if cand_area <= area * 1.02:
                continue
            if region.role == "parent" and cand_region.role != "parent":
                continue
            if cand_depth + 1 > max_depth:
                continue
            containment = compute_mask_containment(region.mask, cand_region.mask)
            if containment >= containment_threshold and (
                best_parent is None or cand_area < best_parent[2]
            ):
                best_parent = (tree_idx, local_idx, cand_area, cand_depth)

        if best_parent is None:
            is_root_candidate = region.role == "parent" or not has_explicit_parents
            if is_root_candidate:
                tree_idx = len(trees_nodes)
                root_node = ResolvedTreeNode(
                    region=region,
                    area=area,
                    parent_index=None,
                    depth=0,
                )
                trees_nodes.append([root_node])
                accepted.append((tree_idx, 0, region, area, 0))
            continue

        tree_idx, parent_local_idx, _, parent_depth = best_parent
        local_idx = len(trees_nodes[tree_idx])
        child_node = ResolvedTreeNode(
            region=region,
            area=area,
            parent_index=parent_local_idx,
            depth=parent_depth + 1,
        )
        trees_nodes[tree_idx].append(child_node)
        accepted.append((tree_idx, local_idx, region, area, parent_depth + 1))

    return [ResolvedTree(nodes=tuple(nodes)) for nodes in trees_nodes if nodes]


def _assign_unique_node_ids(tree: ResolvedTree) -> list[str]:
    """Assign deterministic, unique ``node_id`` strings to every node in ``tree``."""
    hint_counts: dict[str, int] = {}
    for item in tree.nodes:
        hint = item.region.slot_hint
        if hint:
            hint_counts[hint] = hint_counts.get(hint, 0) + 1

    used: set[str] = set()
    assigned: list[str] = []
    child_counter = 0
    for idx, item in enumerate(tree.nodes):
        hint = item.region.slot_hint
        if hint and hint_counts.get(hint, 0) == 1 and hint not in used:
            node_id = hint
        elif idx == 0 and item.parent_index is None:
            node_id = "parent_0"
        else:
            node_id = f"child_{child_counter}"
            child_counter += 1
        while node_id in used:
            node_id = f"node_{child_counter}"
            child_counter += 1
        used.add(node_id)
        assigned.append(node_id)
    return assigned


def build_hierarchy_graph(
    tree: ResolvedTree,
    *,
    graph_id: str,
    source_image_id: str,
    image_width: int,
    image_height: int,
    backend: LocalizationBackend,
    extra_metadata: dict[str, MetadataScalar] | None = None,
) -> tuple[HierarchyGraph, dict[str, NDArray[np.uint8]]]:
    """Convert a ``ResolvedTree`` into a validated ``HierarchyGraph`` v1.0.0 and mask map."""
    if not tree.nodes:
        msg = "Cannot build HierarchyGraph from an empty ResolvedTree."
        raise ValueError(msg)

    node_ids = _assign_unique_node_ids(tree)
    children_map: dict[int, list[str]] = {idx: [] for idx in range(len(tree.nodes))}
    for idx, item in enumerate(tree.nodes):
        if item.parent_index is not None:
            children_map[item.parent_index].append(node_ids[idx])

    hierarchy_nodes: list[HierarchyNode] = []
    node_masks: dict[str, NDArray[np.uint8]] = {}
    root_region = tree.nodes[0].region

    for idx, item in enumerate(tree.nodes):
        region = item.region
        node_id = node_ids[idx]
        if item.parent_index is None:
            parent_id: str | None = None
            rel_geom = RelativeGeometry(
                offset=Point2D(x=0.0, y=0.0),
                scale_ratio=1.0,
                orientation_delta_deg=0.0,
                area_ratio=1.0,
            )
        else:
            parent_item = tree.nodes[item.parent_index]
            parent_id = node_ids[item.parent_index]
            rel_geom = compute_relative_geometry(
                child_pose=region.pose,
                child_area=item.area,
                parent_pose=parent_item.region.pose,
                parent_area=parent_item.area,
            )

        hierarchy_nodes.append(
            HierarchyNode(
                node_id=node_id,
                slot_id=region.slot_hint,
                class_label=region.class_label,
                parent_id=parent_id,
                child_ids=tuple(children_map[idx]),
                depth=item.depth,
                bbox=region.bbox,
                pose=region.pose,
                relative_geometry=rel_geom,
                contour_points=region.contour_points,
            )
        )
        node_masks[node_id] = np.where(region.mask > 0, 255, 0).astype(np.uint8)

    metadata: dict[str, MetadataScalar] = {
        "localization_backend": backend.value,
        "parent_confidence": float(root_region.confidence),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    graph = HierarchyGraph(
        graph_id=graph_id,
        schema_version=SCHEMA_VERSION,
        source_image_id=source_image_id,
        image_width=image_width,
        image_height=image_height,
        object_class=root_region.class_label,
        root_node_id=node_ids[0],
        canonical_frame=root_region.pose,
        nodes=tuple(hierarchy_nodes),
        is_anomalous=False,
        anomaly_summary=(),
        metadata=metadata,
    )
    return (graph, node_masks)
