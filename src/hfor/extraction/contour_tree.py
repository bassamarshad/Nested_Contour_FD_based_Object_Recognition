"""OpenCV RETR_TREE contour hierarchy extraction and concentric border filtering."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.descriptors.contour_utils import as_contour_xy, ensure_ccw
from hfor.schema.graph import BoundingBox


class ContourTreeConfig(BaseModel):
    """Configuration for RETR_TREE speck pruning and concentric duplicate border filtering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_contour_area: float = Field(default=25.0, ge=0.0, allow_inf_nan=False)
    min_perimeter: float = Field(default=12.0, ge=0.0, allow_inf_nan=False)
    max_depth: int | None = Field(default=None, ge=0)
    concentric_filter_enabled: bool = True
    concentric_min_area_ratio: float = Field(default=0.85, gt=0.0, le=1.0, allow_inf_nan=False)
    concentric_min_bbox_iou: float = Field(default=0.80, gt=0.0, le=1.0, allow_inf_nan=False)
    concentric_max_centroid_dist_ratio: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )


@dataclass(frozen=True)
class ContourNode:
    """Intermediate extracted contour node before descriptor and pose enrichment."""

    raw_index: int
    parent_index: int | None
    child_indices: tuple[int, ...]
    depth: int
    points: NDArray[np.float64]
    area: float
    perimeter: float
    centroid: tuple[float, float]
    bbox: BoundingBox


@dataclass(frozen=True)
class ContourTree:
    """Validated contour tree rooted at a top-level outer contour."""

    root_index: int
    nodes: tuple[ContourNode, ...]
    raw_contour_count: int
    pruned_speck_count: int
    collapsed_concentric_count: int

    def get_node(self, raw_index: int) -> ContourNode:
        """Return the ``ContourNode`` matching ``raw_index`` or raise KeyError."""
        for node in self.nodes:
            if node.raw_index == raw_index:
                return node
        msg = f"Node raw_index={raw_index} not found in ContourTree."
        raise KeyError(msg)


@dataclass
class _MutableContour:
    """Internal mutable contour node used during pruning and concentric collapsing."""

    raw_index: int
    parent_index: int | None
    child_indices: list[int]
    points: NDArray[np.float64]
    area: float
    perimeter: float
    centroid: tuple[float, float]
    bbox: BoundingBox
    alive: bool = True


def _bbox_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two axis-aligned bounding boxes."""
    inter_x1 = max(box_a.x_min, box_b.x_min)
    inter_y1 = max(box_a.y_min, box_b.y_min)
    inter_x2 = min(box_a.x_max, box_b.x_max)
    inter_y2 = min(box_a.y_max, box_b.y_max)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    union_area = box_a.area + box_b.area - inter_area
    if union_area <= 1e-12:
        return 0.0
    return inter_area / union_area


def _is_concentric_duplicate(
    child: _MutableContour,
    parent: _MutableContour,
    cfg: ContourTreeConfig,
) -> bool:
    """Determine whether ``child`` is a duplicate inner border stroke of ``parent``."""
    if parent.area <= 1e-12:
        return False
    area_ratio = child.area / parent.area
    if area_ratio < cfg.concentric_min_area_ratio:
        return False

    iou = _bbox_iou(child.bbox, parent.bbox)
    if iou < cfg.concentric_min_bbox_iou:
        return False

    parent_equiv_radius = max(math.sqrt(parent.area / math.pi), 1e-6)
    centroid_dist = math.hypot(
        child.centroid[0] - parent.centroid[0],
        child.centroid[1] - parent.centroid[1],
    )
    return (centroid_dist / parent_equiv_radius) <= cfg.concentric_max_centroid_dist_ratio


def _mark_subtree_dead(nodes: dict[int, _MutableContour], node_idx: int) -> int:
    """Mark ``node_idx`` and all descendants dead, returning the count removed."""
    removed = 0
    queue: deque[int] = deque([node_idx])
    while queue:
        idx = queue.popleft()
        node = nodes[idx]
        if not node.alive:
            continue
        node.alive = False
        removed += 1
        queue.extend(node.child_indices)
    return removed


def extract_contour_trees(
    binary: NDArray[np.uint8],
    config: ContourTreeConfig | None = None,
) -> list[ContourTree]:
    """Extract, prune, and filter ``RETR_TREE`` contour trees sorted by root area descending."""
    cfg = config if config is not None else ContourTreeConfig()
    mask = np.asarray(binary, dtype=np.uint8)
    if mask.ndim != 2:
        msg = f"Expected 2D binary image, got shape {mask.shape}."
        raise ValueError(msg)

    raw_contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    raw_count = len(raw_contours)
    if raw_count == 0 or hierarchy is None:
        return []

    tree_arr = np.asarray(hierarchy, dtype=np.int32)
    nodes: dict[int, _MutableContour] = {}
    children_map: dict[int, list[int]] = {idx: [] for idx in range(raw_count)}

    for idx, raw_cnt in enumerate(raw_contours):
        raw_parent = int(tree_arr[0, idx, 3])
        parent_idx = raw_parent if raw_parent >= 0 else None
        if parent_idx is not None:
            children_map[parent_idx].append(idx)

        try:
            pts = ensure_ccw(as_contour_xy(np.asarray(raw_cnt, dtype=np.float64)))
        except ValueError:
            nodes[idx] = _MutableContour(
                raw_index=idx,
                parent_index=parent_idx,
                child_indices=[],
                points=np.empty((0, 2), dtype=np.float64),
                area=0.0,
                perimeter=0.0,
                centroid=(0.0, 0.0),
                bbox=BoundingBox(x=0.0, y=0.0, width=1e-3, height=1e-3),
                alive=False,
            )
            continue

        pts_f32 = pts.astype(np.float32).reshape(-1, 1, 2)
        area = max(0.0, float(cv2.contourArea(pts_f32)))
        perimeter = max(0.0, float(cv2.arcLength(pts_f32, True)))
        moments = cv2.moments(pts_f32)
        m00 = float(moments["m00"])
        if m00 > 1e-9:
            cx = float(moments["m10"]) / m00
            cy = float(moments["m01"]) / m00
        else:
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))

        min_xy = np.min(pts, axis=0)
        max_xy = np.max(pts, axis=0)
        bbox = BoundingBox(
            x=float(min_xy[0]),
            y=float(min_xy[1]),
            width=max(float(max_xy[0] - min_xy[0]), 1e-3),
            height=max(float(max_xy[1] - min_xy[1]), 1e-3),
        )

        nodes[idx] = _MutableContour(
            raw_index=idx,
            parent_index=parent_idx,
            child_indices=[],
            points=pts,
            area=area,
            perimeter=perimeter,
            centroid=(cx, cy),
            bbox=bbox,
            alive=True,
        )

    for idx, node in nodes.items():
        node.child_indices = list(children_map[idx])

    # Pass 1: Prune specks and degenerate nodes (along with their subtrees).
    pruned_specks = 0
    for idx in range(raw_count):
        node = nodes[idx]
        if not node.alive:
            pruned_specks += 1
            continue
        if node.area < cfg.min_contour_area or node.perimeter < cfg.min_perimeter:
            pruned_specks += _mark_subtree_dead(nodes, idx)

    for node in nodes.values():
        if node.alive:
            node.child_indices = [cid for cid in node.child_indices if nodes[cid].alive]

    # Pass 2: Collapse concentric duplicate border strokes, re-parenting children upward.
    collapsed_concentric = 0
    if cfg.concentric_filter_enabled:
        root_candidates = [
            idx for idx, node in nodes.items() if node.alive and node.parent_index is None
        ]
        queue: deque[int] = deque(root_candidates)
        while queue:
            parent_idx = queue.popleft()
            parent = nodes[parent_idx]
            if not parent.alive:
                continue

            changed = True
            while changed:
                changed = False
                next_children: list[int] = []
                for child_idx in parent.child_indices:
                    child = nodes[child_idx]
                    if not child.alive:
                        continue
                    if _is_concentric_duplicate(child, parent, cfg):
                        child.alive = False
                        collapsed_concentric += 1
                        for grand_idx in child.child_indices:
                            grand = nodes[grand_idx]
                            if grand.alive:
                                grand.parent_index = parent_idx
                                next_children.append(grand_idx)
                        changed = True
                    else:
                        next_children.append(child_idx)
                parent.child_indices = next_children

            for surviving_child_idx in parent.child_indices:
                queue.append(surviving_child_idx)

    # Pass 3: Build final immutable ContourTree objects with deterministic child ordering.
    surviving_roots = [
        idx for idx, node in nodes.items() if node.alive and node.parent_index is None
    ]

    trees: list[ContourTree] = []
    for root_idx in surviving_roots:
        bfs: deque[tuple[int, int]] = deque([(root_idx, 0)])
        depths: dict[int, int] = {}
        ordered_indices: list[int] = []

        while bfs:
            cur_idx, depth = bfs.popleft()
            cur = nodes[cur_idx]
            if not cur.alive:
                continue
            if cfg.max_depth is not None and depth > cfg.max_depth:
                _mark_subtree_dead(nodes, cur_idx)
                continue

            depths[cur_idx] = depth
            ordered_indices.append(cur_idx)
            sorted_children = sorted(
                (cid for cid in cur.child_indices if nodes[cid].alive),
                key=lambda cid: (
                    -nodes[cid].area,
                    round(nodes[cid].centroid[0], 2),
                    round(nodes[cid].centroid[1], 2),
                ),
            )
            cur.child_indices = sorted_children
            for cid in sorted_children:
                if cfg.max_depth is None or depth + 1 <= cfg.max_depth:
                    bfs.append((cid, depth + 1))
                else:
                    _mark_subtree_dead(nodes, cid)
            if cfg.max_depth is not None and depth == cfg.max_depth:
                cur.child_indices = []

        immutable_nodes = tuple(
            ContourNode(
                raw_index=idx,
                parent_index=nodes[idx].parent_index,
                child_indices=tuple(cid for cid in nodes[idx].child_indices if cid in depths),
                depth=depths[idx],
                points=nodes[idx].points,
                area=nodes[idx].area,
                perimeter=nodes[idx].perimeter,
                centroid=nodes[idx].centroid,
                bbox=nodes[idx].bbox,
            )
            for idx in ordered_indices
        )

        trees.append(
            ContourTree(
                root_index=root_idx,
                nodes=immutable_nodes,
                raw_contour_count=raw_count,
                pruned_speck_count=pruned_specks,
                collapsed_concentric_count=collapsed_concentric,
            )
        )

    trees.sort(key=lambda t: (-t.get_node(t.root_index).area, t.root_index))
    return trees
