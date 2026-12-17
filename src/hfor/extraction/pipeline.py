"""End-to-end Pass 1 extraction pipeline producing HierarchyGraph instances."""

from __future__ import annotations

from collections import deque
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.descriptors.contour_utils import ContourLike
from hfor.descriptors.payload import DescriptorConfig, compute_descriptor_payload
from hfor.extraction.canonicalize import (
    CanonicalizationConfig,
    canonicalize_parent_pose,
    compute_oriented_pose,
    compute_relative_geometry,
)
from hfor.extraction.contour_tree import ContourTree, ContourTreeConfig, extract_contour_trees
from hfor.extraction.preprocess import PreprocessConfig, PreprocessResult, preprocess_image
from hfor.schema.graph import (
    SCHEMA_VERSION,
    HierarchyGraph,
    HierarchyNode,
    MetadataScalar,
    OrientedPose,
    Point2D,
    RelativeGeometry,
)

EXTRACTOR_VERSION: Final[str] = "1.0.0"


class ExtractionConfig(BaseModel):
    """Combined configuration for Pass 1 preprocessing, tree filtering, pose, and descriptors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    tree_filter: ContourTreeConfig = Field(default_factory=ContourTreeConfig)
    canonicalization: CanonicalizationConfig = Field(default_factory=CanonicalizationConfig)
    descriptors: DescriptorConfig = Field(default_factory=DescriptorConfig)


def _default_class_label(depth: int) -> str:
    """Assign a structural default class label from contour nesting depth."""
    if depth == 0:
        return "parent_contour"
    if depth % 2 == 1:
        return "child_cutout"
    return "child_island"


def _build_graph_from_tree(
    tree: ContourTree,
    *,
    prep: PreprocessResult,
    cfg: ExtractionConfig,
    graph_id: str,
    source_image_id: str,
    object_class: str,
    reference_root_contour: ContourLike | None,
) -> HierarchyGraph:
    """Convert an intermediate ``ContourTree`` into a populated ``HierarchyGraph``."""
    height, width = prep.grayscale.shape
    root_contour = tree.get_node(tree.root_index)
    root_pose, procrustes_disp = canonicalize_parent_pose(
        root_contour.points,
        config=cfg.canonicalization,
        reference_root_contour=reference_root_contour,
    )

    # Assign stable node IDs in BFS traversal order from the root.
    raw_to_node_id: dict[int, str] = {}
    bfs_order: list[int] = []
    queue: deque[int] = deque([tree.root_index])
    while queue:
        raw_idx = queue.popleft()
        if raw_idx in raw_to_node_id:
            continue
        raw_to_node_id[raw_idx] = f"node_{len(bfs_order)}"
        bfs_order.append(raw_idx)
        cnode = tree.get_node(raw_idx)
        for child_raw in cnode.child_indices:
            queue.append(child_raw)

    poses: dict[int, OrientedPose] = {tree.root_index: root_pose}
    for raw_idx in bfs_order:
        if raw_idx == tree.root_index:
            continue
        cnode = tree.get_node(raw_idx)
        poses[raw_idx] = compute_oriented_pose(cnode.points)

    hierarchy_nodes: list[HierarchyNode] = []
    for raw_idx in bfs_order:
        cnode = tree.get_node(raw_idx)
        node_id = raw_to_node_id[raw_idx]
        parent_id = raw_to_node_id[cnode.parent_index] if cnode.parent_index is not None else None
        child_ids = tuple(raw_to_node_id[cid] for cid in cnode.child_indices)
        pose = poses[raw_idx]

        if cnode.parent_index is None:
            rel_geom = RelativeGeometry(
                offset=Point2D(x=0.0, y=0.0),
                scale_ratio=1.0,
                orientation_delta_deg=0.0,
                area_ratio=1.0,
            )
        else:
            parent_cnode = tree.get_node(cnode.parent_index)
            parent_pose = poses[cnode.parent_index]
            rel_geom = compute_relative_geometry(
                child_pose=pose,
                child_area=cnode.area,
                parent_pose=parent_pose,
                parent_area=parent_cnode.area,
            )

        payload = compute_descriptor_payload(cnode.points, config=cfg.descriptors)
        contour_pts = tuple(Point2D(x=float(pt[0]), y=float(pt[1])) for pt in cnode.points)

        hierarchy_nodes.append(
            HierarchyNode(
                node_id=node_id,
                slot_id=None,
                class_label=_default_class_label(cnode.depth),
                parent_id=parent_id,
                child_ids=child_ids,
                depth=cnode.depth,
                bbox=cnode.bbox,
                pose=pose,
                relative_geometry=rel_geom,
                contour_points=contour_pts,
                descriptor_vector=payload,
            )
        )

    metadata: dict[str, MetadataScalar] = {
        "extractor_version": EXTRACTOR_VERSION,
        "preprocess_method": prep.method,
        "inverted": prep.inverted,
        "raw_contour_count": tree.raw_contour_count,
        "pruned_speck_count": tree.pruned_speck_count,
        "collapsed_concentric_count": tree.collapsed_concentric_count,
    }
    if prep.threshold_value is not None:
        metadata["threshold_value"] = prep.threshold_value
    if procrustes_disp is not None:
        metadata["procrustes_disparity"] = procrustes_disp

    return HierarchyGraph(
        graph_id=graph_id,
        schema_version=SCHEMA_VERSION,
        source_image_id=source_image_id,
        image_width=int(width),
        image_height=int(height),
        object_class=object_class,
        root_node_id=raw_to_node_id[tree.root_index],
        canonical_frame=root_pose,
        nodes=tuple(hierarchy_nodes),
        metadata=metadata,
    )


def extract_all_hierarchy_graphs(
    image: NDArray[np.uint8],
    *,
    source_image_id: str = "unknown",
    object_class: str = "unknown",
    graph_id_prefix: str | None = None,
    config: ExtractionConfig | None = None,
    reference_root_contour: ContourLike | None = None,
) -> list[HierarchyGraph]:
    """Extract all valid contour trees from ``image`` as populated ``HierarchyGraph`` instances."""
    cfg = config if config is not None else ExtractionConfig()
    prep = preprocess_image(image, config=cfg.preprocess)
    trees = extract_contour_trees(prep.binary, config=cfg.tree_filter)
    prefix = graph_id_prefix if graph_id_prefix is not None else f"extracted_{source_image_id}"

    graphs: list[HierarchyGraph] = []
    for idx, tree in enumerate(trees):
        gid = prefix if idx == 0 and len(trees) == 1 else f"{prefix}_{idx}"
        graphs.append(
            _build_graph_from_tree(
                tree,
                prep=prep,
                cfg=cfg,
                graph_id=gid,
                source_image_id=source_image_id,
                object_class=object_class,
                reference_root_contour=reference_root_contour,
            )
        )
    return graphs


def extract_hierarchy_graph(
    image: NDArray[np.uint8],
    *,
    source_image_id: str = "unknown",
    object_class: str = "unknown",
    graph_id: str | None = None,
    config: ExtractionConfig | None = None,
    reference_root_contour: ContourLike | None = None,
) -> HierarchyGraph:
    """Extract the primary (largest-area root) ``HierarchyGraph`` from ``image``."""
    prefix = graph_id if graph_id is not None else f"extracted_{source_image_id}"
    graphs = extract_all_hierarchy_graphs(
        image,
        source_image_id=source_image_id,
        object_class=object_class,
        graph_id_prefix=prefix,
        config=config,
        reference_root_contour=reference_root_contour,
    )
    if not graphs:
        msg = "No valid contour hierarchy detected in image."
        raise ValueError(msg)
    primary = graphs[0]
    if graph_id is not None and primary.graph_id != graph_id:
        return primary.model_copy(update={"graph_id": graph_id})
    return primary
