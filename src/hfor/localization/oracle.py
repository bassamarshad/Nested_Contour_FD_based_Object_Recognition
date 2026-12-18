"""Oracle mask localization backend for ground-truth invariants and ablations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from hfor.datasets.loader import render_node_masks
from hfor.localization.hierarchy import mask_to_contour_and_pose
from hfor.localization.types import DetectedRegion, LocalizationBackend, RegionRole
from hfor.schema.graph import HierarchyGraph


class OracleMaskDetector:
    """``RegionDetector`` wrapping a ground-truth ``HierarchyGraph`` or precomputed masks."""

    backend: LocalizationBackend = LocalizationBackend.ORACLE

    def __init__(self, *, regions: Sequence[DetectedRegion]) -> None:
        self._regions = tuple(regions)

    @classmethod
    def from_graph(
        cls,
        graph: HierarchyGraph,
        *,
        confidence: float = 1.0,
    ) -> OracleMaskDetector:
        """Construct an ``OracleMaskDetector`` directly from ``HierarchyGraph`` node polygons."""
        masks = render_node_masks(graph)
        regions: list[DetectedRegion] = []
        for node in graph.nodes:
            mask = masks[node.node_id]
            role: RegionRole = "parent" if node.parent_id is None else "child"
            label = graph.object_class if node.parent_id is None else node.class_label
            contour_pts, bbox, pose, _ = mask_to_contour_and_pose(mask, min_area=4.0)
            regions.append(
                DetectedRegion(
                    region_id=node.node_id,
                    class_label=label,
                    role=role,
                    confidence=confidence,
                    bbox=bbox,
                    mask=mask,
                    contour_points=contour_pts,
                    pose=pose,
                    slot_hint=node.slot_id,
                )
            )
        return cls(regions=regions)

    def detect_regions(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        prompts: Sequence[str] | None = None,
    ) -> list[DetectedRegion]:
        """Return pre-loaded oracle ``DetectedRegion`` instances after validating image shape."""
        _ = prompts
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            msg = f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}."
            raise ValueError(msg)
        height, width = image_rgb.shape[:2]
        for region in self._regions:
            if region.mask.shape != (height, width):
                msg = (
                    f"Oracle mask shape {region.mask.shape} for '{region.region_id}' "
                    f"does not match image dimensions {(height, width)}."
                )
                raise ValueError(msg)
        return list(self._regions)
