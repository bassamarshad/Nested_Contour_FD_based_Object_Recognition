"""Unified Phase 2 hierarchical localization pipeline orchestrator and factory."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.localization.canonicalize import (
    CanonicalizeConfig,
    canonicalize_parent,
    estimate_canonical_pose,
)
from hfor.localization.hierarchy import (
    build_hierarchy_graph,
    compute_relative_geometry,
    resolve_parent_child_trees,
)
from hfor.localization.tiling import TilingConfig, extract_multiscale_tiles
from hfor.localization.types import (
    DetectedRegion,
    LocalizationBackend,
    LocalizedObjectResult,
    SceneLocalizationResult,
)


class RegionDetector(Protocol):
    """Protocol implemented by all Phase 2 parent/child localization backends."""

    backend: LocalizationBackend

    def detect_regions(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        prompts: Sequence[str] | None = None,
    ) -> list[DetectedRegion]:
        """Detect parent and child masks from an ``(H, W, 3)`` RGB uint8 image."""
        ...


class LocalizationPipelineConfig(BaseModel):
    """Top-level configuration for tree assembly, pose canonicalization, and tiling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: LocalizationBackend = LocalizationBackend.NEURAL_FPN
    containment_threshold: float = Field(default=0.65, gt=0.0, le=1.0, allow_inf_nan=False)
    nms_iou_threshold: float = Field(default=0.80, gt=0.0, le=1.0, allow_inf_nan=False)
    max_depth: int = Field(default=3, ge=1, le=6)
    canonicalize: CanonicalizeConfig = Field(default_factory=CanonicalizeConfig)
    tiling: TilingConfig = Field(default_factory=TilingConfig)


class HierarchicalLocalizer:
    """End-to-end Phase 2 orchestrator: detect -> tree -> canonicalize -> tile."""

    def __init__(
        self,
        detector: RegionDetector,
        *,
        config: LocalizationPipelineConfig | None = None,
    ) -> None:
        self.detector = detector
        self.config = (
            config if config is not None else LocalizationPipelineConfig(backend=detector.backend)
        )

    def localize_scene(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        source_image_id: str = "image_0",
        prompts: Sequence[str] | None = None,
    ) -> SceneLocalizationResult:
        """Localize all parent assemblies and their child hierarchies in ``image_rgb``."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            msg = f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}."
            raise ValueError(msg)

        t0 = time.perf_counter()
        height, width = image_rgb.shape[:2]
        regions = self.detector.detect_regions(image_rgb, prompts=prompts)
        trees = resolve_parent_child_trees(
            regions,
            containment_threshold=self.config.containment_threshold,
            nms_iou_threshold=self.config.nms_iou_threshold,
            max_depth=self.config.max_depth,
        )

        objects: list[LocalizedObjectResult] = []
        for idx, tree in enumerate(trees):
            graph, node_masks = build_hierarchy_graph(
                tree,
                graph_id=f"{source_image_id}_obj_{idx}",
                source_image_id=source_image_id,
                image_width=width,
                image_height=height,
                backend=self.detector.backend,
                extra_metadata={"object_index": idx},
            )
            root_node = graph.get_node(graph.root_node_id)
            parent_mask = node_masks[root_node.node_id]
            child_masks = {
                nid: mask for nid, mask in node_masks.items() if nid != root_node.node_id
            }
            is_neural = self.detector.backend != LocalizationBackend.ORACLE
            canonical_pose = estimate_canonical_pose(
                parent_mask,
                fallback_pose=root_node.pose,
                child_masks=child_masks,
                refine_with_pca=self.config.canonicalize.refine_orientation_with_pca,
                isotropic_ratio_threshold=self.config.canonicalize.isotropic_ratio_threshold,
                recover_isotropic_from_children=is_neural,
            )
            if is_neural:
                parent_area = float(max(int(np.count_nonzero(parent_mask > 0)), 1))
                updated_nodes = []
                for node in graph.nodes:
                    if node.node_id == root_node.node_id:
                        updated_nodes.append(node.model_copy(update={"pose": canonical_pose}))
                    elif node.parent_id == root_node.node_id:
                        c_area = float(max(int(np.count_nonzero(node_masks[node.node_id] > 0)), 1))
                        rel_g = compute_relative_geometry(
                            child_pose=node.pose,
                            child_area=c_area,
                            parent_pose=canonical_pose,
                            parent_area=parent_area,
                        )
                        updated_nodes.append(node.model_copy(update={"relative_geometry": rel_g}))
                    else:
                        updated_nodes.append(node)
                graph = graph.model_copy(
                    update={
                        "canonical_frame": canonical_pose,
                        "nodes": tuple(updated_nodes),
                    }
                )
            canonical_crop = canonicalize_parent(
                image_rgb,
                parent_mask,
                child_masks,
                canonical_pose,
                parent_node_id=root_node.node_id,
                object_class=graph.object_class,
                config=self.config.canonicalize,
            )
            tile_grid = extract_multiscale_tiles(canonical_crop, config=self.config.tiling)
            objects.append(
                LocalizedObjectResult(
                    graph=graph,
                    canonical_crop=canonical_crop,
                    tile_grid=tile_grid,
                    parent_mask=parent_mask,
                    node_masks=node_masks,
                    backend=self.detector.backend,
                    confidence=float(tree.nodes[0].region.confidence),
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SceneLocalizationResult(
            source_image_id=source_image_id,
            image_width=width,
            image_height=height,
            objects=tuple(objects),
            backend=self.detector.backend,
            runtime_ms=elapsed_ms,
        )

    def localize_single(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        source_image_id: str = "image_0",
        prompts: Sequence[str] | None = None,
    ) -> LocalizedObjectResult:
        """Localize the highest-confidence / largest parent assembly in ``image_rgb``."""
        scene = self.localize_scene(
            image_rgb,
            source_image_id=source_image_id,
            prompts=prompts,
        )
        if not scene.objects:
            msg = (
                f"No parent object detected in '{source_image_id}' using backend "
                f"'{self.detector.backend}'."
            )
            raise ValueError(msg)
        return max(
            scene.objects,
            key=lambda obj: (obj.confidence, int(np.count_nonzero(obj.parent_mask))),
        )


def build_localizer(
    backend: LocalizationBackend | str = LocalizationBackend.NEURAL_FPN,
    *,
    detector: RegionDetector | None = None,
    pipeline_config: LocalizationPipelineConfig | None = None,
) -> HierarchicalLocalizer:
    """Construct a ``HierarchicalLocalizer`` for ``backend`` or a prebuilt ``detector``."""
    resolved_backend = (
        backend if isinstance(backend, LocalizationBackend) else LocalizationBackend(backend)
    )
    if detector is not None:
        return HierarchicalLocalizer(detector, config=pipeline_config)

    if resolved_backend == LocalizationBackend.NEURAL_FPN:
        from hfor.localization.neural_localizer import NeuralFpnDetector

        return HierarchicalLocalizer(NeuralFpnDetector(), config=pipeline_config)
    if resolved_backend == LocalizationBackend.GDINO_SAM2:
        from hfor.localization.gdino_sam2 import GroundingDinoSam2Detector

        return HierarchicalLocalizer(GroundingDinoSam2Detector(), config=pipeline_config)
    if resolved_backend == LocalizationBackend.YOLO_SAM2:
        from hfor.localization.yolo_sam2 import YoloSam2Detector

        return HierarchicalLocalizer(YoloSam2Detector(), config=pipeline_config)
    msg = (
        "OracleMaskDetector requires an explicit HierarchyGraph or DetectedRegion list; "
        "pass detector=OracleMaskDetector.from_graph(graph) directly."
    )
    raise ValueError(msg)
