"""Canonical types and coordinate projection contracts for Phase 2 localization."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.schema.graph import (
    BoundingBox,
    HierarchyGraph,
    MetadataScalar,
    OrientedPose,
    Point2D,
)

RegionRole: TypeAlias = Literal["parent", "child", "unknown"]
AffineMatrixTuple: TypeAlias = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
]


class LocalizationBackend(StrEnum):
    """Supported neural and oracle parent/child localization backends."""

    NEURAL_FPN = "neural_fpn"
    GDINO_SAM2 = "gdino_sam2"
    YOLO_SAM2 = "yolo_sam2"
    ORACLE = "oracle"


@dataclass(frozen=True)
class DetectedRegion:
    """Single detected object or part instance with binary mask and pose."""

    region_id: str
    class_label: str
    role: RegionRole
    confidence: float
    bbox: BoundingBox
    mask: NDArray[np.uint8]
    contour_points: tuple[Point2D, ...]
    pose: OrientedPose
    slot_hint: str | None = None
    metadata: dict[str, MetadataScalar] = field(default_factory=dict)


def _apply_affine(
    matrix: NDArray[np.float64],
    pts: NDArray[np.float64],
) -> NDArray[np.float64]:
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2:
        msg = f"Expected (N, 2) point array, got shape {pts_arr.shape}."
        raise ValueError(msg)
    if pts_arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    linear = matrix[:, :2]
    translation = matrix[:, 2]
    return np.asarray(pts_arr @ linear.T + translation, dtype=np.float64)


def _bbox_corners(bbox: BoundingBox) -> NDArray[np.float64]:
    return np.array(
        [
            [bbox.x_min, bbox.y_min],
            [bbox.x_max, bbox.y_min],
            [bbox.x_max, bbox.y_max],
            [bbox.x_min, bbox.y_max],
        ],
        dtype=np.float64,
    )


def _points_to_bbox(pts: NDArray[np.float64]) -> BoundingBox:
    x_min = float(np.min(pts[:, 0]))
    y_min = float(np.min(pts[:, 1]))
    x_max = float(np.max(pts[:, 0]))
    y_max = float(np.max(pts[:, 1]))
    return BoundingBox(
        x=x_min,
        y=y_min,
        width=max(x_max - x_min, 1e-6),
        height=max(y_max - y_min, 1e-6),
    )


class CanonicalFrameTransform(BaseModel):
    """Invertible 2D affine similarity transform between image and canonical parent space."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canvas_size: int = Field(gt=0)
    padding_ratio: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)
    source_pose: OrientedPose
    scale_factor: float = Field(gt=0.0, allow_inf_nan=False)
    rotation_deg: float = Field(allow_inf_nan=False)
    forward_matrix: AffineMatrixTuple
    inverse_matrix: AffineMatrixTuple

    @model_validator(mode="after")
    def _validate_finite_matrices(self) -> CanonicalFrameTransform:
        fwd = np.asarray(self.forward_matrix, dtype=np.float64)
        inv = np.asarray(self.inverse_matrix, dtype=np.float64)
        if not (np.isfinite(fwd).all() and np.isfinite(inv).all()):
            msg = "CanonicalFrameTransform matrices must contain finite values."
            raise ValueError(msg)
        return self

    def forward_array(self) -> NDArray[np.float64]:
        """Return the ``(2, 3)`` image-to-canonical affine matrix."""
        return np.asarray(self.forward_matrix, dtype=np.float64)

    def inverse_array(self) -> NDArray[np.float64]:
        """Return the ``(2, 3)`` canonical-to-image affine matrix."""
        return np.asarray(self.inverse_matrix, dtype=np.float64)

    def to_canonical_points(self, pts: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project ``(N, 2)`` image-space points into canonical parent canvas coordinates."""
        return _apply_affine(self.forward_array(), pts)

    def to_image_points(self, pts: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project ``(N, 2)`` canonical-canvas points back into image coordinates."""
        return _apply_affine(self.inverse_array(), pts)

    def to_canonical_bbox(self, bbox: BoundingBox) -> BoundingBox:
        """Project an image-space bounding box into a tight canonical axis-aligned box."""
        transformed = self.to_canonical_points(_bbox_corners(bbox))
        return _points_to_bbox(transformed)

    def to_image_bbox(self, bbox: BoundingBox) -> BoundingBox:
        """Project a canonical bounding box into a tight image-space axis-aligned box."""
        transformed = self.to_image_points(_bbox_corners(bbox))
        return _points_to_bbox(transformed)

    def to_image_quad(
        self,
        bbox: BoundingBox,
    ) -> tuple[Point2D, Point2D, Point2D, Point2D]:
        """Project canonical box corners (TL, TR, BR, BL) back into image coordinates."""
        transformed = self.to_image_points(_bbox_corners(bbox))
        return (
            Point2D(x=float(transformed[0, 0]), y=float(transformed[0, 1])),
            Point2D(x=float(transformed[1, 0]), y=float(transformed[1, 1])),
            Point2D(x=float(transformed[2, 0]), y=float(transformed[2, 1])),
            Point2D(x=float(transformed[3, 0]), y=float(transformed[3, 1])),
        )


@dataclass(frozen=True)
class CanonicalParentCrop:
    """Pose-canonicalized parent RGB crop, masks, and invertible coordinate transform."""

    parent_node_id: str
    object_class: str
    canonical_rgb: NDArray[np.uint8]
    canonical_parent_mask: NDArray[np.uint8]
    canonical_child_masks: dict[str, NDArray[np.uint8]]
    transform: CanonicalFrameTransform


class PatchTileSpec(BaseModel):
    """Metadata and coordinate linkage for a single multi-scale canonical patch tile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tile_id: str = Field(min_length=1)
    parent_node_id: str = Field(min_length=1)
    scale_level: int = Field(ge=0)
    tile_size: int = Field(gt=0)
    stride: int = Field(gt=0)
    grid_row: int = Field(ge=0)
    grid_col: int = Field(ge=0)
    canonical_bbox: BoundingBox
    image_bbox: BoundingBox
    image_quad: tuple[Point2D, Point2D, Point2D, Point2D]
    relative_center: Point2D
    parent_mask_coverage: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    overlapping_child_ids: tuple[str, ...] = ()
    primary_child_id: str | None = None


@dataclass(frozen=True)
class PatchTile:
    """Extracted RGB + binary parent mask patch paired with its ``PatchTileSpec``."""

    spec: PatchTileSpec
    rgb: NDArray[np.uint8]
    mask: NDArray[np.uint8]


@dataclass(frozen=True)
class PatchTileGrid:
    """Multi-scale collection of tiles extracted inside a canonicalized parent mask."""

    parent_node_id: str
    canonical_size: int
    scales: tuple[int, ...]
    tiles: tuple[PatchTile, ...]

    def to_manifest(self) -> tuple[PatchTileSpec, ...]:
        """Return serializable ``PatchTileSpec`` entries for all tiles."""
        return tuple(tile.spec for tile in self.tiles)

    def tiles_at_scale(self, scale_level: int) -> tuple[PatchTile, ...]:
        """Return all tiles belonging to ``scale_level``."""
        return tuple(tile for tile in self.tiles if tile.spec.scale_level == scale_level)


@dataclass(frozen=True)
class LocalizedObjectResult:
    """Complete Phase 2 localization output for one detected parent assembly."""

    graph: HierarchyGraph
    canonical_crop: CanonicalParentCrop
    tile_grid: PatchTileGrid
    parent_mask: NDArray[np.uint8]
    node_masks: dict[str, NDArray[np.uint8]]
    backend: LocalizationBackend
    confidence: float


@dataclass(frozen=True)
class SceneLocalizationResult:
    """Complete Phase 2 localization output across all parent assemblies in an image."""

    source_image_id: str
    image_width: int
    image_height: int
    objects: tuple[LocalizedObjectResult, ...]
    backend: LocalizationBackend
    runtime_ms: float
