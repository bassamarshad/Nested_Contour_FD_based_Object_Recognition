"""Parent pose canonicalization, affine frame warping, and relative geometry."""

from __future__ import annotations

import math
from typing import Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.descriptors.contour_utils import ContourLike
from hfor.descriptors.geometric import normalized_min_area_rect
from hfor.descriptors.procrustes import procrustes_align
from hfor.schema.graph import OrientedPose, Point2D, RelativeGeometry

CanonicalizationMode: TypeAlias = Literal["min_area_rect", "procrustes"]


class CanonicalizationConfig(BaseModel):
    """Configuration for parent pose normalization and canonical frame warping."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: CanonicalizationMode = "min_area_rect"
    procrustes_num_points: int = Field(default=64, ge=16, le=512)
    warp_output_size: int = Field(default=256, ge=64, le=1024)
    warp_padding_ratio: float = Field(default=1.15, ge=1.0, le=2.0, allow_inf_nan=False)


def normalize_angle_deg(angle: float) -> float:
    """Wrap an angle in degrees into ``[-180.0, 180.0)``."""
    return ((angle + 180.0) % 360.0) - 180.0


def compute_oriented_pose(contour: ContourLike) -> OrientedPose:
    """Compute a normalized ``OrientedPose`` from a contour's minimum-area rectangle."""
    (cx, cy), width, height, angle_deg = normalized_min_area_rect(contour)
    return OrientedPose(
        center=Point2D(x=cx, y=cy),
        width=width,
        height=height,
        angle_deg=angle_deg,
    )


def canonicalize_parent_pose(
    root_contour: ContourLike,
    *,
    config: CanonicalizationConfig | None = None,
    reference_root_contour: ContourLike | None = None,
) -> tuple[OrientedPose, float | None]:
    """Compute canonical ``OrientedPose`` and optional Procrustes disparity for a parent root."""
    cfg = config if config is not None else CanonicalizationConfig()
    base_pose = compute_oriented_pose(root_contour)

    if cfg.mode == "procrustes" or reference_root_contour is not None:
        if reference_root_contour is None:
            msg = "reference_root_contour is required when canonicalization mode='procrustes'."
            raise ValueError(msg)
        result = procrustes_align(
            root_contour,
            reference_root_contour,
            num_points=cfg.procrustes_num_points,
            optimize_cyclic_shift=True,
        )
        # result.rotation_deg aligns source -> reference; object pose is the inverse angle.
        canonical_pose = base_pose.model_copy(
            update={"angle_deg": normalize_angle_deg(-result.rotation_deg)}
        )
        return canonical_pose, result.disparity

    return base_pose, None


def compute_relative_geometry(
    *,
    child_pose: OrientedPose,
    child_area: float,
    parent_pose: OrientedPose,
    parent_area: float,
) -> RelativeGeometry:
    """Compute child pose and scale expressed inside the direct parent's canonical frame."""
    p_area = max(parent_area, 1e-6)
    c_area = max(child_area, 1e-6)
    parent_scale = math.sqrt(p_area)

    dx = child_pose.center.x - parent_pose.center.x
    dy = child_pose.center.y - parent_pose.center.y
    theta = math.radians(-parent_pose.angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rx = cos_t * dx - sin_t * dy
    ry = sin_t * dx + cos_t * dy

    return RelativeGeometry(
        offset=Point2D(x=rx / parent_scale, y=ry / parent_scale),
        scale_ratio=math.sqrt(c_area / p_area),
        orientation_delta_deg=normalize_angle_deg(child_pose.angle_deg - parent_pose.angle_deg),
        area_ratio=c_area / p_area,
    )


def warp_to_canonical_frame(
    image: NDArray[np.uint8],
    pose: OrientedPose,
    *,
    output_size: int = 256,
    padding_ratio: float = 1.15,
    border_value: int = 0,
) -> NDArray[np.uint8]:
    """Warp an image region into a centered, scale- and orientation-canonicalized square crop."""
    if output_size < 16:
        msg = f"output_size must be >= 16, got {output_size}."
        raise ValueError(msg)
    if padding_ratio < 1.0:
        msg = f"padding_ratio must be >= 1.0, got {padding_ratio}."
        raise ValueError(msg)

    max_extent = max(pose.width, pose.height, 1e-3)
    scale = float(output_size) / (max_extent * padding_ratio)
    center = (pose.center.x, pose.center.y)
    mat = np.asarray(cv2.getRotationMatrix2D(center, pose.angle_deg, scale), dtype=np.float64)

    out_center = float(output_size) / 2.0
    mat[0, 2] += out_center - pose.center.x
    mat[1, 2] += out_center - pose.center.y

    warped = cv2.warpAffine(
        image,
        mat,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(float(border_value),),
    )
    return np.ascontiguousarray(np.asarray(warped, dtype=np.uint8), dtype=np.uint8)
