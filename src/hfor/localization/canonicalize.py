"""Pose canonicalization and invertible parent-frame affine alignment."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.localization.hierarchy import (
    _rotate_delta,
    mask_to_contour_and_pose,
    normalize_angle_deg,
    normalize_axis_angle_deg,
)
from hfor.localization.types import CanonicalFrameTransform, CanonicalParentCrop
from hfor.schema.graph import OrientedPose


class CanonicalizeConfig(BaseModel):
    """Configuration for pose-canonicalized parent cropping and alignment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canvas_size: int = Field(default=512, ge=64, le=2048)
    padding_ratio: float = Field(default=0.15, ge=0.0, lt=0.5, allow_inf_nan=False)
    border_mode: Literal["constant", "replicate"] = "constant"
    border_rgb: tuple[int, int, int] = (0, 0, 0)
    mask_background: bool = False
    refine_orientation_with_pca: bool = True
    isotropic_ratio_threshold: float = Field(default=0.92, gt=0.5, le=1.0, allow_inf_nan=False)


def estimate_canonical_pose(
    parent_mask: NDArray[np.uint8],
    *,
    fallback_pose: OrientedPose | None = None,
    child_masks: dict[str, NDArray[np.uint8]] | None = None,
    refine_with_pca: bool = True,
    isotropic_ratio_threshold: float = 0.92,
    recover_isotropic_from_children: bool = False,
) -> OrientedPose:
    """Estimate a stable canonical ``OrientedPose`` with PCA and child-centroid tie-breaking."""
    _, _, rect_pose, _ = mask_to_contour_and_pose(parent_mask)
    major = max(rect_pose.width, rect_pose.height)
    minor = min(rect_pose.width, rect_pose.height)
    ratio = minor / max(major, 1e-6)

    parent_area = float(max(int(np.count_nonzero(parent_mask > 0)), 1))
    angle_deg = rect_pose.angle_deg
    if ratio >= isotropic_ratio_threshold:
        angle_deg = fallback_pose.angle_deg if fallback_pose is not None else 0.0
        if recover_isotropic_from_children and child_masks:
            centroids: list[tuple[float, float]] = []
            elongated_candidates: list[tuple[float, float]] = []
            sub_xs: list[NDArray[np.intp]] = []
            sub_ys: list[NDArray[np.intp]] = []
            for mask in child_masks.values():
                ys_c, xs_c = np.nonzero(mask > 0)
                c_area = float(len(xs_c))
                if c_area < 4.0 or c_area >= 0.70 * parent_area:
                    continue
                centroids.append((float(np.mean(xs_c)), float(np.mean(ys_c))))
                sub_xs.append(xs_c)
                sub_ys.append(ys_c)
                try:
                    _, _, c_pose, _ = mask_to_contour_and_pose(mask, min_area=4.0)
                    c_maj = max(c_pose.width, c_pose.height)
                    c_min = max(min(c_pose.width, c_pose.height), 1.0)
                    if c_maj / c_min >= 1.5:
                        elongated_candidates.append((c_area, c_pose.angle_deg))
                except ValueError:
                    pass

            recovered = False
            if len(centroids) >= 2:
                c_pts = np.asarray(centroids, dtype=np.float64)
                c_centered = c_pts - np.mean(c_pts, axis=0, keepdims=True)
                c_cov = (c_centered.T @ c_centered) / float(len(c_pts))
                c_eigvals, c_eigvecs = np.linalg.eigh(c_cov)
                if float(c_eigvals[-1]) > float(c_eigvals[0]) * 1.15:
                    major_vec = c_eigvecs[:, -1]
                    angle_deg = normalize_axis_angle_deg(
                        math.degrees(math.atan2(float(major_vec[1]), float(major_vec[0])))
                    )
                    recovered = True

            if not recovered and elongated_candidates:
                elongated_candidates.sort(key=lambda item: -item[0])
                angle_deg = normalize_axis_angle_deg(elongated_candidates[0][1])
                recovered = True

            if not recovered and sub_xs:
                all_sx = np.concatenate(sub_xs).astype(np.float64)
                all_sy = np.concatenate(sub_ys).astype(np.float64)
                if len(all_sx) >= 8:
                    pts = np.column_stack((all_sx, all_sy))
                    centered = pts - np.mean(pts, axis=0, keepdims=True)
                    cov = (centered.T @ centered) / float(len(pts))
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    if float(eigvals[-1]) > float(eigvals[0]) * 1.15:
                        major_vec = eigvecs[:, -1]
                        angle_deg = normalize_axis_angle_deg(
                            math.degrees(math.atan2(float(major_vec[1]), float(major_vec[0])))
                        )
    elif refine_with_pca:
        ys, xs = np.nonzero(parent_mask > 0)
        if len(xs) >= 8:
            pts = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
            centered = pts - np.mean(pts, axis=0, keepdims=True)
            cov = (centered.T @ centered) / float(len(pts))
            eigvals, eigvecs = np.linalg.eigh(cov)
            if float(eigvals[-1]) > float(eigvals[0]) * 1.15:
                major_vec = eigvecs[:, -1]
                angle_deg = normalize_axis_angle_deg(
                    math.degrees(math.atan2(float(major_vec[1]), float(major_vec[0])))
                )

    if child_masks:
        child_ys: list[NDArray[np.intp]] = []
        child_xs: list[NDArray[np.intp]] = []
        for mask in child_masks.values():
            ys_c, xs_c = np.nonzero(mask > 0)
            if len(xs_c) > 0:
                child_ys.append(ys_c)
                child_xs.append(xs_c)
        if child_xs:
            all_x = np.concatenate(child_xs).astype(np.float64)
            all_y = np.concatenate(child_ys).astype(np.float64)
            dx = float(np.mean(all_x)) - rect_pose.center.x
            dy = float(np.mean(all_y)) - rect_pose.center.y
            rx, ry = _rotate_delta(dx, dy, -angle_deg)
            if math.hypot(rx, ry) > 2.0:
                if ry > 1.0 or (abs(ry) <= 1.0 and rx < -1.0):
                    angle_deg = normalize_angle_deg(angle_deg + 180.0)
            elif recover_isotropic_from_children:
                # Symmetric child layout: deterministic 180-deg tie-break via 3rd moment along axis
                rel_x = all_x - rect_pose.center.x
                rel_y = all_y - rect_pose.center.y
                theta = math.radians(-angle_deg)
                proj = rel_x * math.cos(theta) - rel_y * math.sin(theta)
                std_p = float(np.std(proj))
                if std_p > 1e-3:
                    skew = float(np.mean((proj / std_p) ** 3))
                    if skew < -1e-2:
                        angle_deg = normalize_angle_deg(angle_deg + 180.0)

    return OrientedPose(
        center=rect_pose.center,
        width=rect_pose.width,
        height=rect_pose.height,
        angle_deg=float(angle_deg),
    )


def compute_canonical_transform(
    pose: OrientedPose,
    *,
    config: CanonicalizeConfig | None = None,
) -> CanonicalFrameTransform:
    """Compute an invertible 2x3 affine similarity transform for ``pose``."""
    cfg = config if config is not None else CanonicalizeConfig()
    target_extent = max(pose.width, pose.height) * (1.0 + 2.0 * cfg.padding_ratio)
    scale = float(cfg.canvas_size) / max(target_extent, 1e-6)
    half_canvas = float(cfg.canvas_size) / 2.0

    fwd = cv2.getRotationMatrix2D((pose.center.x, pose.center.y), pose.angle_deg, scale).astype(
        np.float64
    )
    fwd[0, 2] += half_canvas - pose.center.x
    fwd[1, 2] += half_canvas - pose.center.y
    inv = cv2.invertAffineTransform(fwd).astype(np.float64)

    fwd_tuple = (
        (float(fwd[0, 0]), float(fwd[0, 1]), float(fwd[0, 2])),
        (float(fwd[1, 0]), float(fwd[1, 1]), float(fwd[1, 2])),
    )
    inv_tuple = (
        (float(inv[0, 0]), float(inv[0, 1]), float(inv[0, 2])),
        (float(inv[1, 0]), float(inv[1, 1]), float(inv[1, 2])),
    )
    return CanonicalFrameTransform(
        canvas_size=cfg.canvas_size,
        padding_ratio=cfg.padding_ratio,
        source_pose=pose,
        scale_factor=scale,
        rotation_deg=pose.angle_deg,
        forward_matrix=fwd_tuple,
        inverse_matrix=inv_tuple,
    )


def canonicalize_parent(
    image_rgb: NDArray[np.uint8],
    parent_mask: NDArray[np.uint8],
    child_masks: dict[str, NDArray[np.uint8]],
    pose: OrientedPose,
    *,
    parent_node_id: str,
    object_class: str,
    config: CanonicalizeConfig | None = None,
) -> CanonicalParentCrop:
    """Warp an RGB image and parent/child binary masks into canonical parent coordinates."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        msg = f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}."
        raise ValueError(msg)
    cfg = config if config is not None else CanonicalizeConfig()
    transform = compute_canonical_transform(pose, config=cfg)
    fwd = transform.forward_array()
    dsize = (cfg.canvas_size, cfg.canvas_size)

    rgb_interp = cv2.INTER_AREA if transform.scale_factor < 1.0 else cv2.INTER_LINEAR
    border_flag = cv2.BORDER_REPLICATE if cfg.border_mode == "replicate" else cv2.BORDER_CONSTANT
    border_val = (int(cfg.border_rgb[0]), int(cfg.border_rgb[1]), int(cfg.border_rgb[2]))

    canonical_rgb = cv2.warpAffine(
        image_rgb,
        fwd,
        dsize,
        flags=rgb_interp,
        borderMode=border_flag,
        borderValue=border_val,
    )
    warped_parent = cv2.warpAffine(
        np.where(parent_mask > 0, 255, 0).astype(np.uint8),
        fwd,
        dsize,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    canonical_parent_mask = np.where(warped_parent > 127, 255, 0).astype(np.uint8)

    if cfg.mask_background:
        bg_fill = np.array(cfg.border_rgb, dtype=np.uint8).reshape(1, 1, 3)
        canonical_rgb = np.where(
            canonical_parent_mask[:, :, None] > 0,
            canonical_rgb,
            bg_fill,
        ).astype(np.uint8)

    canonical_child_masks: dict[str, NDArray[np.uint8]] = {}
    for child_id, cmask in child_masks.items():
        warped_child = cv2.warpAffine(
            np.where(cmask > 0, 255, 0).astype(np.uint8),
            fwd,
            dsize,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        canonical_child_masks[child_id] = np.where(warped_child > 127, 255, 0).astype(np.uint8)

    return CanonicalParentCrop(
        parent_node_id=parent_node_id,
        object_class=object_class,
        canonical_rgb=np.asarray(canonical_rgb, dtype=np.uint8),
        canonical_parent_mask=canonical_parent_mask,
        canonical_child_masks=canonical_child_masks,
        transform=transform,
    )


def project_canonical_heatmap_to_image(
    canonical_map: NDArray[np.float32],
    transform: CanonicalFrameTransform,
    *,
    image_width: int,
    image_height: int,
) -> NDArray[np.float32]:
    """Warp a ``(C, C)`` canonical-space float32 score map back into image coordinates."""
    if canonical_map.shape != (transform.canvas_size, transform.canvas_size):
        msg = (
            f"Expected canonical_map shape ({transform.canvas_size}, {transform.canvas_size}), "
            f"got {canonical_map.shape}."
        )
        raise ValueError(msg)
    warped = cv2.warpAffine(
        np.asarray(canonical_map, dtype=np.float32),
        transform.inverse_array(),
        (int(image_width), int(image_height)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.asarray(warped, dtype=np.float32)
