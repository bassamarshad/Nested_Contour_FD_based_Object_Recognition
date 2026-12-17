"""Pure-OpenCV pixel/contour micro-anomaly overlay visualization."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.anomaly.scorer import InspectionReport, LocalizedAnomalyRegion
from hfor.schema.graph import AnomalyType, BoundingBox, Point2D

BGRColor = tuple[int, int, int]


class OverlayConfig(BaseModel):
    """Styling and display toggles for micro-anomaly visualization overlays."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nominal_parent_color: BGRColor = (70, 185, 80)
    nominal_child_color: BGRColor = (200, 165, 60)
    structural_anomaly_color: BGRColor = (45, 45, 240)
    geometric_anomaly_color: BGRColor = (20, 145, 255)
    shape_anomaly_color: BGRColor = (185, 45, 235)
    banner_pass_color: BGRColor = (40, 130, 50)
    banner_fail_color: BGRColor = (35, 35, 180)
    alpha: float = Field(default=0.28, ge=0.0, le=0.8, allow_inf_nan=False)
    contour_thickness: int = Field(default=2, ge=1, le=8)
    bbox_thickness: int = Field(default=2, ge=1, le=8)
    font_scale: float = Field(default=0.45, gt=0.1, le=2.0, allow_inf_nan=False)
    show_nominal_contours: bool = True
    show_bboxes: bool = True
    show_drift_arrows: bool = True
    show_labels: bool = True
    show_banner: bool = True


def _region_color(anomaly_type: AnomalyType, cfg: OverlayConfig) -> BGRColor:
    """Select BGR highlight color for an anomaly category."""
    if anomaly_type in (
        AnomalyType.MISSING_CHILD,
        AnomalyType.EXTRA_CHILD,
        AnomalyType.ABNORMAL_DEPTH,
    ):
        return cfg.structural_anomaly_color
    if anomaly_type in (
        AnomalyType.SPATIAL_DRIFT,
        AnomalyType.ROTATION_SHIFT,
        AnomalyType.SCALE_SHIFT,
    ):
        return cfg.geometric_anomaly_color
    return cfg.shape_anomaly_color


def _points_to_cv2(points: tuple[Point2D, ...]) -> NDArray[np.int32]:
    """Convert ``Point2D`` sequence into ``(N, 1, 2)`` int32 array for OpenCV."""
    coords = np.rint([(pt.x, pt.y) for pt in points]).astype(np.int32)
    return coords.reshape(-1, 1, 2)


def _draw_dashed_line(
    canvas: NDArray[np.uint8],
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: BGRColor,
    thickness: int,
    dash_len: float = 8.0,
    gap_len: float = 5.0,
) -> None:
    """Draw a dashed line segment between ``p0`` and ``p1``."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux = dx / dist
    uy = dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash_len, dist)
        sx = round(p0[0] + ux * pos)
        sy = round(p0[1] + uy * pos)
        ex = round(p0[0] + ux * end)
        ey = round(p0[1] + uy * end)
        cv2.line(canvas, (sx, sy), (ex, ey), color, thickness, lineType=cv2.LINE_AA)
        pos += dash_len + gap_len


def _draw_dashed_polygon(
    canvas: NDArray[np.uint8],
    points: tuple[Point2D, ...],
    color: BGRColor,
    thickness: int,
) -> None:
    """Draw a closed dashed polygon outline."""
    n_pts = len(points)
    if n_pts < 2:
        return
    for idx in range(n_pts):
        a = points[idx]
        b = points[(idx + 1) % n_pts]
        _draw_dashed_line(canvas, (a.x, a.y), (b.x, b.y), color, thickness)


def _draw_dashed_rect(
    canvas: NDArray[np.uint8],
    bbox: BoundingBox,
    color: BGRColor,
    thickness: int,
) -> None:
    """Draw a dashed axis-aligned bounding box."""
    corners = (
        (bbox.x_min, bbox.y_min),
        (bbox.x_max, bbox.y_min),
        (bbox.x_max, bbox.y_max),
        (bbox.x_min, bbox.y_max),
    )
    for idx in range(4):
        _draw_dashed_line(canvas, corners[idx], corners[(idx + 1) % 4], color, thickness)


def _draw_clipped_label(
    canvas: NDArray[np.uint8],
    text: str,
    anchor_xy: tuple[float, float],
    bg_color: BGRColor,
    font_scale: float,
    *,
    top_margin: int,
) -> None:
    """Render a high-contrast text badge clamped inside canvas boundaries."""
    height, width = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    box_w = text_w + 2 * pad
    box_h = text_h + baseline + 2 * pad

    x0 = round(anchor_xy[0])
    y0 = round(anchor_xy[1]) - box_h - 4
    if y0 < top_margin + 2:
        y0 = round(anchor_xy[1]) + 4

    x0 = max(4, min(x0, max(4, width - box_w - 4)))
    y0 = max(top_margin + 2, min(y0, max(top_margin + 2, height - box_h - 4)))

    cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), bg_color, cv2.FILLED)
    cv2.putText(
        canvas,
        text,
        (x0 + pad, y0 + pad + text_h),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )


def _to_bgr_canvas(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert a 2D grayscale or 3-channel BGR uint8 image into a contiguous BGR canvas."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(arr.copy(), dtype=np.uint8)
    msg = f"Expected 2D grayscale or (H, W, 3) BGR uint8 image, got shape {arr.shape}."
    raise ValueError(msg)


def render_anomaly_overlay(
    image: NDArray[np.uint8],
    report: InspectionReport,
    *,
    config: OverlayConfig | None = None,
) -> NDArray[np.uint8]:
    """Render localized contours, bounding boxes, drift vectors, and status banner."""
    cfg = config if config is not None else OverlayConfig()
    canvas = _to_bgr_canvas(image)
    height, width = canvas.shape[:2]
    banner_h = 28 if cfg.show_banner else 0

    if cfg.show_nominal_contours:
        for node in report.scored_graph.nodes:
            if node.anomaly_flags:
                continue
            pts = _points_to_cv2(node.contour_points)
            color = cfg.nominal_parent_color if node.depth == 0 else cfg.nominal_child_color
            cv2.polylines(
                canvas,
                [pts],
                isClosed=True,
                color=color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    if cfg.alpha > 0.0 and report.localized_regions:
        fill_layer = canvas.copy()
        for region in report.localized_regions:
            if len(region.contour_points) < 3:
                continue
            color = _region_color(region.anomaly_type, cfg)
            pts = _points_to_cv2(region.contour_points)
            cv2.fillPoly(fill_layer, [pts], color)
        blended = cv2.addWeighted(fill_layer, cfg.alpha, canvas, 1.0 - cfg.alpha, 0.0)
        canvas = np.ascontiguousarray(np.asarray(blended, dtype=np.uint8), dtype=np.uint8)

    for region in report.localized_regions:
        _draw_region_annotations(canvas, region, cfg, top_margin=banner_h)

    if cfg.show_banner:
        banner_bg = cfg.banner_fail_color if report.is_anomalous else cfg.banner_pass_color
        banner_layer = canvas.copy()
        cv2.rectangle(banner_layer, (0, 0), (width, banner_h), banner_bg, cv2.FILLED)
        blended_banner = cv2.addWeighted(banner_layer, 0.82, canvas, 0.18, 0.0)
        canvas = np.ascontiguousarray(np.asarray(blended_banner, dtype=np.uint8), dtype=np.uint8)

        if report.is_anomalous:
            status_txt = (
                f"CLASS: {report.object_class} | ANOMALY ({len(report.localized_regions)}) "
                f"| MAX={report.max_fused_score:.2f}"
            )
        else:
            status_txt = (
                f"CLASS: {report.object_class} | PASS "
                f"({report.matched_slot_count}/{report.expected_slot_count} slots)"
            )
        cv2.putText(
            canvas,
            status_txt,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            min(cfg.font_scale + 0.05, 0.6),
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )

    assert canvas.shape == (height, width, 3)
    return canvas


def _draw_region_annotations(
    canvas: NDArray[np.uint8],
    region: LocalizedAnomalyRegion,
    cfg: OverlayConfig,
    *,
    top_margin: int,
) -> None:
    """Draw contour outline, bbox, optional drift vector, and callout badge for one region."""
    color = _region_color(region.anomaly_type, cfg)
    is_missing = region.anomaly_type == AnomalyType.MISSING_CHILD

    if len(region.contour_points) >= 3:
        if is_missing:
            _draw_dashed_polygon(canvas, region.contour_points, color, cfg.contour_thickness)
        else:
            pts = _points_to_cv2(region.contour_points)
            cv2.polylines(
                canvas,
                [pts],
                isClosed=True,
                color=color,
                thickness=cfg.contour_thickness,
                lineType=cv2.LINE_AA,
            )

    if cfg.show_bboxes:
        if is_missing:
            _draw_dashed_rect(canvas, region.bbox, color, cfg.bbox_thickness)
        else:
            p0 = (round(region.bbox.x_min), round(region.bbox.y_min))
            p1 = (round(region.bbox.x_max), round(region.bbox.y_max))
            cv2.rectangle(canvas, p0, p1, color, cfg.bbox_thickness, lineType=cv2.LINE_AA)

    if (
        cfg.show_drift_arrows
        and region.anomaly_type == AnomalyType.SPATIAL_DRIFT
        and region.expected_center is not None
        and region.observed_center is not None
    ):
        exp_pt = (round(region.expected_center.x), round(region.expected_center.y))
        obs_pt = (round(region.observed_center.x), round(region.observed_center.y))
        cv2.drawMarker(
            canvas,
            exp_pt,
            color,
            markerType=cv2.MARKER_CROSS,
            markerSize=10,
            thickness=2,
            line_type=cv2.LINE_AA,
        )
        cv2.arrowedLine(
            canvas,
            exp_pt,
            obs_pt,
            color,
            thickness=2,
            line_type=cv2.LINE_AA,
            tipLength=0.25,
        )

    if cfg.show_labels:
        target_name = region.slot_id if region.slot_id is not None else (region.node_id or "node")
        label = f"{target_name}: {region.anomaly_type.value} ({region.score:.2f})"
        _draw_clipped_label(
            canvas,
            label,
            (region.bbox.x_min, region.bbox.y_min),
            color,
            cfg.font_scale,
            top_margin=top_margin,
        )


def save_overlay_image(overlay: NDArray[np.uint8], path: Path) -> Path:
    """Write a rendered BGR overlay image to ``path``, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), overlay):
        msg = f"Failed to write anomaly overlay image to '{path}'."
        raise OSError(msg)
    return path
