"""Normalized minAreaRect pose extraction and classical geometric / Hu moment features."""

from __future__ import annotations

import math

import cv2
import numpy as np

from hfor.descriptors.contour_utils import ContourLike, as_contour_xy, ensure_ccw
from hfor.schema.graph import GeometricFeatures


def _wrap_axis_angle_deg(angle_deg: float) -> float:
    """Wrap an undirected axis angle into ``[-90.0, 90.0)``."""
    wrapped = ((angle_deg + 90.0) % 180.0) - 90.0
    if wrapped >= 90.0 - 1e-12:
        return -90.0
    return wrapped


def normalized_min_area_rect(
    contour: ContourLike,
) -> tuple[tuple[float, float], float, float, float]:
    """Compute version-independent ``((cx, cy), width, height, angle_deg)``, ``width >= height``.

    Derives edge vectors directly from ``cv2.boxPoints(cv2.minAreaRect(...))`` and applies
    deterministic tie-breaking for near-square bounding boxes (< 2% side difference).
    """
    pts = ensure_ccw(as_contour_xy(contour))
    pts_f32 = pts.astype(np.float32).reshape(-1, 1, 2)
    rect = cv2.minAreaRect(pts_f32)
    box = np.asarray(cv2.boxPoints(rect), dtype=np.float64)

    edge0 = box[1] - box[0]
    edge1 = box[2] - box[1]
    len0 = float(np.hypot(edge0[0], edge0[1]))
    len1 = float(np.hypot(edge1[0], edge1[1]))

    ang0 = _wrap_axis_angle_deg(math.degrees(math.atan2(float(edge0[1]), float(edge0[0]))))
    ang1 = _wrap_axis_angle_deg(math.degrees(math.atan2(float(edge1[1]), float(edge1[0]))))

    max_len = max(len0, len1, 1e-9)
    if abs(len0 - len1) / max_len < 0.02:
        # Near-square tie-break: select the axis closest to horizontal (0 deg).
        if abs(ang0) <= abs(ang1):
            width, height, angle_deg = len0, len1, ang0
        else:
            width, height, angle_deg = len1, len0, ang1
    elif len0 >= len1:
        width, height, angle_deg = len0, len1, ang0
    else:
        width, height, angle_deg = len1, len0, ang1

    moments = cv2.moments(pts_f32)
    m00 = float(moments["m00"])
    if m00 > 1e-9:
        cx = float(moments["m10"]) / m00
        cy = float(moments["m01"]) / m00
    else:
        cx = float(rect[0][0])
        cy = float(rect[0][1])

    return ((cx, cy), max(width, 1e-3), max(height, 1e-3), angle_deg)


def compute_geometric_features(contour: ContourLike) -> GeometricFeatures:
    """Compute scalar geometric invariants and log-compressed Hu moments for ``contour``."""
    pts = ensure_ccw(as_contour_xy(contour))
    pts_f32 = pts.astype(np.float32).reshape(-1, 1, 2)

    area = max(0.0, float(cv2.contourArea(pts_f32)))
    perimeter = max(0.0, float(cv2.arcLength(pts_f32, True)))
    circularity = (4.0 * math.pi * area) / (perimeter * perimeter) if perimeter > 1e-12 else 0.0

    hull = cv2.convexHull(pts_f32)
    hull_area = float(cv2.contourArea(hull))
    solidity = min(1.0, max(0.0, area / hull_area)) if hull_area > 1e-12 else 0.0

    moments = cv2.moments(pts_f32)
    mu20 = float(moments["mu20"])
    mu02 = float(moments["mu02"])
    mu11 = float(moments["mu11"])
    common = math.hypot(mu20 - mu02, 2.0 * mu11)
    lam1 = 0.5 * (mu20 + mu02 + common)
    lam2 = max(0.0, 0.5 * (mu20 + mu02 - common))
    if lam1 > 1e-12:
        eccentricity = min(1.0, max(0.0, math.sqrt(max(0.0, 1.0 - lam2 / lam1))))
    else:
        eccentricity = 0.0

    _, width, height, _ = normalized_min_area_rect(pts)
    aspect_ratio = max(width / height, 1e-6)

    raw_hu = np.asarray(cv2.HuMoments(moments), dtype=np.float64).reshape(-1)
    log_hu: list[float] = []
    for val in raw_hu:
        fval = float(val)
        if abs(fval) > 1e-12:
            log_hu.append(-math.copysign(math.log10(abs(fval)), fval))
        else:
            log_hu.append(0.0)

    return GeometricFeatures(
        area=area,
        perimeter=perimeter,
        circularity=circularity,
        solidity=solidity,
        eccentricity=eccentricity,
        aspect_ratio=aspect_ratio,
        hu_moments=tuple(log_hu),
    )
