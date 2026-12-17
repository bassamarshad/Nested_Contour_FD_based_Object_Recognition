"""Contour array conversion, winding normalization, and uniform resampling utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from hfor.schema.graph import Point2D

ContourLike: TypeAlias = (
    NDArray[np.float64] | NDArray[np.float32] | NDArray[np.int32] | Sequence[Point2D]
)


def as_contour_xy(contour: ContourLike) -> NDArray[np.float64]:
    """Convert an OpenCV contour, (N, 2) array, or Point2D sequence to (N, 2) float64."""
    if isinstance(contour, np.ndarray):
        arr = np.asarray(contour, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[1] == 1 and arr.shape[2] == 2:
            arr = arr[:, 0, :]
        elif arr.ndim != 2 or arr.shape[1] != 2:
            msg = f"Expected contour array of shape (N, 2) or (N, 1, 2), got {arr.shape}."
            raise ValueError(msg)
    else:
        pts_list = [(float(pt.x), float(pt.y)) for pt in contour]
        arr = np.asarray(pts_list, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            msg = "Expected non-empty sequence of Point2D items."
            raise ValueError(msg)

    if arr.shape[0] < 3:
        msg = f"Contour must contain at least 3 vertices, got {arr.shape[0]}."
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "Contour contains non-finite coordinates."
        raise ValueError(msg)

    # Remove consecutive duplicate vertices (and wrap-around duplicate if closed).
    diffs = np.linalg.norm(np.diff(arr, axis=0, prepend=arr[-1:]), axis=1)
    deduped = arr[diffs > 1e-12]
    if deduped.shape[0] < 3:
        msg = f"Contour has < 3 distinct vertices after deduplication ({deduped.shape[0]})."
        raise ValueError(msg)
    return np.ascontiguousarray(deduped, dtype=np.float64)


def signed_polygon_area(points: NDArray[np.float64]) -> float:
    """Compute signed area via the shoelace formula (positive for CCW in standard XY)."""
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ensure_ccw(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a copy of ``points`` ordered so ``signed_polygon_area >= 0``."""
    if signed_polygon_area(points) < 0.0:
        return np.ascontiguousarray(points[::-1], dtype=np.float64)
    return np.ascontiguousarray(points, dtype=np.float64)


def resample_contour(contour: ContourLike, num_points: int = 128) -> NDArray[np.float64]:
    """Resample a closed contour uniformly by arc length into ``num_points`` vertices."""
    if num_points < 3:
        msg = f"num_points must be >= 3, got {num_points}."
        raise ValueError(msg)

    pts = as_contour_xy(contour)
    closed = np.vstack((pts, pts[0:1]))
    seg_dx = np.diff(closed[:, 0])
    seg_dy = np.diff(closed[:, 1])
    seg_len = np.hypot(seg_dx, seg_dy)
    cum = np.concatenate((np.array([0.0], dtype=np.float64), np.cumsum(seg_len)))
    total_len = float(cum[-1])
    if total_len <= 1e-12:
        msg = "Contour has zero total arc length and cannot be resampled."
        raise ValueError(msg)

    targets = np.linspace(0.0, total_len, num=num_points, endpoint=False, dtype=np.float64)
    rx = np.interp(targets, cum, closed[:, 0])
    ry = np.interp(targets, cum, closed[:, 1])
    return np.column_stack((rx, ry)).astype(np.float64)
