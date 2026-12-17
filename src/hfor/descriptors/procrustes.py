"""FFT-accelerated cyclic-shift 2D Procrustes contour alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hfor.descriptors.contour_utils import ContourLike, as_contour_xy, ensure_ccw, resample_contour


@dataclass(frozen=True)
class ProcrustesResult:
    """Result of similarity Procrustes alignment from source contour to target contour."""

    aligned_source: NDArray[np.float64]
    disparity: float
    scale: float
    rotation_deg: float
    translation: tuple[float, float]
    best_shift: int


def procrustes_align(
    source: ContourLike,
    target: ContourLike,
    *,
    num_points: int = 64,
    optimize_cyclic_shift: bool = True,
) -> ProcrustesResult:
    """Align ``source`` onto ``target`` via optimal cyclic shift, rotation, scale, and shift."""
    if num_points < 8:
        msg = f"num_points must be >= 8, got {num_points}."
        raise ValueError(msg)

    src_ccw = ensure_ccw(as_contour_xy(source))
    tgt_ccw = ensure_ccw(as_contour_xy(target))
    src = resample_contour(src_ccw, num_points=num_points)
    tgt = resample_contour(tgt_ccw, num_points=num_points)

    src_c = np.mean(src, axis=0)
    tgt_c = np.mean(tgt, axis=0)
    src_0 = src - src_c
    tgt_0 = tgt - tgt_c

    norm_s = float(np.linalg.norm(src_0))
    norm_t = float(np.linalg.norm(tgt_0))
    if norm_s <= 1e-12 or norm_t <= 1e-12:
        msg = "Cannot run Procrustes alignment on a zero-variance contour."
        raise ValueError(msg)

    s_vec = (src_0[:, 0] + 1j * src_0[:, 1]) / norm_s
    t_vec = (tgt_0[:, 0] + 1j * tgt_0[:, 1]) / norm_t

    if optimize_cyclic_shift:
        # corr[k] = sum_j conj(s[(j + k) % N]) * t[j]
        corr = np.conj(np.fft.ifft(np.conj(np.fft.fft(t_vec)) * np.fft.fft(s_vec)))
        best_shift = int(np.argmax(np.abs(corr)))
        best_c = complex(corr[best_shift])
    else:
        best_shift = 0
        best_c = complex(np.vdot(s_vec, t_vec))

    rho = min(1.0, max(0.0, abs(best_c)))
    theta_rad = math.atan2(best_c.imag, best_c.real)
    rotation_deg = ((math.degrees(theta_rad) + 180.0) % 360.0) - 180.0
    scale = (norm_t / norm_s) * rho
    disparity = max(0.0, 1.0 - rho * rho)

    rolled = np.roll(src_0, -best_shift, axis=0)
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    aligned = (rolled @ rot_mat.T) * scale + tgt_c

    tx = float(tgt_c[0] - scale * (cos_t * float(src_c[0]) - sin_t * float(src_c[1])))
    ty = float(tgt_c[1] - scale * (sin_t * float(src_c[0]) + cos_t * float(src_c[1])))

    return ProcrustesResult(
        aligned_source=np.ascontiguousarray(aligned, dtype=np.float64),
        disparity=disparity,
        scale=scale,
        rotation_deg=rotation_deg,
        translation=(tx, ty),
        best_shift=best_shift,
    )
