"""Vectorized Kuhl & Giardina (1982) Elliptic Fourier Descriptors and invariants."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from hfor.descriptors.contour_utils import ContourLike, as_contour_xy, ensure_ccw


def _contour_segments(
    contour: ContourLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return valid non-zero contour segments ``(pts, dxy, dt, t_end)``."""
    pts = ensure_ccw(as_contour_xy(contour))
    dxy = np.roll(pts, -1, axis=0) - pts
    dt = np.hypot(dxy[:, 0], dxy[:, 1])
    mask = dt > 1e-12
    if not np.any(mask):
        msg = "Contour has zero perimeter."
        raise ValueError(msg)
    pts_valid = pts[mask]
    dxy_valid = dxy[mask]
    dt_valid = dt[mask]
    t_end = np.cumsum(dt_valid)
    return pts_valid, dxy_valid, dt_valid, t_end


def compute_efd_dc_locus(contour: ContourLike) -> tuple[float, float]:
    """Compute the arc-length-weighted DC centroid locus ``(a0, c0)``."""
    pts, dxy, dt, t_end = _contour_segments(contour)
    total_len = float(t_end[-1])
    t_start = np.concatenate((np.array([0.0], dtype=np.float64), t_end[:-1]))

    dx = dxy[:, 0]
    dy = dxy[:, 1]
    xi = pts[:, 0] - (dx / dt) * t_start
    delta = pts[:, 1] - (dy / dt) * t_start

    dt_sq_diff = 0.5 * (t_end * t_end - t_start * t_start)
    a0 = float(np.sum((dx / dt) * dt_sq_diff + xi * dt) / total_len)
    c0 = float(np.sum((dy / dt) * dt_sq_diff + delta * dt) / total_len)
    return (a0, c0)


def compute_efd_matrix(
    contour: ContourLike,
    *,
    harmonics: int = 10,
    normalize: bool = True,
) -> NDArray[np.float64]:
    """Compute vectorized Kuhl & Giardina (1982) EFD matrix of shape ``(harmonics, 4)``."""
    if harmonics < 1:
        msg = f"harmonics must be >= 1, got {harmonics}."
        raise ValueError(msg)

    _, dxy, dt, t_end = _contour_segments(contour)
    total_len = float(t_end[-1])
    t_start = np.concatenate((np.array([0.0], dtype=np.float64), t_end[:-1]))

    n_orders = np.arange(1, harmonics + 1, dtype=np.float64)[:, None]
    phase_end = (2.0 * math.pi / total_len) * n_orders * t_end[None, :]
    phase_start = (2.0 * math.pi / total_len) * n_orders * t_start[None, :]
    dcos = np.cos(phase_end) - np.cos(phase_start)
    dsin = np.sin(phase_end) - np.sin(phase_start)

    scale_n = total_len / (2.0 * (math.pi**2) * (n_orders[:, 0] ** 2))
    vx = dxy[:, 0] / dt
    vy = dxy[:, 1] / dt

    a = scale_n * (dcos @ vx)
    b = scale_n * (dsin @ vx)
    c = scale_n * (dcos @ vy)
    d = scale_n * (dsin @ vy)
    coeffs = np.column_stack((a, b, c, d)).astype(np.float64)

    if not normalize:
        return coeffs

    # Kuhl & Giardina normalization: starting point theta_1, orientation psi_1, and scale E.
    a1, b1, c1, d1 = float(a[0]), float(b[0]), float(c[0]), float(d[0])
    theta1 = 0.5 * math.atan2(
        2.0 * (a1 * b1 + c1 * d1),
        (a1 * a1 + c1 * c1) - (b1 * b1 + d1 * d1),
    )

    cos_t1 = math.cos(theta1)
    sin_t1 = math.sin(theta1)
    a_star1 = a1 * cos_t1 + b1 * sin_t1
    c_star1 = c1 * cos_t1 + d1 * sin_t1
    psi1 = math.atan2(c_star1, a_star1)
    semi_major = math.hypot(a_star1, c_star1)
    if semi_major <= 1e-12:
        msg = "Degenerate contour with zero first-harmonic semi-major axis."
        raise ValueError(msg)

    cos_p = math.cos(psi1)
    sin_p = math.sin(psi1)
    rot_psi = np.array([[cos_p, sin_p], [-sin_p, cos_p]], dtype=np.float64)

    orders = np.arange(1, harmonics + 1, dtype=np.float64)
    cos_nt = np.cos(orders * theta1)
    sin_nt = np.sin(orders * theta1)

    # Reshape (H, 4) -> (H, 2, 2) where [[a_n, b_n], [c_n, d_n]].
    mats = coeffs.reshape(harmonics, 2, 2)
    rot_theta = np.empty((harmonics, 2, 2), dtype=np.float64)
    rot_theta[:, 0, 0] = cos_nt
    rot_theta[:, 0, 1] = -sin_nt
    rot_theta[:, 1, 0] = sin_nt
    rot_theta[:, 1, 1] = cos_nt

    normalized = (rot_psi @ mats @ rot_theta) / semi_major
    return np.ascontiguousarray(normalized.reshape(harmonics, 4), dtype=np.float64)


def compute_efd_invariants(contour: ContourLike, *, harmonics: int = 10) -> NDArray[np.float64]:
    """Compute pose- and starting-point-invariant harmonic singular-value descriptors.

    Uses the 2x2 harmonic matrix singular values ``(major, signed_minor)`` normalized by
    the fundamental semi-major axis ``sigma_{1,1}``, avoiding phase degeneracy of
    ``theta_1`` on circles and regular polygons. Returns length ``2 * harmonics - 1``.
    """
    coeffs = compute_efd_matrix(contour, harmonics=harmonics, normalize=False)
    mats = coeffs.reshape(harmonics, 2, 2)
    sv = np.linalg.svd(mats, compute_uv=False)
    scale = float(sv[0, 0])
    if scale <= 1e-12:
        msg = "Degenerate contour with zero fundamental EFD singular value."
        raise ValueError(msg)

    dets = coeffs[:, 0] * coeffs[:, 3] - coeffs[:, 1] * coeffs[:, 2]
    signs = np.where(dets < 0.0, -1.0, 1.0)
    major = sv[:, 0] / scale
    signed_minor = (sv[:, 1] * signs) / scale

    out = np.empty(2 * harmonics - 1, dtype=np.float64)
    out[0] = float(signed_minor[0])
    if harmonics > 1:
        interleaved = np.column_stack((major[1:], signed_minor[1:])).reshape(-1)
        out[1:] = interleaved
    return out


def reconstruct_from_efd(
    coeffs: NDArray[np.float64],
    *,
    num_points: int = 128,
    locus: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    """Reconstruct a ``(num_points, 2)`` closed contour from an ``(H, 4)`` EFD matrix."""
    arr = np.asarray(coeffs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] < 1:
        msg = f"coeffs must have shape (H, 4) with H >= 1, got {arr.shape}."
        raise ValueError(msg)
    if num_points < 3:
        msg = f"num_points must be >= 3, got {num_points}."
        raise ValueError(msg)

    harmonics = arr.shape[0]
    t = np.linspace(0.0, 2.0 * math.pi, num=num_points, endpoint=False, dtype=np.float64)
    n = np.arange(1, harmonics + 1, dtype=np.float64)[:, None]
    phases = n * t[None, :]
    cos_p = np.cos(phases)
    sin_p = np.sin(phases)

    x = locus[0] + (arr[:, 0] @ cos_p) + (arr[:, 1] @ sin_p)
    y = locus[1] + (arr[:, 2] @ cos_p) + (arr[:, 3] @ sin_p)
    return np.column_stack((x, y)).astype(np.float64)
