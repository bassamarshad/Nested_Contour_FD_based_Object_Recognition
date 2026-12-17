"""Vectorized Persoon-Fu (1977) complex Fourier descriptors."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hfor.descriptors.contour_utils import ContourLike, as_contour_xy, ensure_ccw, resample_contour


def compute_persoon_fu_spectrum(
    contour: ContourLike,
    *,
    num_points: int = 128,
) -> NDArray[np.complex128]:
    """Compute the DC-zeroed complex FFT spectrum of a uniformly resampled CCW contour."""
    if num_points < 8:
        msg = f"num_points must be >= 8, got {num_points}."
        raise ValueError(msg)

    ccw = ensure_ccw(as_contour_xy(contour))
    sampled = resample_contour(ccw, num_points=num_points)
    z = sampled[:, 0] + 1j * sampled[:, 1]
    spectrum = np.fft.fft(z).astype(np.complex128)
    spectrum[0] = 0.0 + 0.0j

    # Ensure index +1 is the dominant fundamental harmonic even for degenerate/edge cases.
    if float(np.abs(spectrum[-1])) > float(np.abs(spectrum[1])):
        sampled = sampled[::-1].copy()
        z = sampled[:, 0] + 1j * sampled[:, 1]
        spectrum = np.fft.fft(z).astype(np.complex128)
        spectrum[0] = 0.0 + 0.0j

    if float(np.abs(spectrum[1])) <= 1e-12:
        msg = "Degenerate contour with zero fundamental Persoon-Fu harmonic."
        raise ValueError(msg)
    return spectrum


def compute_persoon_fu(
    contour: ContourLike,
    *,
    harmonics: int = 10,
    num_points: int = 128,
) -> NDArray[np.float64]:
    """Compute normalized Persoon-Fu magnitude invariants retaining +k and -k harmonics.

    Returns length ``2 * harmonics - 1`` ordered as
    ``[|Z[-1]|, |Z[2]|, |Z[-2]|, ..., |Z[K]|, |Z[-K]|] / |Z[1]|``.
    """
    if harmonics < 1:
        msg = f"harmonics must be >= 1, got {harmonics}."
        raise ValueError(msg)
    if num_points <= 2 * harmonics + 2:
        msg = f"num_points ({num_points}) must exceed 2 * harmonics + 2 ({2 * harmonics + 2})."
        raise ValueError(msg)

    spectrum = compute_persoon_fu_spectrum(contour, num_points=num_points)
    fund = float(np.abs(spectrum[1]))
    mags = np.abs(spectrum) / fund

    out = np.empty(2 * harmonics - 1, dtype=np.float64)
    out[0] = float(mags[-1])
    if harmonics > 1:
        pos_idx = np.arange(2, harmonics + 1, dtype=np.int64)
        neg_idx = -pos_idx
        out[1:] = np.column_stack((mags[pos_idx], mags[neg_idx])).reshape(-1)
    return out


def persoon_fu_distance(
    desc_a: NDArray[np.float64],
    desc_b: NDArray[np.float64],
) -> float:
    """Compute Euclidean distance between two equal-length Persoon-Fu descriptor vectors."""
    a = np.asarray(desc_a, dtype=np.float64)
    b = np.asarray(desc_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        msg = f"Descriptors must be 1D arrays of equal shape, got {a.shape} and {b.shape}."
        raise ValueError(msg)
    return float(np.linalg.norm(a - b))
