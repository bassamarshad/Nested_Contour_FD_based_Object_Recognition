"""Feature vector assembly and symmetry-aware Procrustes geometry helpers."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from hfor.descriptors.contour_utils import (
    ContourLike,
    as_contour_xy,
    ensure_ccw,
    resample_contour,
)
from hfor.descriptors.payload import DescriptorConfig, compute_descriptor_payload
from hfor.extraction.canonicalize import normalize_angle_deg
from hfor.schema.graph import HierarchyNode


class ShapeFeatureConfig(BaseModel):
    """Configuration for extracting fixed-length shape feature vectors from nodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    include_efd: bool = True
    include_persoon_fu: bool = True
    include_geometric_scalars: bool = True
    include_hu_moments: bool = False


def extract_shape_feature_vector(
    node: HierarchyNode,
    config: ShapeFeatureConfig | None = None,
    *,
    descriptor_config: DescriptorConfig | None = None,
) -> NDArray[np.float64]:
    """Extract a smooth, pose-invariant 1D ``float64`` shape vector for ``node``.

    Defaults to the 42-D smooth descriptor (EFD invariants + Persoon-Fu magnitudes +
    circularity/solidity/eccentricity/aspect_ratio), excluding discontinuous higher-order
    log-Hu moments unless ``include_hu_moments=True``.
    """
    cfg = config if config is not None else ShapeFeatureConfig()
    payload = node.descriptor_vector
    if (
        not payload.efd_coefficients
        and not payload.persoon_fu
        and payload.geometric_moments is None
        and not payload.raw_vector
    ):
        payload = compute_descriptor_payload(node.contour_points, config=descriptor_config)

    parts: list[float] = []
    if cfg.include_efd:
        if not payload.efd_coefficients:
            msg = f"Node '{node.node_id}' is missing efd_coefficients."
            raise ValueError(msg)
        parts.extend(payload.efd_coefficients)

    if cfg.include_persoon_fu:
        if not payload.persoon_fu:
            msg = f"Node '{node.node_id}' is missing persoon_fu descriptors."
            raise ValueError(msg)
        parts.extend(payload.persoon_fu)

    if cfg.include_geometric_scalars or cfg.include_hu_moments:
        geom = payload.geometric_moments
        if geom is None:
            msg = f"Node '{node.node_id}' is missing geometric_moments."
            raise ValueError(msg)
        if cfg.include_geometric_scalars:
            parts.extend((geom.circularity, geom.solidity, geom.eccentricity, geom.aspect_ratio))
        if cfg.include_hu_moments:
            parts.extend(geom.hu_moments)

    if not parts:
        msg = "ShapeFeatureConfig selected zero features."
        raise ValueError(msg)

    vec = np.asarray(parts, dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        msg = f"Node '{node.node_id}' produced non-finite shape features."
        raise ValueError(msg)
    return vec


def feature_sigma_floor(
    feature_dim: int,
    config: ShapeFeatureConfig | None = None,
    *,
    base_floor: float = 0.015,
    geom_floors: tuple[float, float, float, float] = (0.04, 0.025, 0.06, 0.06),
    hu_floor: float = 1.0,
) -> NDArray[np.float64]:
    """Return per-feature minimum standard deviation floor of length ``feature_dim``."""
    if feature_dim <= 0:
        msg = f"feature_dim must be positive, got {feature_dim}."
        raise ValueError(msg)
    if base_floor <= 0.0 or hu_floor <= 0.0 or any(v <= 0.0 for v in geom_floors):
        msg = "Sigma floors must be strictly positive."
        raise ValueError(msg)

    cfg = config if config is not None else ShapeFeatureConfig()
    floors = np.full(feature_dim, base_floor, dtype=np.float64)
    end_idx = feature_dim
    if cfg.include_hu_moments and end_idx >= 7:
        floors[end_idx - 7 : end_idx] = hu_floor
        end_idx -= 7
    if cfg.include_geometric_scalars and end_idx >= 4:
        floors[end_idx - 4 : end_idx] = np.asarray(geom_floors, dtype=np.float64)
    return floors


def rotate_points_xy(points: NDArray[np.float64], angle_deg: float) -> NDArray[np.float64]:
    """Rotate ``(N, 2)`` points counter-clockwise in XY by ``angle_deg`` degrees."""
    if abs(angle_deg) < 1e-12:
        return points.copy()
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    return np.ascontiguousarray(points @ rot.T, dtype=np.float64)


def compute_node_area(node: HierarchyNode) -> float:
    """Return positive contour area for ``node`` from geometric features or shoelace area."""
    geom = node.descriptor_vector.geometric_moments
    if geom is not None and geom.area > 0.0:
        return float(geom.area)
    pts = np.asarray([(pt.x, pt.y) for pt in node.contour_points], dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return max(area, 1e-6)


def canonicalize_contour_in_frame(
    contour: ContourLike,
    *,
    root_angle_deg: float,
    root_scale: float,
    num_points: int = 64,
) -> NDArray[np.float64]:
    """Center, unrotate by ``root_angle_deg``, scale by ``1 / root_scale``, and resample CCW."""
    if root_scale <= 1e-9:
        msg = f"root_scale must be positive, got {root_scale}."
        raise ValueError(msg)
    pts = as_contour_xy(contour)
    centered = pts - np.mean(pts, axis=0)
    unrotated = rotate_points_xy(centered, -root_angle_deg) / root_scale
    ccw = ensure_ccw(unrotated)
    return resample_contour(ccw, num_points=num_points)


def compute_symmetry_aware_procrustes_metrics(
    observed_contour: ContourLike,
    canonical_contour: ContourLike,
    *,
    root_angle_deg: float,
    num_points: int = 64,
    isotropic_energy_threshold: float = 0.002,
    nc_peak_tolerance: float = 0.20,
) -> tuple[float, float, float, float, bool]:
    """Measure symmetry-aware rotation and rotation-free Procrustes disparity.

    Returns ``(signed_rot_deg, abs_rot_deg, rot_nc_gain, rot_free_disparity, is_isotropic)``:
    - ``signed_rot_deg`` / ``abs_rot_deg``: minimal observed rotation delta over near-optimal
      non-circular harmonic correlation peaks, naturally collapsing n-fold rotational symmetries.
    - ``rot_nc_gain``: correlation improvement in non-circular harmonics relative to 0 deg.
    - ``rot_free_disparity``: optimal similarity Procrustes disparity in ``[0, 1]``.
    - ``is_isotropic``: True when the prototype shape lacks meaningful non-circular harmonics.
    """
    obs_pts = as_contour_xy(observed_contour)
    obs_centered = obs_pts - np.mean(obs_pts, axis=0)
    obs_in_root = rotate_points_xy(obs_centered, -root_angle_deg)
    src = resample_contour(ensure_ccw(obs_in_root), num_points=num_points)
    tgt = resample_contour(ensure_ccw(as_contour_xy(canonical_contour)), num_points=num_points)

    src_0 = src - np.mean(src, axis=0)
    tgt_0 = tgt - np.mean(tgt, axis=0)
    norm_s = float(np.linalg.norm(src_0))
    norm_t = float(np.linalg.norm(tgt_0))
    if norm_s <= 1e-12 or norm_t <= 1e-12:
        return (0.0, 0.0, 0.0, 0.0, True)

    s_vec = (src_0[:, 0] + 1j * src_0[:, 1]) / norm_s
    t_vec = (tgt_0[:, 0] + 1j * tgt_0[:, 1]) / norm_t

    s_fft = np.fft.fft(s_vec)
    t_fft = np.fft.fft(t_vec)
    if float(np.abs(s_fft[-1])) > float(np.abs(s_fft[1])):
        src_0 = src_0[::-1].copy()
        s_vec = (src_0[:, 0] + 1j * src_0[:, 1]) / norm_s
        s_fft = np.fft.fft(s_vec)
    if float(np.abs(t_fft[-1])) > float(np.abs(t_fft[1])):
        tgt_0 = tgt_0[::-1].copy()
        t_vec = (tgt_0[:, 0] + 1j * tgt_0[:, 1]) / norm_t
        t_fft = np.fft.fft(t_vec)

    t_no_dc = t_fft.copy()
    t_no_dc[0] = 0.0 + 0.0j
    total_energy = float(np.sum(np.abs(t_no_dc) ** 2))
    fund_energy = float(np.abs(t_no_dc[1]) ** 2)
    noncirc_energy_ratio = max(0.0, 1.0 - fund_energy / max(total_energy, 1e-12))

    # corr[k] = sum_j t[j] * conj(s[(j + k) % N])
    corr = np.conj(np.fft.ifft(np.conj(t_fft) * s_fft))
    rho_max = min(1.0, max(0.0, float(np.max(np.abs(corr)))))
    rot_free_disparity = max(0.0, 1.0 - rho_max * rho_max)

    is_isotropic = noncirc_energy_ratio < isotropic_energy_threshold
    if is_isotropic:
        return (0.0, 0.0, 0.0, rot_free_disparity, True)

    s_nc_fft = s_fft.copy()
    t_nc_fft = t_fft.copy()
    s_nc_fft[0] = 0.0 + 0.0j
    s_nc_fft[1] = 0.0 + 0.0j
    t_nc_fft[0] = 0.0 + 0.0j
    t_nc_fft[1] = 0.0 + 0.0j

    s_nc = np.fft.ifft(s_nc_fft)
    t_nc = np.fft.ifft(t_nc_fft)
    norm_s_nc = float(np.linalg.norm(s_nc))
    norm_t_nc = float(np.linalg.norm(t_nc))
    if norm_s_nc <= 1e-9 or norm_t_nc <= 1e-9:
        return (0.0, 0.0, 0.0, rot_free_disparity, True)

    s_nc_unit = s_nc / norm_s_nc
    t_nc_unit = t_nc / norm_t_nc
    corr_nc = np.conj(np.fft.ifft(np.conj(np.fft.fft(t_nc_unit)) * np.fft.fft(s_nc_unit)))

    theta_k = np.angle(corr)
    q_nc = np.real(np.exp(-1j * theta_k) * corr_nc)
    q_max = float(np.max(q_nc))

    obs_rot_angles = np.array(
        [normalize_angle_deg(-math.degrees(float(ang))) for ang in theta_k],
        dtype=np.float64,
    )
    candidate_mask = q_nc >= (q_max - nc_peak_tolerance)
    candidate_angles = obs_rot_angles[candidate_mask]
    if candidate_angles.size == 0:
        best_idx = int(np.argmax(q_nc))
        signed_rot = float(obs_rot_angles[best_idx])
    else:
        best_sub_idx = int(np.argmin(np.abs(candidate_angles)))
        signed_rot = float(candidate_angles[best_sub_idx])

    zero_idx = int(np.argmin(np.abs(obs_rot_angles)))
    rot_nc_gain = max(0.0, q_max - float(q_nc[zero_idx]))
    return (signed_rot, abs(signed_rot), rot_nc_gain, rot_free_disparity, False)
