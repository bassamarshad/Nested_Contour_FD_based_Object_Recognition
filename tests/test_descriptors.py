"""Unit and invariance tests for vectorized descriptors and Procrustes alignment."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from hfor.datasets import (
    AssemblyType,
    NodeBlueprint,
    ShapeDefectKind,
    ShapeKind,
    apply_shape_defect,
    get_archetype,
)
from hfor.datasets.archetypes import build_local_polygon
from hfor.descriptors import (
    DescriptorConfig,
    as_contour_xy,
    compute_descriptor_payload,
    compute_efd_dc_locus,
    compute_efd_invariants,
    compute_efd_matrix,
    compute_geometric_features,
    compute_persoon_fu,
    ensure_ccw,
    persoon_fu_distance,
    procrustes_align,
    reconstruct_from_efd,
    resample_contour,
    signed_polygon_area,
)
from hfor.schema import Point2D


def _transform_poly(
    pts: NDArray[np.float64],
    *,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    shift: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    return (pts * scale) @ rot.T + np.array(shift, dtype=np.float64)


def _sample_polygons() -> list[NDArray[np.float64]]:
    specs = [
        NodeBlueprint(
            slot_id="tri",
            class_label="tri",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, 0.0),
            radius=60.0,
            sides=3,
        ),
        NodeBlueprint(
            slot_id="pent",
            class_label="pent",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, 0.0),
            radius=70.0,
            sides=5,
        ),
        NodeBlueprint(
            slot_id="chamfer",
            class_label="chamfer",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.CHAMFERED_RECT,
            center=(0.0, 0.0),
            width=160.0,
            height=90.0,
            chamfer=18.0,
        ),
        NodeBlueprint(
            slot_id="star",
            class_label="star",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.STAR,
            center=(0.0, 0.0),
            radius=65.0,
            inner_radius=28.0,
            sides=4,
        ),
        NodeBlueprint(
            slot_id="circle",
            class_label="circle",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.CIRCLE,
            center=(0.0, 0.0),
            radius=55.0,
            sides=64,
        ),
    ]
    return [build_local_polygon(bp) for bp in specs]


def test_contour_utils_dedup_ccw_and_resampling() -> None:
    """Verify contour conversion, deduplication, CCW reversal, and arc-length resampling."""
    rect = np.array(
        [[0, 0], [0, 0], [40, 0], [40, 20], [0, 20], [0, 0]],
        dtype=np.int32,
    ).reshape(-1, 1, 2)
    xy = as_contour_xy(rect)
    assert xy.shape == (4, 2)
    assert signed_polygon_area(xy) == pytest.approx(800.0)

    cw = xy[::-1].copy()
    assert signed_polygon_area(cw) < 0.0
    ccw = ensure_ccw(cw)
    assert signed_polygon_area(ccw) > 0.0

    pt_seq = [Point2D(x=float(p[0]), y=float(p[1])) for p in xy]
    assert np.allclose(as_contour_xy(pt_seq), xy)

    resampled = resample_contour(xy, num_points=60)
    assert resampled.shape == (60, 2)
    seg_lens = np.linalg.norm(np.roll(resampled, -1, axis=0) - resampled, axis=1)
    # Total perimeter is 120; each segment should be close to 2.0 (corners cut slightly).
    assert np.mean(seg_lens) == pytest.approx(2.0, abs=0.15)

    with pytest.raises(ValueError):
        as_contour_xy(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64))
    with pytest.raises(ValueError):
        as_contour_xy(np.array([[0.0, 0.0], [1.0, 0.0], [np.nan, 2.0]], dtype=np.float64))
    with pytest.raises(ValueError):
        resample_contour(xy, num_points=2)


def test_efd_reconstruction_and_normalization() -> None:
    """Verify EFD reconstruction recovers shape and normalized matrix satisfies EFD constraints."""
    arch = get_archetype(AssemblyType.RECTANGULAR_PLATE)
    poly = build_local_polygon(arch.nodes[0]) + np.array([250.0, 240.0])

    locus = compute_efd_dc_locus(poly)
    assert locus[0] == pytest.approx(250.0, abs=1e-6)
    assert locus[1] == pytest.approx(240.0, abs=1e-6)

    raw_coeffs = compute_efd_matrix(poly, harmonics=24, normalize=False)
    assert raw_coeffs.shape == (24, 4)
    reconstructed = reconstruct_from_efd(raw_coeffs, num_points=160, locus=locus)
    res = procrustes_align(reconstructed, poly, num_points=160)
    assert res.disparity < 1e-3

    norm_coeffs = compute_efd_matrix(poly, harmonics=10, normalize=True)
    assert norm_coeffs[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert norm_coeffs[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert norm_coeffs[0, 2] == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(ValueError):
        compute_efd_matrix(poly, harmonics=0)
    with pytest.raises(ValueError):
        reconstruct_from_efd(np.zeros((4, 3), dtype=np.float64))


@pytest.mark.parametrize("poly", _sample_polygons())
def test_efd_and_persoon_fu_pose_and_winding_invariance(poly: NDArray[np.float64]) -> None:
    """Verify EFD invariants and Persoon-Fu descriptors resist pose, shift, and reversal."""
    base_efd = compute_efd_invariants(poly, harmonics=10)
    base_pf = compute_persoon_fu(poly, harmonics=10, num_points=128)
    assert base_efd.shape == (19,)
    assert base_pf.shape == (19,)
    assert persoon_fu_distance(base_pf, base_pf) == pytest.approx(0.0)

    transformed = _transform_poly(poly, angle_deg=41.5, scale=0.68, shift=(145.0, -92.0))
    shifted_start = np.roll(transformed, shift=3, axis=0)
    reversed_winding = shifted_start[::-1].copy()

    for variant in (transformed, shifted_start, reversed_winding):
        var_efd = compute_efd_invariants(variant, harmonics=10)
        var_pf = compute_persoon_fu(variant, harmonics=10, num_points=128)
        assert float(np.linalg.norm(var_efd - base_efd)) < 1e-4
        assert persoon_fu_distance(var_pf, base_pf) < 1e-2


def test_geometric_features_and_hu_invariance() -> None:
    """Verify geometric features on circles, rectangles, and Hu moment pose invariance."""
    circle_bp = NodeBlueprint(
        slot_id="c",
        class_label="c",
        parent_slot_id=None,
        depth=0,
        polarity="foreground",
        shape_kind=ShapeKind.CIRCLE,
        center=(0.0, 0.0),
        radius=50.0,
        sides=128,
    )
    circle = build_local_polygon(circle_bp)
    c_feat = compute_geometric_features(circle)
    assert c_feat.circularity == pytest.approx(1.0, abs=5e-3)
    assert c_feat.solidity == pytest.approx(1.0, abs=1e-4)
    assert c_feat.eccentricity == pytest.approx(0.0, abs=1e-3)
    assert c_feat.aspect_ratio == pytest.approx(1.0, abs=1e-3)
    assert len(c_feat.hu_moments) == 7

    rect_bp = NodeBlueprint(
        slot_id="r",
        class_label="r",
        parent_slot_id=None,
        depth=0,
        polarity="foreground",
        shape_kind=ShapeKind.RECTANGLE,
        center=(0.0, 0.0),
        width=120.0,
        height=40.0,
    )
    rect = build_local_polygon(rect_bp)
    r_feat = compute_geometric_features(rect)
    assert r_feat.aspect_ratio == pytest.approx(3.0, abs=1e-3)
    assert r_feat.solidity == pytest.approx(1.0, abs=1e-4)

    rect_moved = _transform_poly(rect, angle_deg=-33.0, scale=1.4, shift=(80.0, 120.0))
    m_feat = compute_geometric_features(rect_moved)
    assert m_feat.aspect_ratio == pytest.approx(r_feat.aspect_ratio, abs=1e-3)
    assert np.allclose(m_feat.hu_moments, r_feat.hu_moments, atol=1e-3)


def test_procrustes_align_recovers_transform_and_cyclic_shift() -> None:
    """Verify FFT-accelerated Procrustes recovers shift, rotation, and scale on asymmetric shape."""
    asymmetric = np.array(
        [
            [-40.0, -30.0],
            [50.0, -30.0],
            [50.0, -5.0],
            [0.0, -5.0],
            [0.0, 45.0],
            [-40.0, 45.0],
        ],
        dtype=np.float64,
    )
    base = resample_contour(asymmetric, num_points=64)
    transformed = _transform_poly(base, angle_deg=53.0, scale=1.35, shift=(42.0, -19.0))
    rolled = np.roll(transformed, shift=17, axis=0)

    res = procrustes_align(rolled, base, num_points=64, optimize_cyclic_shift=True)
    expected_target = resample_contour(base, num_points=64)
    assert res.disparity < 1e-5
    assert res.best_shift == 17
    assert res.scale == pytest.approx(1.0 / 1.35, abs=1e-3)
    assert res.rotation_deg == pytest.approx(-53.0, abs=0.5)
    assert np.allclose(res.aligned_source, expected_target, atol=0.1)

    transformed_raw = _transform_poly(asymmetric, angle_deg=53.0, scale=1.35, shift=(42.0, -19.0))
    res_exact = procrustes_align(transformed_raw, asymmetric, num_points=64)
    assert res_exact.disparity < 1e-12
    assert np.allclose(res_exact.aligned_source, base, atol=1e-4)

    res_no_shift = procrustes_align(transformed, base, num_points=64, optimize_cyclic_shift=False)
    assert res_no_shift.best_shift == 0
    assert res_no_shift.disparity < 1e-5

    with pytest.raises(ValueError):
        procrustes_align(base, base, num_points=4)
    with pytest.raises(ValueError):
        persoon_fu_distance(np.ones(5, dtype=np.float64), np.ones(6, dtype=np.float64))
    with pytest.raises(ValueError):
        compute_persoon_fu(base, harmonics=10, num_points=10)


@pytest.mark.parametrize("defect_kind", ["notch", "burr", "squash"])
def test_descriptors_sensitive_to_shape_defects(defect_kind: ShapeDefectKind) -> None:
    """Verify descriptors separate shape defects cleanly from pose-perturbed nominal shapes."""
    arch = get_archetype(AssemblyType.RECTANGULAR_PLATE)
    nominal = build_local_polygon(arch.nodes[6])  # key_pentagon
    nominal_moved = _transform_poly(nominal, angle_deg=44.0, scale=0.85, shift=(30.0, -25.0))
    deformed = apply_shape_defect(nominal, defect_kind=defect_kind, magnitude=0.35)

    nom_payload = compute_descriptor_payload(nominal)
    mov_payload = compute_descriptor_payload(nominal_moved)
    def_payload = compute_descriptor_payload(deformed)

    nom_vec = np.asarray(nom_payload.raw_vector, dtype=np.float64)
    mov_vec = np.asarray(mov_payload.raw_vector, dtype=np.float64)
    def_vec = np.asarray(def_payload.raw_vector, dtype=np.float64)

    pose_delta = float(np.linalg.norm(mov_vec - nom_vec))
    defect_delta = float(np.linalg.norm(def_vec - nom_vec))
    assert pose_delta < 1e-2
    assert defect_delta > pose_delta * 5.0
    assert defect_delta > 0.05

    with pytest.raises(ValidationError):
        DescriptorConfig(persoon_fu_harmonics=20, resample_points=32)
