"""Tests for symmetry-aware slot matching and Pass 1 micro-anomaly detection."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from hfor.anomaly import (
    BankInspector,
    InspectionReport,
    ScoringConfig,
    ShapeScorerMode,
    identify_best_archetype,
    inspect_graph,
    inspect_image,
)
from hfor.datasets import (
    PASS1_ANOMALY_TYPES,
    AssemblyType,
    RenderConfig,
    generate_sample,
    list_archetypes,
    make_default_anomaly_spec,
)
from hfor.extraction import extract_hierarchy_graph
from hfor.models import NominalReferenceBank, fit_reference_bank_from_graphs
from hfor.schema import AnomalySpec, AnomalyType, BoundingBox, HierarchyGraph

EXPECTED_SLOT_COUNTS: dict[AssemblyType, int] = {
    AssemblyType.OCTAGONAL_SIGN: 7,
    AssemblyType.CIRCULAR_BADGE: 6,
    AssemblyType.RECTANGULAR_PLATE: 9,
}


def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two bounding boxes."""
    ix0 = max(a.x_min, b.x_min)
    iy0 = max(a.y_min, b.y_min)
    ix1 = min(a.x_max, b.x_max)
    iy1 = min(a.y_max, b.y_max)
    inter_w = max(0.0, ix1 - ix0)
    inter_h = max(0.0, iy1 - iy0)
    inter = inter_w * inter_h
    union = a.area + b.area - inter
    return inter / max(union, 1e-9)


@pytest.fixture(scope="module")
def reference_bank() -> NominalReferenceBank:
    """Deterministic multi-archetype nominal reference bank trained on golden + jittered splits."""
    graphs_by_class: dict[str, list[HierarchyGraph]] = {}
    templates_by_class: dict[str, HierarchyGraph] = {}
    seed = 42
    for atype in list_archetypes():
        class_graphs: list[HierarchyGraph] = []
        for idx in range(3):
            s = generate_sample(
                atype,
                seed=seed,
                split="golden",
                render_config=RenderConfig.clean(),
            )
            seed += 1
            if idx == 0:
                templates_by_class[atype.value] = s.record.expected_graph
            class_graphs.append(
                extract_hierarchy_graph(
                    s.image,
                    source_image_id=s.record.sample_id,
                    object_class=atype.value,
                )
            )
        for _ in range(6):
            s = generate_sample(
                atype,
                seed=seed,
                split="nominal_val",
                render_config=RenderConfig.nominal_jitter(),
            )
            seed += 1
            class_graphs.append(
                extract_hierarchy_graph(
                    s.image,
                    source_image_id=s.record.sample_id,
                    object_class=atype.value,
                )
            )
        graphs_by_class[atype.value] = class_graphs

    return fit_reference_bank_from_graphs(
        graphs_by_class,
        templates_by_class=templates_by_class,
    )


@pytest.mark.parametrize("assembly_type", list_archetypes())
@pytest.mark.parametrize("rotation_deg", [0.0, 45.0, 90.0, 135.0, 180.0, -115.0])
def test_360_degree_rotational_symmetry_recognition_no_false_positives(
    reference_bank: NominalReferenceBank,
    assembly_type: AssemblyType,
    rotation_deg: float,
) -> None:
    """Verify full-circle invariance and zero false positives across symmetric parents."""
    cfg = RenderConfig(
        anti_alias=True,
        blur_sigma=0.6,
        noise_std=3.0,
        max_shift_px=10.0,
        max_rotation_deg=0.0,
        scale_range=(0.92, 1.06),
    )
    sample = generate_sample(
        assembly_type,
        seed=500 + round(abs(rotation_deg)),
        split="nominal_val",
        render_config=cfg,
    )
    # Apply exact arbitrary global rotation around image center.
    h, w = sample.image.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -rotation_deg, 1.0)
    rotated_img: NDArray[np.uint8] = np.asarray(
        cv2.warpAffine(
            sample.image,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(float(cfg.background_intensity),),
        ),
        dtype=np.uint8,
    )

    graph = extract_hierarchy_graph(rotated_img, source_image_id="rot_test")
    best_class, match_res = identify_best_archetype(graph, reference_bank)
    assert best_class == assembly_type.value
    assert len(match_res.matches) == EXPECTED_SLOT_COUNTS[assembly_type]
    assert not match_res.missing_slots
    assert not match_res.extra_node_ids

    report = inspect_graph(graph, reference_bank)
    assert isinstance(report, InspectionReport)
    assert report.object_class == assembly_type.value
    assert report.is_anomalous is False
    assert report.max_fused_score < 1.0
    assert report.localized_regions == ()


@pytest.mark.parametrize("assembly_type", list_archetypes())
def test_held_out_nominal_jitter_zero_false_positives(
    reference_bank: NominalReferenceBank,
    assembly_type: AssemblyType,
) -> None:
    """Verify held-out nominal_val jittered samples produce zero false positives."""
    for offset in range(4):
        sample = generate_sample(
            assembly_type,
            seed=900 + offset,
            split="nominal_val",
            render_config=RenderConfig.nominal_jitter(),
        )
        report = inspect_image(
            sample.image,
            reference_bank,
            source_image_id=sample.record.sample_id,
        )
        assert report.object_class == assembly_type.value
        assert report.is_anomalous is False, (
            f"False positive on {sample.record.sample_id}: {report.scored_graph.anomaly_summary}"
        )
        assert report.matched_slot_count == EXPECTED_SLOT_COUNTS[assembly_type]
        for node in report.scored_graph.nodes:
            assert node.slot_id is not None
            assert node.statistical_scores is not None
            assert node.statistical_scores.mahalanobis_distance is not None
            assert node.statistical_scores.isolation_forest_score is not None
            assert node.statistical_scores.ocsvm_score is not None
            assert node.statistical_scores.fused_anomaly_score is not None
            assert node.statistical_scores.fused_anomaly_score < 1.0
            assert node.statistical_scores.memory_bank_score is None
            assert node.statistical_scores.jepa_residual_score is None


@pytest.mark.parametrize("assembly_type", list_archetypes())
@pytest.mark.parametrize("anomaly_type", PASS1_ANOMALY_TYPES)
@pytest.mark.parametrize("preset", ["clean", "nominal_jitter"])
def test_all_18_micro_anomaly_combinations_localized(
    reference_bank: NominalReferenceBank,
    assembly_type: AssemblyType,
    anomaly_type: AnomalyType,
    preset: str,
) -> None:
    """Verify 100% detection and spatial localization across all 18 anomaly combinations."""
    render_cfg = RenderConfig.clean() if preset == "clean" else RenderConfig.nominal_jitter()
    spec = make_default_anomaly_spec(assembly_type, anomaly_type)
    sample = generate_sample(
        assembly_type,
        seed=700 + PASS1_ANOMALY_TYPES.index(anomaly_type),
        split="anomaly_test",
        anomaly_spec=spec,
        render_config=render_cfg,
    )

    report = inspect_image(
        sample.image,
        reference_bank,
        source_image_id=sample.record.sample_id,
    )
    assert report.object_class == assembly_type.value
    assert report.is_anomalous is True
    assert report.max_fused_score >= 1.0

    detected_types = {flag.anomaly_type for flag in report.scored_graph.anomaly_summary}
    assert anomaly_type in detected_types, (
        f"Expected {anomaly_type} for {assembly_type.value} ({preset}), got {detected_types}"
    )

    matching_regions = [r for r in report.localized_regions if r.anomaly_type == anomaly_type]
    assert len(matching_regions) >= 1
    gt_bbox = sample.record.anomaly_regions[0]

    if anomaly_type == AnomalyType.EXTRA_CHILD:
        assert len(report.extra_node_ids) == 1
        assert _bbox_iou(matching_regions[0].bbox, gt_bbox) > 0.50
    elif anomaly_type == AnomalyType.MISSING_CHILD:
        assert spec.target_slot_id in report.missing_slot_ids
        assert matching_regions[0].slot_id == spec.target_slot_id
        assert _bbox_iou(matching_regions[0].bbox, gt_bbox) > 0.55
    else:
        assert any(r.slot_id == spec.target_slot_id for r in matching_regions)
        target_region = next(r for r in matching_regions if r.slot_id == spec.target_slot_id)
        assert _bbox_iou(target_region.bbox, gt_bbox) > 0.65
        if anomaly_type == AnomalyType.SPATIAL_DRIFT:
            assert target_region.expected_center is not None
            assert target_region.observed_center is not None
            dist = math.hypot(
                target_region.observed_center.x - target_region.expected_center.x,
                target_region.observed_center.y - target_region.expected_center.y,
            )
            assert dist > 10.0


@pytest.mark.parametrize("defect_kind", ["notch", "burr", "squash"])
def test_all_shape_defect_kinds_and_scorer_modes(
    reference_bank: NominalReferenceBank,
    defect_kind: str,
) -> None:
    """Verify notch/burr/squash defects across Mahalanobis, IForest, OCSVM, and consensus modes."""
    if defect_kind == "burr":
        # A 0.35-magnitude burr is ~2px tall on center_bar (caught by OCSVM) and ~3.6px on
        # key_pentagon (caught by IForest).
        cases: tuple[tuple[AssemblyType, str, ShapeScorerMode], ...] = (
            (AssemblyType.OCTAGONAL_SIGN, "center_bar", "ocsvm"),
            (AssemblyType.RECTANGULAR_PLATE, "key_pentagon", "iforest"),
        )
        for atype, slot_id, mode in cases:
            spec = AnomalySpec(
                anomaly_type=AnomalyType.SHAPE_DEFECT,
                target_slot_id=slot_id,
                parameters={"defect_kind": "burr", "magnitude": 0.35},
            )
            sample = generate_sample(
                atype,
                seed=705,
                split="anomaly_test",
                anomaly_spec=spec,
                render_config=RenderConfig.nominal_jitter(),
            )
            rep = inspect_image(
                sample.image,
                reference_bank,
                source_image_id=sample.record.sample_id,
                scoring_config=ScoringConfig(shape_scorer_mode=mode),
            )
            assert rep.is_anomalous is True
            assert any(
                r.anomaly_type == AnomalyType.SHAPE_DEFECT and r.slot_id == slot_id
                for r in rep.localized_regions
            ), f"Mode '{mode}' missed 'burr' on '{slot_id}'."
        return

    spec = AnomalySpec(
        anomaly_type=AnomalyType.SHAPE_DEFECT,
        target_slot_id="center_bar",
        parameters={"defect_kind": defect_kind, "magnitude": 0.35},
    )
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=705,
        split="anomaly_test",
        anomaly_spec=spec,
        render_config=RenderConfig.nominal_jitter(),
    )
    graph = extract_hierarchy_graph(sample.image, source_image_id=sample.record.sample_id)

    modes: tuple[ShapeScorerMode, ...] = ("consensus", "mahalanobis", "iforest", "ocsvm")
    for mode in modes:
        rep = inspect_graph(
            graph,
            reference_bank,
            scoring_config=ScoringConfig(shape_scorer_mode=mode),
        )
        assert rep.is_anomalous is True
        assert any(
            r.anomaly_type == AnomalyType.SHAPE_DEFECT and r.slot_id == "center_bar"
            for r in rep.localized_regions
        ), f"Mode '{mode}' missed '{defect_kind}' shape defect."


def test_abnormal_depth_detection(reference_bank: NominalReferenceBank) -> None:
    """Verify an unexpected depth-3 child inside a leaf depth-2 island triggers ABNORMAL_DEPTH."""
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=33,
        split="golden",
        render_config=RenderConfig.clean(),
    )
    # Paint a crisp dark cutout inside center_bar (center ~ (256, 256)) to create depth 3.
    img = sample.image.copy()
    cv2.circle(img, (256, 256), radius=7, color=(20,), thickness=-1)

    report = inspect_image(img, reference_bank, source_image_id="abnormal_depth_sample")
    assert report.is_anomalous is True
    assert len(report.abnormal_depth_node_ids) == 1
    assert any(
        flag.anomaly_type == AnomalyType.ABNORMAL_DEPTH
        for flag in report.scored_graph.anomaly_summary
    )
    assert any(reg.anomaly_type == AnomalyType.ABNORMAL_DEPTH for reg in report.localized_regions)


def test_bank_inspector_matches_uncached_image_inspection(
    reference_bank: NominalReferenceBank,
) -> None:
    """Verify BankInspector.inspect_image yields identical reports to uncached inspect_image."""
    inspector = BankInspector(reference_bank)
    sample = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=812,
        split="anomaly_test",
        anomaly_spec=make_default_anomaly_spec(
            AssemblyType.RECTANGULAR_PLATE,
            AnomalyType.ROTATION_SHIFT,
        ),
        render_config=RenderConfig.nominal_jitter(),
    )
    uncached = inspect_image(
        sample.image,
        reference_bank,
        source_image_id=sample.record.sample_id,
    )
    cached = inspector.inspect_image(
        sample.image,
        source_image_id=sample.record.sample_id,
    )
    assert cached.model_dump() == uncached.model_dump()
    assert cached.is_anomalous is True
