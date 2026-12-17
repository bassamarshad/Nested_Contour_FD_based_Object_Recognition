"""Tests for Phase 4 cached inspection, multi-object scenes, and benchmark suite."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from hfor.anomaly import BankInspector, compile_bank_scorers, inspect_graph, inspect_scene
from hfor.benchmark import (
    SyntheticBenchmarkConfig,
    build_default_synthetic_bank,
    compose_multi_object_scene,
    compute_bbox_iou,
    evaluate_localization_match,
    format_benchmark_markdown,
    load_benchmark_report,
    run_benchmark_suite,
    run_data_dir_benchmark,
    run_multi_object_benchmark,
    run_synthetic_benchmark,
    save_benchmark_report,
)
from hfor.datasets import (
    AssemblyType,
    RenderConfig,
    generate_dataset,
    generate_sample,
    make_default_anomaly_spec,
)
from hfor.extraction import extract_hierarchy_graph
from hfor.schema import AnomalyType, BoundingBox


def test_bank_inspector_parity_and_compiled_scorers() -> None:
    """Verify compiled BankInspector matches uncached inspect_graph bit-for-bit."""
    bank = build_default_synthetic_bank(
        base_seed=42,
        golden_per_archetype=1,
        nominal_per_archetype=2,
    )
    compiled = compile_bank_scorers(bank)
    assert set(compiled.keys()) == set(bank.list_object_classes())

    inspector = BankInspector(bank)
    assert inspector.compile_time_ms >= 0.0
    assert inspector.bank is bank

    nom_sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=901,
        split="nominal_val",
        render_config=RenderConfig.nominal_jitter(),
    )
    nom_graph = extract_hierarchy_graph(nom_sample.image, source_image_id="nom_901")
    uncached_nom = inspect_graph(nom_graph, bank)
    cached_nom = inspector.inspect_graph(nom_graph)
    assert cached_nom.model_dump() == uncached_nom.model_dump()
    assert cached_nom.is_anomalous is False

    anom_spec = make_default_anomaly_spec(AssemblyType.CIRCULAR_BADGE, AnomalyType.SPATIAL_DRIFT)
    anom_sample = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=902,
        split="anomaly_test",
        anomaly_spec=anom_spec,
        render_config=RenderConfig.clean(),
    )
    anom_graph = extract_hierarchy_graph(anom_sample.image, source_image_id="anom_902")
    uncached_anom = inspect_graph(anom_graph, bank)
    cached_anom = inspector.inspect_graph(anom_graph)
    assert cached_anom.model_dump() == uncached_anom.model_dump()
    assert cached_anom.is_anomalous is True


def test_compose_and_inspect_multi_object_scene() -> None:
    """Verify multi-object scene composition and `inspect_scene` localization."""
    bank = build_default_synthetic_bank(
        base_seed=42,
        golden_per_archetype=2,
        nominal_per_archetype=3,
    )
    inspector = BankInspector(bank)

    s_nom_oct = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=2101,
        split="nominal_val",
        render_config=RenderConfig.nominal_jitter(),
    )
    s_anom_circ = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=2102,
        split="anomaly_test",
        anomaly_spec=make_default_anomaly_spec(
            AssemblyType.CIRCULAR_BADGE,
            AnomalyType.MISSING_CHILD,
        ),
        render_config=RenderConfig.clean(),
    )
    s_nom_rect = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=2103,
        split="nominal_val",
        render_config=RenderConfig.nominal_jitter(),
    )

    scene_img, tile_boxes = compose_multi_object_scene([s_nom_oct, s_anom_circ, s_nom_rect])
    assert len(tile_boxes) == 3

    reports = inspector.inspect_scene(scene_img, source_image_id="multi_test")
    direct_reports = inspect_scene(
        scene_img,
        bank,
        source_image_id="multi_test",
        compiled_scorers=inspector.compiled_scorers,
    )
    assert len(reports) == 3
    assert [r.model_dump() for r in reports] == [r.model_dump() for r in direct_reports]

    by_class = {r.object_class: r for r in reports}
    assert set(by_class.keys()) == {"octagonal_sign", "circular_badge", "rectangular_plate"}
    assert by_class["octagonal_sign"].is_anomalous is False
    assert by_class["circular_badge"].is_anomalous is True
    assert by_class["rectangular_plate"].is_anomalous is False

    # Empty image yields empty report list without raising.
    blank = np.full((256, 256), 20, dtype=np.uint8)
    assert inspector.inspect_scene(blank, source_image_id="blank") == []


def test_bbox_iou_and_localization_helpers() -> None:
    """Verify IoU and localization hit evaluation edge cases."""
    a = BoundingBox(x=10.0, y=20.0, width=40.0, height=50.0)
    b = BoundingBox(x=10.0, y=20.0, width=40.0, height=50.0)
    c = BoundingBox(x=100.0, y=100.0, width=20.0, height=20.0)
    assert compute_bbox_iou(a, b) == pytest.approx(1.0)
    assert compute_bbox_iou(a, c) == 0.0
    assert evaluate_localization_match([a], ()) == (False, False, 0.0)


def test_synthetic_and_multi_object_benchmark_runners(tmp_path: Path) -> None:
    """Verify disjoint-seed synthetic and multi-object benchmarks and serialization."""
    with pytest.raises(ValueError, match="must be distinct"):
        SyntheticBenchmarkConfig(train_seed=42, eval_seed=42)

    syn_cfg = SyntheticBenchmarkConfig(
        train_seed=42,
        eval_seed=1042,
        golden_per_archetype=2,
        train_nominal_per_archetype=3,
        eval_clean_per_archetype=1,
        eval_nominal_per_archetype=2,
        eval_anomalies_per_type=1,
        include_jitter_anomalies=False,
        include_overlay=True,
        cold_subset_limit=3,
    )
    syn_res, inspector = run_synthetic_benchmark(syn_cfg)
    assert syn_res.nominal_sample_count == 9
    assert syn_res.anomalous_sample_count == 18
    assert syn_res.false_positive_rate == 0.0
    assert syn_res.true_positive_rate == 1.0
    assert syn_res.archetype_accuracy == 1.0
    assert syn_res.nominal_slot_recall == 1.0
    assert syn_res.latency.overlay is not None
    assert syn_res.latency.throughput_fps > 0.0
    assert syn_res.latency.warm_speedup_factor >= 1.0
    for item in syn_res.per_anomaly_type.values():
        assert item.detection_rate == 1.0
        assert item.localized_center_hit_rate == 1.0

    mo_res = run_multi_object_benchmark(inspector, seed=3042)
    assert mo_res.scene_count == 4
    assert mo_res.count_accuracy == 1.0
    assert mo_res.class_accuracy == 1.0
    assert mo_res.anomaly_detection_accuracy == 1.0

    report = run_benchmark_suite(
        run_synthetic=False,
        run_multi_object=True,
        bank=inspector.bank,
    )
    assert report.multi_object is not None
    json_path = tmp_path / "bench_report.json"
    save_benchmark_report(report, json_path)
    loaded = load_benchmark_report(json_path)
    assert loaded.model_dump() == report.model_dump()

    md_text = format_benchmark_markdown(loaded)
    assert "HFOR Pass 1 Benchmark Report" in md_text
    assert "Multi-Object Scene Inspection" in md_text


def test_data_dir_benchmark_manifest_and_raw_modes(tmp_path: Path) -> None:
    """Verify `run_data_dir_benchmark` on both manifest datasets and raw image folders."""
    manifest_dir = tmp_path / "manifest_data"
    generate_dataset(
        output_dir=manifest_dir,
        base_seed=77,
        golden_per_archetype=1,
        nominal_per_archetype=2,
        anomalies_per_type=1,
    )
    manifest_res = run_data_dir_benchmark(manifest_dir)
    assert manifest_res.mode == "manifest"
    assert manifest_res.sample_count == 27
    assert manifest_res.archetype_accuracy == 1.0
    assert manifest_res.detection_accuracy == 1.0
    assert manifest_res.false_positive_rate == 0.0
    assert manifest_res.true_positive_rate == 1.0

    raw_dir = tmp_path / "raw_data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    nom = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=88,
        split="nominal_val",
        render_config=RenderConfig.nominal_jitter(),
    )
    anom = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=89,
        split="anomaly_test",
        anomaly_spec=make_default_anomaly_spec(
            AssemblyType.RECTANGULAR_PLATE,
            AnomalyType.EXTRA_CHILD,
        ),
        render_config=RenderConfig.clean(),
    )
    cv2.imwrite(str(raw_dir / "sample_nom.png"), nom.image)
    cv2.imwrite(str(raw_dir / "sample_anom.png"), anom.image)

    raw_res = run_data_dir_benchmark(raw_dir)
    assert raw_res.mode == "raw_images"
    assert raw_res.sample_count == 2
    assert raw_res.anomalous_predicted_count == 1
    assert raw_res.detection_accuracy is None

    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No supported image files"):
        run_data_dir_benchmark(empty_dir)

    with pytest.raises(FileNotFoundError):
        run_data_dir_benchmark(tmp_path / "missing_dir")

    with pytest.raises(FileNotFoundError):
        load_benchmark_report(tmp_path / "missing_report.json")

    with pytest.raises(ValueError, match="cannot be empty"):
        compose_multi_object_scene([])

    # Verify JSON formatting includes synthetic section when synthetic is populated.
    syn_full = run_benchmark_suite(
        run_synthetic=True,
        run_multi_object=False,
        synthetic_config=SyntheticBenchmarkConfig(
            train_seed=42,
            eval_seed=1042,
            golden_per_archetype=1,
            train_nominal_per_archetype=2,
            eval_clean_per_archetype=1,
            eval_nominal_per_archetype=1,
            eval_anomalies_per_type=1,
            include_jitter_anomalies=False,
            include_overlay=False,
            cold_subset_limit=2,
        ),
        data_dir=manifest_dir,
    )
    md_full = format_benchmark_markdown(syn_full)
    assert "Synthetic Evaluation" in md_full
    assert "Mounted `/data` Fixture Evaluation" in md_full
    assert json.loads(syn_full.model_dump_json())["synthetic"]["train_seed"] == 42
