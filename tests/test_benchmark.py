"""Offline tests for Phase 4 benchmark suite and CLI commands (jepa, pipeline, inspect)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from hfor.benchmark import (
    BenchmarkConfig,
    BenchmarkMode,
    BenchmarkReport,
    ComparativeBenchmarkReport,
    run_benchmark,
    run_comparative_benchmark,
    save_benchmark_report,
    save_comparative_report,
)
from hfor.cli import app
from hfor.datasets import (
    AssemblyType,
    RenderConfig,
    generate_dataset,
    generate_sample,
    render_node_masks,
)
from hfor.embeddings import EmbeddingBackend
from hfor.localization import (
    DetectedRegion,
    LocalizationBackend,
    OracleMaskDetector,
    mask_to_contour_and_pose,
)
from hfor.schema.graph import HierarchyGraph

runner = CliRunner()


def test_benchmark_runner_modes_and_report_export(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    generate_dataset(
        output_dir=ds_dir,
        base_seed=77,
        golden_per_archetype=1,
        nominal_per_archetype=1,
        anomalies_per_type=1,
    )

    cfg = BenchmarkConfig(
        mode=BenchmarkMode.ALL,
        train_per_archetype=9,
        val_per_archetype=3,
        eval_nominal_per_archetype=3,
        anomalies_per_type=1,
        image_size=256,
        canvas_size=256,
        tile_scales=(64, 128),
        jepa_epochs=60,
        run_ablation=True,
        render_overlays=True,
        device="cpu",
    )
    report = run_benchmark(cfg, data_dir=ds_dir)
    assert report.synthetic is not None
    assert report.stress is not None
    assert report.multi_object is not None
    assert report.dataset is not None
    assert len(report.modality_ablation) == 4
    assert report.synthetic.tpr >= 0.85
    assert report.synthetic.fpr <= 0.15

    out_dir = tmp_path / "bench_out"
    json_path, md_path = save_benchmark_report(report, out_dir)
    assert json_path.is_file()
    assert md_path.is_file()

    reloaded = BenchmarkReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded == report
    md_text = md_path.read_text(encoding="utf-8")
    assert "Modality Ablation" in md_text
    assert "Verified Pass 1 Baseline Reference" in md_text


def test_phase4_cli_jepa_pipeline_inspect_and_benchmark(tmp_path: Path) -> None:
    ds_dir = tmp_path / "cli_data"
    _, samples = generate_dataset(
        output_dir=ds_dir,
        base_seed=42,
        golden_per_archetype=2,
        nominal_per_archetype=1,
        anomalies_per_type=1,
    )
    anom_sample = next(s for s in samples if s.record.is_anomalous)
    img_path = ds_dir / anom_sample.record.image_relpath  # type: ignore[operator]
    graph_path = ds_dir / anom_sample.record.graph_relpath  # type: ignore[operator]

    # 1. hfor jepa train & score
    jepa_dir = tmp_path / "jepa_ckpt"
    train_res = runner.invoke(
        app,
        [
            "jepa",
            "train",
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(jepa_dir),
            "--backend",
            "oracle",
            "--epochs",
            "15",
            "--canvas-size",
            "128",
            "--tile-scales",
            "32,64",
            "--device",
            "cpu",
        ],
    )
    assert train_res.exit_code == 0, train_res.stdout + train_res.stderr
    assert (jepa_dir / "jepa_manifest.json").is_file()
    assert (jepa_dir / "jepa_predictor.pt").is_file()

    jepa_score_out = tmp_path / "jepa_scores"
    score_res = runner.invoke(
        app,
        [
            "jepa",
            "score",
            "--jepa-dir",
            str(jepa_dir),
            "--image",
            str(img_path),
            "--backend",
            "oracle",
            "--graph",
            str(graph_path),
            "--output-dir",
            str(jepa_score_out),
            "--device",
            "cpu",
        ],
    )
    assert score_res.exit_code == 0, score_res.stdout + score_res.stderr
    assert (jepa_score_out / "jepa_score_summary.json").is_file()

    # 2. hfor pipeline build & hfor inspect
    pipe_dir = tmp_path / "pipeline_bundle"
    pipe_res = runner.invoke(
        app,
        [
            "pipeline",
            "build",
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(pipe_dir),
            "--backend",
            "oracle",
            "--jepa-epochs",
            "15",
            "--canvas-size",
            "128",
            "--tile-scales",
            "32,64",
            "--device",
            "cpu",
        ],
    )
    assert pipe_res.exit_code == 0, pipe_res.stdout + pipe_res.stderr
    assert (pipe_dir / "pipeline_manifest.json").is_file()

    inspect_out = tmp_path / "inspect_out"
    insp_res = runner.invoke(
        app,
        [
            "inspect",
            "--model-dir",
            str(pipe_dir),
            "--image",
            str(img_path),
            "--backend",
            "oracle",
            "--graph",
            str(graph_path),
            "--output-dir",
            str(inspect_out),
            "--save-overlay",
            "--save-panel",
            "--device",
            "cpu",
        ],
    )
    assert insp_res.exit_code == 0, insp_res.stdout + insp_res.stderr
    summary = json.loads((inspect_out / "inspect_summary.json").read_text(encoding="utf-8"))
    assert summary["object_count"] == 1
    assert any(inspect_out.glob("*_overlay.png"))
    assert any(inspect_out.glob("*_panel.png"))
    inspected_json = next(inspect_out.glob("*_inspected.json"))
    reloaded_graph = HierarchyGraph.model_validate_json(inspected_json.read_text(encoding="utf-8"))
    assert reloaded_graph.schema_version == "1.0.0"

    # 3. hfor benchmark (dataset mode)
    bench_out = tmp_path / "cli_bench"
    bench_res = runner.invoke(
        app,
        [
            "benchmark",
            "--mode",
            "dataset",
            "--data-dir",
            str(ds_dir),
            "--output-dir",
            str(bench_out),
            "--image-size",
            "256",
            "--canvas-size",
            "128",
            "--jepa-epochs",
            "15",
            "--no-ablation",
            "--device",
            "cpu",
        ],
    )
    assert bench_res.exit_code == 0, bench_res.stdout + bench_res.stderr
    assert (bench_out / "benchmark_report.json").is_file()
    assert (bench_out / "benchmark_report.md").is_file()


def test_comparative_benchmark_dinov2_and_stub_detector(tmp_path: Path) -> None:
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=5,
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    masks = render_node_masks(sample.record.expected_graph)
    stub_regions: list[DetectedRegion] = []
    for node in sample.record.expected_graph.nodes:
        mask = masks[node.node_id]
        pts, bbox, pose, _ = mask_to_contour_and_pose(mask, min_area=4.0)
        stub_regions.append(
            DetectedRegion(
                region_id=node.node_id,
                class_label=node.class_label,
                role="parent" if node.parent_id is None else "child",
                confidence=0.95,
                bbox=bbox,
                mask=mask,
                contour_points=pts,
                pose=pose,
            )
        )
    stub_det = OracleMaskDetector(regions=stub_regions)
    stub_det.backend = LocalizationBackend.GDINO_SAM2

    configs = [
        (
            "oracle+multiscale_patch",
            BenchmarkConfig(
                mode=BenchmarkMode.SYNTHETIC,
                backend=LocalizationBackend.ORACLE,
                encoder=EmbeddingBackend.MULTISCALE_PATCH,
                train_per_archetype=3,
                val_per_archetype=1,
                eval_nominal_per_archetype=1,
                anomalies_per_type=1,
                image_size=256,
                canvas_size=128,
                tile_scales=(32, 64),
                jepa_epochs=10,
                run_ablation=False,
                device="cpu",
            ),
        ),
        (
            "oracle+dinov2_offline",
            BenchmarkConfig(
                mode=BenchmarkMode.SYNTHETIC,
                backend=LocalizationBackend.ORACLE,
                encoder=EmbeddingBackend.DINOV2,
                dinov2_pretrained=False,
                dinov2_input_size=196,
                dinov2_feature_layers=(-4, -1),
                train_per_archetype=3,
                val_per_archetype=1,
                eval_nominal_per_archetype=1,
                anomalies_per_type=1,
                image_size=256,
                canvas_size=128,
                tile_scales=(64,),
                jepa_epochs=10,
                run_ablation=False,
                device="cpu",
            ),
        ),
    ]
    comp_report = run_comparative_benchmark(configs)
    assert len(comp_report.entries) == 2
    out_dir = tmp_path / "comp_out"
    json_path, md_path = save_comparative_report(comp_report, out_dir)
    assert json_path.is_file()
    assert md_path.is_file()
    reloaded = ComparativeBenchmarkReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert len(reloaded.entries) == 2
    assert "synthetic_nominal_textured" in md_path.read_text(encoding="utf-8")

    # Verify injected stub detector works for non-oracle backends
    stub_report = run_benchmark(
        BenchmarkConfig(
            mode=BenchmarkMode.SYNTHETIC,
            backend=LocalizationBackend.GDINO_SAM2,
            encoder=EmbeddingBackend.MULTISCALE_PATCH,
            train_per_archetype=3,
            val_per_archetype=1,
            eval_nominal_per_archetype=1,
            anomalies_per_type=1,
            image_size=256,
            canvas_size=128,
            tile_scales=(32, 64),
            jepa_epochs=10,
            run_ablation=False,
            device="cpu",
        ),
        detector=stub_det,
    )
    assert stub_report.synthetic is not None
    assert stub_report.synthetic.nominal_count == 3


def test_pure_numpy_auroc_aupro_and_dice_iou() -> None:
    import numpy as np
    import pytest

    from hfor.benchmark import compute_mask_dice_iou, compute_pixel_aupro, compute_roc_auc

    # Perfect separation, inverted, and tied cases
    assert compute_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert compute_roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    # Analytical check with ties: pos=[0.6, 0.4], neg=[0.6, 0.2] -> (0.5+1+0+1)/4 = 0.625
    assert compute_roc_auc([1, 0, 1, 0], [0.6, 0.6, 0.4, 0.2]) == pytest.approx(0.625)

    with pytest.raises(ValueError, match="both positive and negative"):
        compute_roc_auc([1, 1, 1], [0.2, 0.5, 0.8])

    # Pixel AUPRO: perfect localization = 1.0, inverted map = 0.0, tied disjoint matches exact area
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[10:22, 10:22] = 255
    gt[40:50, 40:50] = 255
    perfect_map = (gt > 0).astype(np.float32) * 2.0
    inverted_map = (gt == 0).astype(np.float32) * 2.0
    disjoint_map = np.zeros((64, 64), dtype=np.float32)
    disjoint_map[0:10, 40:60] = 2.0

    assert compute_pixel_aupro([gt], [perfect_map], max_fpr=0.30) == pytest.approx(1.0, abs=0.02)
    assert compute_pixel_aupro([gt], [inverted_map], max_fpr=0.30) == pytest.approx(0.0, abs=0.02)
    # 200 false-pos pixels above 0 (fpr0 = 200/3852); remaining bg tied with gt at 0.
    fpr0 = 200.0 / float(np.count_nonzero(gt == 0))
    expected_disjoint = 0.5 * ((0.30 - fpr0) ** 2) / (1.0 - fpr0) / 0.30
    assert compute_pixel_aupro([gt], [disjoint_map], max_fpr=0.30) == pytest.approx(
        expected_disjoint, abs=1e-4
    )

    dice_p, iou_p = compute_mask_dice_iou([gt], [perfect_map], threshold=1.0)
    assert dice_p == pytest.approx(1.0)
    assert iou_p == pytest.approx(1.0)
    dice_d, iou_d = compute_mask_dice_iou([gt], [disjoint_map], threshold=1.0)
    assert dice_d == pytest.approx(0.0)
    assert iou_d == pytest.approx(0.0)
