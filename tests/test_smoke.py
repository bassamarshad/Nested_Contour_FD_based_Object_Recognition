"""Phase 0 smoke tests for hfor package metadata, CLI, and OpenCV RETR_TREE."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from hfor import SCHEMA_VERSION, __version__
from hfor.cli import _compute_max_tree_depth, app, run_health_check
from hfor.schema import load_graph

runner = CliRunner()


def test_package_version() -> None:
    """Verify package version and schema version match Phase 1 scaffold."""
    assert __version__ == "0.1.0"
    assert SCHEMA_VERSION == "1.0.0"


def test_compute_max_tree_depth_empty() -> None:
    """Verify empty contour hierarchy returns depth 0."""
    assert _compute_max_tree_depth(None, 0) == 0


def test_run_health_check_retr_tree() -> None:
    """Verify OpenCV RETR_TREE detects the 3-level concentric test hierarchy."""
    report = run_health_check()
    assert report.status == "ok"
    assert report.package == "hfor"
    assert report.version == __version__
    assert report.retr_tree_ok is True
    assert report.retr_tree_contours == 3
    assert report.retr_tree_max_depth == 2
    assert report.opencv_version
    assert report.numpy_version
    assert report.scipy_version
    assert report.sklearn_version
    assert report.pydantic_version


def test_cli_version() -> None:
    """Verify `hfor version` outputs the package version."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"hfor {__version__}"


def test_cli_health_json() -> None:
    """Verify `hfor health` outputs valid JSON with passing RETR_TREE status."""
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["retr_tree_ok"] is True
    assert payload["retr_tree_contours"] == 3
    assert payload["retr_tree_max_depth"] == 2


def test_cli_schema_stdout_and_file(tmp_path: Path) -> None:
    """Verify `hfor schema` emits valid JSON Schema to stdout and optional file."""
    stdout_res = runner.invoke(app, ["schema"])
    assert stdout_res.exit_code == 0
    schema_payload = json.loads(stdout_res.stdout)
    assert "properties" in schema_payload
    assert "nodes" in schema_payload["properties"]

    schema_file = tmp_path / "out" / "hierarchy_schema.json"
    file_res = runner.invoke(app, ["schema", "--output", str(schema_file)])
    assert file_res.exit_code == 0
    confirm = json.loads(file_res.stdout)
    assert confirm["status"] == "ok"
    assert confirm["schema_version"] == SCHEMA_VERSION
    assert schema_file.is_file()


def test_cli_generate_dataset(tmp_path: Path) -> None:
    """Verify `hfor generate-dataset` writes a valid manifest and images."""
    out_dir = tmp_path / "cli_ds"
    res = runner.invoke(
        app,
        [
            "generate-dataset",
            "--output",
            str(out_dir),
            "--seed",
            "101",
            "--golden-per-archetype",
            "1",
            "--nominal-per-archetype",
            "1",
            "--anomalies-per-type",
            "1",
        ],
    )
    assert res.exit_code == 0
    summary = json.loads(res.stdout)
    assert summary["base_seed"] == 101
    assert summary["sample_count"] == 24
    assert (out_dir / "manifest.json").is_file()


def test_cli_extract_stdout_and_file(tmp_path: Path) -> None:
    """Verify `hfor extract` outputs valid HierarchyGraph JSON to file and stdout."""
    ds_dir = tmp_path / "ds"
    gen_res = runner.invoke(
        app,
        [
            "generate-dataset",
            "--output",
            str(ds_dir),
            "--seed",
            "11",
            "--golden-per-archetype",
            "1",
            "--nominal-per-archetype",
            "0",
            "--anomalies-per-type",
            "0",
        ],
    )
    assert gen_res.exit_code == 0

    img_path = ds_dir / "images" / "octagonal_sign_golden_000.png"
    out_graph = tmp_path / "extracted" / "oct_graph.json"
    file_res = runner.invoke(
        app,
        [
            "extract",
            "--input",
            str(img_path),
            "--output",
            str(out_graph),
            "--object-class",
            "octagonal_sign",
        ],
    )
    assert file_res.exit_code == 0
    summary = json.loads(file_res.stdout)
    assert summary["status"] == "ok"
    assert summary["node_count"] == 7
    assert summary["max_depth"] == 2
    loaded = load_graph(out_graph)
    assert loaded.object_class == "octagonal_sign"
    assert len(loaded.nodes[0].descriptor_vector.raw_vector) == 49

    stdout_res = runner.invoke(app, ["extract", "--input", str(img_path)])
    assert stdout_res.exit_code == 0
    stdout_payload = json.loads(stdout_res.stdout)
    assert len(stdout_payload["nodes"]) == 7

    bad_method_res = runner.invoke(
        app,
        ["extract", "--input", str(img_path), "--method", "invalid_method"],
    )
    assert bad_method_res.exit_code != 0


def test_cli_train_bank_and_inspect_end_to_end(tmp_path: Path) -> None:
    """Verify `hfor train-bank` and `hfor inspect` end-to-end on nominal and anomalous images."""
    ds_dir = tmp_path / "ds_p3"
    gen_res = runner.invoke(
        app,
        [
            "generate-dataset",
            "--output",
            str(ds_dir),
            "--seed",
            "42",
            "--golden-per-archetype",
            "2",
            "--nominal-per-archetype",
            "4",
            "--anomalies-per-type",
            "1",
        ],
    )
    assert gen_res.exit_code == 0

    bank_path = tmp_path / "bank.json"
    train_res = runner.invoke(
        app,
        ["train-bank", "--dataset", str(ds_dir), "--output", str(bank_path)],
    )
    assert train_res.exit_code == 0
    train_summary = json.loads(train_res.stdout)
    assert train_summary["status"] == "ok"
    assert sorted(train_summary["archetypes"]) == [
        "circular_badge",
        "octagonal_sign",
        "rectangular_plate",
    ]
    assert bank_path.is_file()

    # Nominal sample passes with exit code 0 even with --fail-on-anomaly.
    nom_img = ds_dir / "images" / "circular_badge_nominal_val_000.png"
    nom_graph_out = tmp_path / "out" / "nom_graph.json"
    nom_res = runner.invoke(
        app,
        [
            "inspect",
            "--input",
            str(nom_img),
            "--bank",
            str(bank_path),
            "--output-graph",
            str(nom_graph_out),
            "--fail-on-anomaly",
        ],
    )
    assert nom_res.exit_code == 0
    nom_summary = json.loads(nom_res.stdout)
    assert nom_summary["status"] == "ok"
    assert nom_summary["object_class"] == "circular_badge"
    assert nom_summary["is_anomalous"] is False
    assert nom_graph_out.is_file()

    # Anomalous sample outputs graph, report, and overlay PNG, and exits 2 with --fail-on-anomaly.
    anom_img = ds_dir / "images" / "octagonal_sign_anomaly_spatial_drift_000.png"
    anom_graph = tmp_path / "out" / "anom_graph.json"
    anom_overlay = tmp_path / "out" / "anom_overlay.png"
    anom_report = tmp_path / "out" / "anom_report.json"
    anom_res = runner.invoke(
        app,
        [
            "inspect",
            "--input",
            str(anom_img),
            "--bank",
            str(bank_path),
            "--output-graph",
            str(anom_graph),
            "--output-overlay",
            str(anom_overlay),
            "--output-report",
            str(anom_report),
            "--fail-on-anomaly",
        ],
    )
    assert anom_res.exit_code == 2
    anom_summary = json.loads(anom_res.stdout)
    assert anom_summary["status"] == "anomalous"
    assert anom_summary["object_class"] == "octagonal_sign"
    assert anom_summary["is_anomalous"] is True
    assert "spatial_drift" in anom_summary["anomaly_types"]
    assert anom_graph.is_file()
    assert anom_overlay.is_file()
    assert anom_report.is_file()

    bad_splits = runner.invoke(
        app,
        ["train-bank", "--dataset", str(ds_dir), "--output", str(bank_path), "--splits", "bad"],
    )
    assert bad_splits.exit_code != 0


def test_cli_benchmark_synthetic_and_data_modes(tmp_path: Path) -> None:
    """Verify `hfor benchmark` runs synthetic, data, and error validation cleanly."""
    data_dir = tmp_path / "bench_ds"
    gen_res = runner.invoke(
        app,
        [
            "generate-dataset",
            "--output",
            str(data_dir),
            "--seed",
            "55",
            "--golden-per-archetype",
            "1",
            "--nominal-per-archetype",
            "2",
            "--anomalies-per-type",
            "1",
        ],
    )
    assert gen_res.exit_code == 0

    out_json = tmp_path / "bench" / "report.json"
    out_md = tmp_path / "bench" / "report.md"
    bench_res = runner.invoke(
        app,
        [
            "benchmark",
            "--mode",
            "all",
            "--data-dir",
            str(data_dir),
            "--nominal-per-archetype",
            "1",
            "--anomalies-per-type",
            "1",
            "--no-multi-object",
            "--no-overlay",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
    )
    assert bench_res.exit_code == 0
    payload = json.loads(bench_res.stdout)
    assert payload["status"] == "ok"
    assert payload["mode"] == "all"
    assert payload["synthetic"]["true_positive_rate"] >= 0.90
    assert payload["synthetic"]["false_positive_rate"] == 0.0
    assert payload["synthetic"]["f1_score"] >= 0.94
    assert payload["data_dir"]["mode"] == "manifest"
    assert payload["data_dir"]["detection_accuracy"] == 1.0
    assert out_json.is_file()
    assert out_md.is_file()

    bad_mode = runner.invoke(app, ["benchmark", "--mode", "invalid"])
    assert bad_mode.exit_code != 0

    missing_data = runner.invoke(app, ["benchmark", "--mode", "data"])
    assert missing_data.exit_code != 0

    same_seed = runner.invoke(
        app,
        ["benchmark", "--mode", "synthetic", "--train-seed", "42", "--eval-seed", "42"],
    )
    assert same_seed.exit_code != 0
