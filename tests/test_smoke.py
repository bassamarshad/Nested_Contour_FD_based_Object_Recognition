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
