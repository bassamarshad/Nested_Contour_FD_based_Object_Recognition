"""Phase 0 smoke tests for hfor package metadata, CLI, and OpenCV RETR_TREE."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from hfor import __version__
from hfor.cli import app, run_health_check

runner = CliRunner()


def test_package_version() -> None:
    """Verify package version matches the Phase 0 scaffold release."""
    assert __version__ == "0.1.0"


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
