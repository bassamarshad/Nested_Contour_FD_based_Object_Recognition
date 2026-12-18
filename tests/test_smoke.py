"""Phase 0 smoke tests for Pass 2 runtime, device detection, FAISS, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from hfor import __version__
from hfor.cli import HealthReport, app, collect_health_report
from hfor.runtime import detect_device, run_faiss_smoke, run_schema_smoke, run_torch_smoke

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert f"hfor {__version__} (secondpass)" in result.stdout


def test_cpu_device_detection_and_torch_smoke() -> None:
    cpu_info = detect_device(prefer_cuda=False)
    assert cpu_info.selected_device == "cpu"

    ok, device_str = run_torch_smoke("cpu")
    assert ok is True
    assert device_str == "cpu"


def test_faiss_and_schema_smoke() -> None:
    faiss_ok, top1_l2 = run_faiss_smoke(dim=16)
    assert faiss_ok is True
    assert top1_l2 < 1e-6
    assert run_schema_smoke() is True


def test_health_command_and_require_cuda_behavior() -> None:
    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0
    report = HealthReport.model_validate_json(result.stdout)
    assert report.status == "ok"
    assert report.package == "hfor"
    assert report.pass_track == "secondpass"
    assert report.version == __version__
    assert report.torch_smoke_ok is True
    assert report.faiss_ok is True
    assert report.schema_ok is True
    assert len(report.transformers_version) > 0
    assert len(report.ultralytics_version) > 0

    cuda_result = runner.invoke(app, ["health", "--require-cuda"])
    if torch.cuda.is_available():
        assert cuda_result.exit_code == 0
        cuda_report = HealthReport.model_validate_json(cuda_result.stdout)
        assert cuda_report.device.cuda_available is True
        assert cuda_report.torch_smoke_device == "cuda:0"
    else:
        assert cuda_result.exit_code == 1


def test_schema_command_stdout_and_file_output(tmp_path: Path) -> None:
    stdout_res = runner.invoke(app, ["schema"])
    assert stdout_res.exit_code == 0
    parsed = json.loads(stdout_res.stdout)
    assert parsed["title"] == "HierarchyGraph"
    assert "nodes" in parsed["properties"]

    out_file = tmp_path / "nested" / "hierarchy_schema.json"
    file_res = runner.invoke(app, ["schema", "--output", str(out_file)])
    assert file_res.exit_code == 0
    assert out_file.exists()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written == parsed


def test_health_command_exits_nonzero_when_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    def _failing_faiss() -> tuple[bool, float]:
        return (False, 999.0)

    monkeypatch.setattr("hfor.cli.run_faiss_smoke", _failing_faiss)

    direct_report = collect_health_report(prefer_cuda=False)
    assert direct_report.status == "degraded"
    assert direct_report.faiss_ok is False
    assert direct_report.faiss_top1_l2 == 999.0

    result = runner.invoke(app, ["health"])
    assert result.exit_code == 1
    cli_report = HealthReport.model_validate_json(result.stdout)
    assert cli_report.status == "degraded"
    assert cli_report.faiss_ok is False
