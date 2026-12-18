"""Typer CLI entrypoint for Pass 2 (`secondpass`) HFOR runtime."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Annotated

import cv2
import faiss
import numpy as np
import pydantic
import timm
import torch
import torchvision
import typer
from pydantic import BaseModel, ConfigDict, Field

from hfor import __version__
from hfor.datasets import RenderConfig, generate_dataset, summarize_dataset
from hfor.runtime import (
    DeviceInfo,
    detect_device,
    run_faiss_smoke,
    run_schema_smoke,
    run_torch_smoke,
)
from hfor.schema.graph import SCHEMA_VERSION, export_json_schema

app = typer.Typer(
    name="hfor",
    help="Hierarchical Feature Object Recognition & Micro-Anomaly Localization (Pass 2).",
    no_args_is_help=True,
)
dataset_app = typer.Typer(
    name="dataset",
    help="Generate and inspect Pass 2 synthetic datasets.",
    no_args_is_help=True,
)
app.add_typer(dataset_app, name="dataset")


class HealthReport(BaseModel):
    """Structured runtime diagnostics returned by ``hfor health``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = Field(min_length=1)
    package: str = Field(min_length=1)
    pass_track: str = Field(min_length=1)
    version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    python_version: str = Field(min_length=1)
    torch_version: str = Field(min_length=1)
    torchvision_version: str = Field(min_length=1)
    timm_version: str = Field(min_length=1)
    faiss_version: str = Field(min_length=1)
    numpy_version: str = Field(min_length=1)
    opencv_version: str = Field(min_length=1)
    pydantic_version: str = Field(min_length=1)
    device: DeviceInfo
    torch_smoke_ok: bool
    torch_smoke_device: str = Field(min_length=1)
    faiss_ok: bool
    faiss_top1_l2: float = Field(ge=0.0, allow_inf_nan=False)
    schema_ok: bool


def collect_health_report(prefer_cuda: bool = True) -> HealthReport:
    """Collect runtime package versions, device capabilities, and smoke check results."""
    device = detect_device(prefer_cuda=prefer_cuda)
    torch_smoke_ok, torch_smoke_device = run_torch_smoke(device.selected_device)
    faiss_ok, faiss_top1_l2 = run_faiss_smoke()
    schema_ok = run_schema_smoke()
    overall_ok = torch_smoke_ok and faiss_ok and schema_ok

    return HealthReport(
        status="ok" if overall_ok else "degraded",
        package="hfor",
        pass_track="secondpass",
        version=__version__,
        schema_version=SCHEMA_VERSION,
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        torchvision_version=str(torchvision.__version__),
        timm_version=str(timm.__version__),
        faiss_version=str(getattr(faiss, "__version__", "unknown")),
        numpy_version=str(np.__version__),
        opencv_version=str(cv2.__version__),
        pydantic_version=str(pydantic.__version__),
        device=device,
        torch_smoke_ok=torch_smoke_ok,
        torch_smoke_device=torch_smoke_device,
        faiss_ok=faiss_ok,
        faiss_top1_l2=faiss_top1_l2,
        schema_ok=schema_ok,
    )


@app.command()
def version() -> None:
    """Print the installed hfor Pass 2 version."""
    typer.echo(f"hfor {__version__} (secondpass)")


@app.command()
def health(
    require_cuda: Annotated[
        bool,
        typer.Option(
            "--require-cuda/--no-require-cuda",
            help="Exit non-zero if CUDA is not available.",
        ),
    ] = False,
) -> None:
    """Run PyTorch, FAISS, and HierarchyGraph schema health checks."""
    report = collect_health_report(prefer_cuda=True)
    typer.echo(report.model_dump_json(indent=2))
    if report.status != "ok":
        raise typer.Exit(code=1)
    if require_cuda and not report.device.cuda_available:
        raise typer.Exit(code=1)


@app.command()
def schema(
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Optional path to write the canonical HierarchyGraph JSON Schema.",
        ),
    ] = None,
) -> None:
    """Export the shared HierarchyGraph v1.0.0 JSON Schema."""
    payload = json.dumps(export_json_schema(), indent=2) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    else:
        typer.echo(payload, nl=False)


def _resolve_render_config(profile: str, image_size: int) -> RenderConfig:
    """Resolve a CLI render profile name into a RenderConfig."""
    if profile == "clean":
        return RenderConfig.clean(image_size=image_size)
    if profile == "nominal_textured":
        return RenderConfig.nominal_textured(image_size=image_size)
    if profile == "cluttered_stress":
        return RenderConfig.cluttered_stress(image_size=image_size)
    raise typer.BadParameter(
        f"Unknown profile {profile!r}. "
        "Expected 'nominal_textured', 'cluttered_stress', or 'clean'.",
        param_hint="'--profile'",
    )


@dataset_app.command("generate")
def generate_dataset_command(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory to write dataset artifacts."),
    ],
    base_seed: Annotated[
        int,
        typer.Option("--base-seed", help="Base deterministic RNG seed."),
    ] = 42,
    golden_per_archetype: Annotated[
        int,
        typer.Option("--golden", min=0, help="Golden samples per archetype."),
    ] = 3,
    nominal_per_archetype: Annotated[
        int,
        typer.Option("--nominal", min=0, help="Nominal validation samples per archetype."),
    ] = 2,
    anomalies_per_type: Annotated[
        int,
        typer.Option("--anomalies", min=0, help="Anomalous samples per anomaly type/mode."),
    ] = 1,
    image_size: Annotated[
        int,
        typer.Option("--image-size", min=256, max=2048, help="Square RGB image resolution."),
    ] = 512,
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            help="Render profile: nominal_textured, cluttered_stress, or clean.",
        ),
    ] = "nominal_textured",
    include_pass1: Annotated[
        bool,
        typer.Option(
            "--include-pass1/--no-pass1",
            help="Include Pass 1 geometric anomaly types.",
        ),
    ] = True,
    include_pass2: Annotated[
        bool,
        typer.Option(
            "--include-pass2/--no-pass2",
            help="Include Pass 2 appearance and JEPA anomalies.",
        ),
    ] = True,
    dataset_name: Annotated[
        str,
        typer.Option("--name", help="Dataset name written to manifest.json."),
    ] = "hfor_pass2_synthetic",
) -> None:
    """Generate a deterministic Pass 2 synthetic RGB dataset on disk."""
    render_config = _resolve_render_config(profile=profile, image_size=image_size)
    manifest, _ = generate_dataset(
        output_dir=output_dir,
        base_seed=base_seed,
        golden_per_archetype=golden_per_archetype,
        nominal_per_archetype=nominal_per_archetype,
        anomalies_per_type=anomalies_per_type,
        include_pass1_anomalies=include_pass1,
        include_pass2_anomalies=include_pass2,
        golden_config=render_config,
        nominal_config=render_config,
        anomaly_config=render_config,
        dataset_name=dataset_name,
    )
    typer.echo(manifest.model_dump_json(indent=2))


@dataset_app.command("inspect")
def inspect_dataset_command(
    dataset_dir: Annotated[
        Path,
        typer.Option("--dataset-dir", help="Dataset directory containing manifest.json."),
    ] = Path("/data"),
    verify_files: Annotated[
        bool,
        typer.Option(
            "--verify-files/--no-verify-files",
            help="Verify records, graphs, and RGB image shapes on disk.",
        ),
    ] = True,
) -> None:
    """Inspect and validate a Pass 2 dataset directory without modifying disk."""
    try:
        summary = summarize_dataset(dataset_dir, verify_files=verify_files)
    except (FileNotFoundError, ValueError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(summary.model_dump_json(indent=2))
