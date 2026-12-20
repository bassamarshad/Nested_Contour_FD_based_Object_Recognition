"""Typer CLI entrypoint for Pass 2 (`secondpass`) HFOR runtime."""

from __future__ import annotations

import importlib.metadata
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
from hfor.acceleration import (
    export_dinov2_onnx,
    run_acceleration_benchmark,
    save_acceleration_report,
)
from hfor.anomaly import (
    BundleIntegrityError,
    FusedScorerConfig,
    OperatingCalibrationConfig,
    Pass2AnomalyPipeline,
    summarize_fused_results,
    verify_pipeline_bundle,
)
from hfor.benchmark import (
    BenchmarkConfig,
    BenchmarkMode,
    run_benchmark,
    run_comparative_benchmark,
    save_benchmark_report,
    save_comparative_report,
)
from hfor.datasets import (
    IndustrialIngestConfig,
    IndustrialMaskMode,
    RenderConfig,
    generate_dataset,
    generate_sample,
    ingest_custom_folder,
    ingest_mvtec_ad,
    ingest_visa,
    iter_dataset,
    list_archetypes,
    load_image_file,
    summarize_dataset,
)
from hfor.embeddings import (
    Dinov2Config,
    EmbeddingBackend,
    EmbeddingConfig,
    HierarchicalEmbeddingExtractor,
    MultiScalePatchConfig,
    build_encoder,
    cache_dinov2_weights,
)
from hfor.jepa import (
    JepaConfig,
    JepaPredictorArch,
    JepaPredictorRunner,
    JepaTrainConfig,
    train_jepa_predictor,
)
from hfor.localization import (
    CanonicalizeConfig,
    GroundingDinoSam2Config,
    GroundingDinoSam2Detector,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    LocalizedObjectResult,
    NeuralFpnConfig,
    NeuralFpnDetector,
    NeuralFpnTrainConfig,
    OracleMaskDetector,
    RegionDetector,
    TilingConfig,
    YoloSam2Config,
    YoloSam2Detector,
    cache_gdino_sam2_weights,
    cache_yolo_weights,
    save_checkpoint,
    train_neural_localizer,
)
from hfor.memory_bank import (
    DistanceMetric,
    FaissNominalMemoryBank,
    MemoryBankConfig,
)
from hfor.runtime import (
    DeviceInfo,
    detect_device,
    run_faiss_smoke,
    run_schema_smoke,
    run_torch_smoke,
)
from hfor.schema.graph import SCHEMA_VERSION, export_json_schema, load_graph, save_graph
from hfor.serving import BatchInspectionWorker, ServingConfig, create_app
from hfor.serving.api import build_serving_localizer
from hfor.viz import (
    render_canonical_diagnostic_panel,
    render_scene_overlay,
    save_overlay_rgb,
)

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
localize_app = typer.Typer(
    name="localize",
    help="Train and run Pass 2 neural parent/child localization.",
    no_args_is_help=True,
)
bank_app = typer.Typer(
    name="bank",
    help="Build and score Pass 2 FAISS nominal memory banks.",
    no_args_is_help=True,
)
jepa_app = typer.Typer(
    name="jepa",
    help="Train and score Pass 2 PyTorch JEPA latent predictors.",
    no_args_is_help=True,
)
pipeline_app = typer.Typer(
    name="pipeline",
    help="Build unified Pass 2 anomaly detection bundles.",
    no_args_is_help=True,
)
models_app = typer.Typer(
    name="models",
    help="Cache and manage pretrained backbone weights under /models.",
    no_args_is_help=True,
)
app.add_typer(dataset_app, name="dataset")
app.add_typer(localize_app, name="localize")
app.add_typer(bank_app, name="bank")
app.add_typer(jepa_app, name="jepa")
app.add_typer(pipeline_app, name="pipeline")
app.add_typer(models_app, name="models")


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
    transformers_version: str = Field(min_length=1)
    ultralytics_version: str = Field(min_length=1)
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
        transformers_version=importlib.metadata.version("transformers"),
        ultralytics_version=importlib.metadata.version("ultralytics"),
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


def _parse_tile_scales(tile_scales: str) -> tuple[int, ...]:
    parts = [part.strip() for part in tile_scales.split(",") if part.strip()]
    if not parts:
        raise ValueError("tile-scales must contain at least one positive integer.")
    scales = tuple(int(part) for part in parts)
    for scale in scales:
        if scale < 16:
            msg = f"Tile scale must be >= 16 px, got {scale}."
            raise ValueError(msg)
    return scales


@localize_app.command("train-fpn")
def train_fpn_command(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory to write fpn_localizer.pt and metrics."),
    ],
    dataset_dir: Annotated[
        Path | None,
        typer.Option("--dataset-dir", help="Optional dataset directory containing manifest.json."),
    ] = None,
    epochs: Annotated[
        int,
        typer.Option("--epochs", min=1, max=500, help="Number of FPN training epochs."),
    ] = 6,
    image_size: Annotated[
        int,
        typer.Option("--image-size", min=64, max=1024, help="FPN square input resolution."),
    ] = 256,
    base_channels: Annotated[
        int,
        typer.Option("--base-channels", min=8, max=64, help="Encoder base channel width."),
    ] = 24,
    samples_per_archetype: Annotated[
        int,
        typer.Option(
            "--samples-per-archetype",
            min=1,
            max=100,
            help="Synthetic samples per archetype when --dataset-dir is omitted.",
        ),
    ] = 4,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic training and synthesis seed."),
    ] = 42,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Train the offline PyTorch HierarchicalMaskNet localizer and save a checkpoint."""
    try:
        if dataset_dir is not None:
            samples = list(iter_dataset(dataset_dir, is_anomalous=False, mode="rgb"))
            if not samples:
                samples = list(iter_dataset(dataset_dir, mode="rgb"))
        else:
            render_cfg = RenderConfig.nominal_textured(image_size=max(256, image_size))
            samples = []
            sample_idx = 0
            for assembly_type in list_archetypes():
                for rep in range(samples_per_archetype):
                    samples.append(
                        generate_sample(
                            assembly_type,
                            seed=seed + sample_idx,
                            sample_id=f"fpn_train_{assembly_type.value}_{rep}",
                            render_config=render_cfg,
                        )
                    )
                    sample_idx += 1

        train_cfg = NeuralFpnTrainConfig(
            epochs=epochs,
            input_size=image_size,
            base_channels=base_channels,
            seed=seed,
            device=device,
        )
        model, metrics = train_neural_localizer(samples, config=train_cfg)
        infer_cfg = NeuralFpnConfig(
            input_size=image_size,
            base_channels=base_channels,
            device=device,
        )
        ckpt_path = save_checkpoint(
            model,
            output_dir / "fpn_localizer.pt",
            config=infer_cfg,
            metrics=metrics,
        )
        (output_dir / "train_metrics.json").write_text(
            metrics.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    payload = metrics.model_dump()
    payload["checkpoint_path"] = str(ckpt_path)
    typer.echo(json.dumps(payload, indent=2))


def _parse_csv_strings(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    parts = tuple(part.strip() for part in raw.split(",") if part.strip())
    return parts if parts else None


def _build_ingest_detector(
    mask_mode: IndustrialMaskMode,
    *,
    backend: str,
    model_dir: Path,
    fpn_weights: Path | None,
    yolo_weights: Path | None,
    sam_weights: Path | None,
    parent_prompts: str | None,
    child_prompts: str | None,
    device: str,
) -> RegionDetector | None:
    if mask_mode != IndustrialMaskMode.LOCALIZER:
        return None
    resolved = LocalizationBackend(backend)
    w = fpn_weights if resolved == LocalizationBackend.NEURAL_FPN else (yolo_weights or model_dir)
    return _resolve_detector(
        resolved,
        weights=w,
        sam_weights=sam_weights,
        graph=None,
        device=device,
        model_dir=model_dir,
        parent_prompts=_parse_csv_strings(parent_prompts),
        child_prompts=_parse_csv_strings(child_prompts),
    )


@dataset_app.command("ingest-mvtec")
def ingest_mvtec_command(
    source: Annotated[
        Path,
        typer.Option("--source", help="MVTec-AD root or single category directory."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", help="Output directory for validated HFOR dataset."),
    ],
    categories: Annotated[
        str | None,
        typer.Option("--categories", help="Optional comma-separated category filter."),
    ] = None,
    mask_mode: Annotated[
        str,
        typer.Option(
            "--mask-mode",
            help="Hierarchy extraction mode: full_frame, foreground_otsu, or localizer.",
        ),
    ] = IndustrialMaskMode.FULL_FRAME.value,
    image_size: Annotated[
        int | None,
        typer.Option("--image-size", min=32, max=2048, help="Optional square resize."),
    ] = None,
    max_golden: Annotated[
        int | None,
        typer.Option("--max-golden", min=1, help="Optional cap per category for golden split."),
    ] = None,
    max_nominal: Annotated[
        int | None,
        typer.Option("--max-nominal", min=1, help="Optional cap per category for nominal_val."),
    ] = None,
    max_anomalies: Annotated[
        int | None,
        typer.Option("--max-anomalies", min=1, help="Optional cap per category for anomalies."),
    ] = None,
    extract_internal_parts: Annotated[
        bool,
        typer.Option(
            "--extract-internal-parts/--no-internal-parts",
            help="Extract depth=1 internal parts under foreground_otsu mode.",
        ),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Localizer backend when --mask-mode localizer."),
    ] = LocalizationBackend.GDINO_SAM2.value,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional NeuralFpn checkpoint path."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional local YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional local SAM 2 weights path."),
    ] = None,
    parent_prompts: Annotated[
        str | None,
        typer.Option("--parent-prompts", help="Comma-separated GDINO parent prompts."),
    ] = None,
    child_prompts: Annotated[
        str | None,
        typer.Option("--child-prompts", help="Comma-separated GDINO child prompts."),
    ] = None,
    device: Annotated[str, typer.Option("--device", help="Target device.")] = "auto",
) -> None:
    """Ingest MVTec-AD categories into a validated HierarchyGraph v1.0.0 dataset."""
    try:
        resolved_mode = IndustrialMaskMode(mask_mode)
        cfg = IndustrialIngestConfig(
            mask_mode=resolved_mode,
            categories=_parse_csv_strings(categories),
            image_size=image_size,
            max_golden_per_category=max_golden,
            max_nominal_val_per_category=max_nominal,
            max_anomalies_per_category=max_anomalies,
            extract_internal_parts=extract_internal_parts,
            seed=seed,
        )
        det = _build_ingest_detector(
            resolved_mode,
            backend=backend,
            model_dir=model_dir,
            fpn_weights=fpn_weights,
            yolo_weights=yolo_weights,
            sam_weights=sam_weights,
            parent_prompts=parent_prompts,
            child_prompts=child_prompts,
            device=device,
        )
        manifest = ingest_mvtec_ad(source, output, config=cfg, detector=det)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(manifest.model_dump_json(indent=2))


@dataset_app.command("ingest-visa")
def ingest_visa_command(
    source: Annotated[
        Path,
        typer.Option("--source", help="VisA root directory (split_csv or category folders)."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", help="Output directory for validated HFOR dataset."),
    ],
    categories: Annotated[
        str | None,
        typer.Option("--categories", help="Optional comma-separated category filter."),
    ] = None,
    mask_mode: Annotated[
        str,
        typer.Option(
            "--mask-mode",
            help="Hierarchy extraction mode: full_frame, foreground_otsu, or localizer.",
        ),
    ] = IndustrialMaskMode.FULL_FRAME.value,
    image_size: Annotated[
        int | None,
        typer.Option("--image-size", min=32, max=2048, help="Optional square resize."),
    ] = None,
    val_fraction: Annotated[
        float,
        typer.Option("--val-fraction", min=0.0, max=0.79, help="Folder-mode nominal_val ratio."),
    ] = 0.20,
    max_golden: Annotated[
        int | None,
        typer.Option("--max-golden", min=1, help="Optional cap per category for golden split."),
    ] = None,
    max_nominal: Annotated[
        int | None,
        typer.Option("--max-nominal", min=1, help="Optional cap per category for nominal_val."),
    ] = None,
    max_anomalies: Annotated[
        int | None,
        typer.Option("--max-anomalies", min=1, help="Optional cap per category for anomalies."),
    ] = None,
    extract_internal_parts: Annotated[
        bool,
        typer.Option(
            "--extract-internal-parts/--no-internal-parts",
            help="Extract depth=1 internal parts under foreground_otsu mode.",
        ),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Localizer backend when --mask-mode localizer."),
    ] = LocalizationBackend.GDINO_SAM2.value,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional NeuralFpn checkpoint path."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional local YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional local SAM 2 weights path."),
    ] = None,
    parent_prompts: Annotated[
        str | None,
        typer.Option("--parent-prompts", help="Comma-separated GDINO parent prompts."),
    ] = None,
    child_prompts: Annotated[
        str | None,
        typer.Option("--child-prompts", help="Comma-separated GDINO child prompts."),
    ] = None,
    device: Annotated[str, typer.Option("--device", help="Target device.")] = "auto",
) -> None:
    """Ingest VisA (CSV or folder layout) into a validated HierarchyGraph v1.0.0 dataset."""
    try:
        resolved_mode = IndustrialMaskMode(mask_mode)
        cfg = IndustrialIngestConfig(
            mask_mode=resolved_mode,
            categories=_parse_csv_strings(categories),
            image_size=image_size,
            val_fraction=val_fraction,
            max_golden_per_category=max_golden,
            max_nominal_val_per_category=max_nominal,
            max_anomalies_per_category=max_anomalies,
            extract_internal_parts=extract_internal_parts,
            seed=seed,
        )
        det = _build_ingest_detector(
            resolved_mode,
            backend=backend,
            model_dir=model_dir,
            fpn_weights=fpn_weights,
            yolo_weights=yolo_weights,
            sam_weights=sam_weights,
            parent_prompts=parent_prompts,
            child_prompts=child_prompts,
            device=device,
        )
        manifest = ingest_visa(source, output, config=cfg, detector=det)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(manifest.model_dump_json(indent=2))


@dataset_app.command("ingest-folder")
def ingest_folder_command(
    source: Annotated[
        Path,
        typer.Option("--source", help="Custom inspection root directory."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", help="Output directory for validated HFOR dataset."),
    ],
    object_class: Annotated[
        str | None,
        typer.Option("--object-class", help="Class name for flat single-class folder layout."),
    ] = None,
    categories: Annotated[
        str | None,
        typer.Option("--categories", help="Optional comma-separated category filter."),
    ] = None,
    mask_mode: Annotated[
        str,
        typer.Option(
            "--mask-mode",
            help="Hierarchy extraction mode: full_frame, foreground_otsu, or localizer.",
        ),
    ] = IndustrialMaskMode.FULL_FRAME.value,
    image_size: Annotated[
        int | None,
        typer.Option("--image-size", min=32, max=2048, help="Optional square resize."),
    ] = None,
    val_fraction: Annotated[
        float,
        typer.Option("--val-fraction", min=0.0, max=0.79, help="Nominal_val holdout fraction."),
    ] = 0.20,
    max_golden: Annotated[
        int | None,
        typer.Option("--max-golden", min=1, help="Optional cap per category for golden split."),
    ] = None,
    max_nominal: Annotated[
        int | None,
        typer.Option("--max-nominal", min=1, help="Optional cap per category for nominal_val."),
    ] = None,
    max_anomalies: Annotated[
        int | None,
        typer.Option("--max-anomalies", min=1, help="Optional cap per category for anomalies."),
    ] = None,
    extract_internal_parts: Annotated[
        bool,
        typer.Option(
            "--extract-internal-parts/--no-internal-parts",
            help="Extract depth=1 internal parts under foreground_otsu mode.",
        ),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Localizer backend when --mask-mode localizer."),
    ] = LocalizationBackend.GDINO_SAM2.value,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional NeuralFpn checkpoint path."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional local YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional local SAM 2 weights path."),
    ] = None,
    parent_prompts: Annotated[
        str | None,
        typer.Option("--parent-prompts", help="Comma-separated GDINO parent prompts."),
    ] = None,
    child_prompts: Annotated[
        str | None,
        typer.Option("--child-prompts", help="Comma-separated GDINO child prompts."),
    ] = None,
    device: Annotated[str, typer.Option("--device", help="Target device.")] = "auto",
) -> None:
    """Ingest a custom industrial folder (flat or multi-class) into HierarchyGraph v1.0.0."""
    try:
        resolved_mode = IndustrialMaskMode(mask_mode)
        cfg = IndustrialIngestConfig(
            mask_mode=resolved_mode,
            categories=_parse_csv_strings(categories),
            image_size=image_size,
            val_fraction=val_fraction,
            max_golden_per_category=max_golden,
            max_nominal_val_per_category=max_nominal,
            max_anomalies_per_category=max_anomalies,
            extract_internal_parts=extract_internal_parts,
            seed=seed,
        )
        det = _build_ingest_detector(
            resolved_mode,
            backend=backend,
            model_dir=model_dir,
            fpn_weights=fpn_weights,
            yolo_weights=yolo_weights,
            sam_weights=sam_weights,
            parent_prompts=parent_prompts,
            child_prompts=child_prompts,
            device=device,
        )
        manifest = ingest_custom_folder(
            source,
            output,
            object_class=object_class,
            config=cfg,
            detector=det,
        )
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(manifest.model_dump_json(indent=2))


def _resolve_detector(
    resolved_backend: LocalizationBackend,
    *,
    weights: Path | None,
    sam_weights: Path | None,
    graph: Path | None,
    device: str,
    model_dir: Path = Path("/models"),
    parent_prompts: tuple[str, ...] | None = None,
    child_prompts: tuple[str, ...] | None = None,
) -> RegionDetector:
    if resolved_backend == LocalizationBackend.ORACLE:
        if graph is None:
            msg = "--graph is required when --backend oracle is selected."
            raise ValueError(msg)
        gt_graph = load_graph(graph)
        return OracleMaskDetector.from_graph(gt_graph)
    if resolved_backend == LocalizationBackend.NEURAL_FPN:
        return NeuralFpnDetector(config=NeuralFpnConfig(device=device, weights_path=weights))
    if resolved_backend == LocalizationBackend.GDINO_SAM2:
        gdino_kwargs: dict[str, object] = {
            "device": device,
            "model_dir": weights if weights is not None else model_dir,
        }
        if parent_prompts is not None:
            gdino_kwargs["parent_prompts"] = parent_prompts
        if child_prompts is not None:
            gdino_kwargs["child_prompts"] = child_prompts
        return GroundingDinoSam2Detector(
            config=GroundingDinoSam2Config.model_validate(gdino_kwargs)
        )
    yolo_cfg = (
        YoloSam2Config(yolo_weights=weights, sam2_weights=sam_weights, device=device)
        if weights is not None
        else YoloSam2Config(
            yolo_weights=model_dir / "yolo11n-seg.pt",
            sam2_weights=sam_weights,
            device=device,
        )
    )
    return YoloSam2Detector(config=yolo_cfg)


def _override_embedding_device(emb_cfg: EmbeddingConfig, device: str) -> EmbeddingConfig:
    if emb_cfg.backend == EmbeddingBackend.DINOV2:
        return emb_cfg.model_copy(
            update={"dinov2": emb_cfg.dinov2.model_copy(update={"device": device})}
        )
    return emb_cfg.model_copy(
        update={"multiscale_patch": emb_cfg.multiscale_patch.model_copy(update={"device": device})}
    )


@localize_app.command("run")
def run_localize_command(
    image: Annotated[
        Path,
        typer.Option("--image", help="Path to input RGB image file."),
    ],
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help="Localization backend: neural_fpn, gdino_sam2, yolo_sam2, or oracle.",
        ),
    ] = LocalizationBackend.NEURAL_FPN.value,
    weights: Annotated[
        Path | None,
        typer.Option("--weights", help="Optional checkpoint or model directory path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional SAM 2 checkpoint path for yolo_sam2."),
    ] = None,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    parent_prompts: Annotated[
        str | None,
        typer.Option("--parent-prompts", help="Comma-separated GDINO parent prompts."),
    ] = None,
    child_prompts: Annotated[
        str | None,
        typer.Option("--child-prompts", help="Comma-separated GDINO child prompts."),
    ] = None,
    graph: Annotated[
        Path | None,
        typer.Option("--graph", help="Ground-truth HierarchyGraph JSON required for oracle."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Optional directory to write graphs, crops, and tiles."),
    ] = None,
    canvas_size: Annotated[
        int,
        typer.Option("--canvas-size", min=64, max=2048, help="Canonical parent crop size."),
    ] = 256,
    tile_scales: Annotated[
        str,
        typer.Option("--tile-scales", help="Comma-separated canonical tile sizes (e.g. 64,128)."),
    ] = "64,128",
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Run parent/child localization, canonicalization, and patch tiling on an image."""
    try:
        resolved_backend = LocalizationBackend(backend)
        scales = _parse_tile_scales(tile_scales)
        image_rgb = load_image_file(image, mode="rgb")
        detector = _resolve_detector(
            resolved_backend,
            weights=weights,
            sam_weights=sam_weights,
            graph=graph,
            device=device,
            model_dir=model_dir,
            parent_prompts=_parse_csv_strings(parent_prompts),
            child_prompts=_parse_csv_strings(child_prompts),
        )

        pipeline_cfg = LocalizationPipelineConfig(
            backend=resolved_backend,
            canonicalize=CanonicalizeConfig(canvas_size=canvas_size),
            tiling=TilingConfig(scales=scales),
        )
        localizer = HierarchicalLocalizer(detector, config=pipeline_cfg)
        scene = localizer.localize_scene(image_rgb, source_image_id=image.stem)

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            for obj in scene.objects:
                save_graph(obj.graph, output_dir / f"{obj.graph.graph_id}.json")
                crop_bgr = cv2.cvtColor(obj.canonical_crop.canonical_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_dir / f"{obj.graph.graph_id}_canonical.png"), crop_bgr)
                tile_specs = [spec.model_dump() for spec in obj.tile_grid.to_manifest()]
                (output_dir / f"{obj.graph.graph_id}_tiles.json").write_text(
                    json.dumps(tile_specs, indent=2) + "\n",
                    encoding="utf-8",
                )
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    summary_payload = {
        "source_image_id": scene.source_image_id,
        "backend": scene.backend.value,
        "image_width": scene.image_width,
        "image_height": scene.image_height,
        "object_count": len(scene.objects),
        "runtime_ms": round(scene.runtime_ms, 3),
        "objects": [
            {
                "graph_id": obj.graph.graph_id,
                "object_class": obj.graph.object_class,
                "node_count": len(obj.graph.nodes),
                "tile_count": len(obj.tile_grid.tiles),
                "confidence": round(obj.confidence, 4),
            }
            for obj in scene.objects
        ],
    }
    typer.echo(json.dumps(summary_payload, indent=2))


@bank_app.command("build")
def build_bank_command(
    dataset_dir: Annotated[
        Path,
        typer.Option("--dataset-dir", help="Dataset directory containing manifest.json."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir", help="Directory to write bank_manifest.json and FAISS indices."
        ),
    ],
    backend: Annotated[
        str,
        typer.Option("--backend", help="Localization backend: oracle or neural_fpn."),
    ] = LocalizationBackend.ORACLE.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional checkpoint path for neural_fpn."),
    ] = None,
    encoder: Annotated[
        str,
        typer.Option("--encoder", help="Embedding encoder: multiscale_patch or dinov2."),
    ] = EmbeddingBackend.MULTISCALE_PATCH.value,
    dinov2_model: Annotated[
        str,
        typer.Option("--dinov2-model", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Optional local checkpoint path for DINOv2."),
    ] = None,
    pretrained: Annotated[
        bool,
        typer.Option("--pretrained/--no-pretrained", help="Use pretrained DINOv2 weights."),
    ] = False,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    canvas_size: Annotated[
        int,
        typer.Option("--canvas-size", min=64, max=2048, help="Canonical parent crop size."),
    ] = 256,
    tile_scales: Annotated[
        str,
        typer.Option("--tile-scales", help="Comma-separated canonical tile sizes (e.g. 64,128)."),
    ] = "64,128",
    metric: Annotated[
        str,
        typer.Option("--metric", help="FAISS distance metric: l2 or cosine."),
    ] = DistanceMetric.L2.value,
    coreset_ratio: Annotated[
        float,
        typer.Option("--coreset-ratio", min=0.05, max=1.0, help="Coreset subsampling ratio."),
    ] = 1.0,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Build and calibrate a FAISS nominal memory bank from nominal dataset samples."""
    try:
        resolved_loc = LocalizationBackend(backend)
        resolved_enc = EmbeddingBackend(encoder)
        resolved_metric = DistanceMetric(metric)
        scales = _parse_tile_scales(tile_scales)

        samples = list(iter_dataset(dataset_dir, is_anomalous=False, mode="rgb"))
        if not samples:
            samples = list(iter_dataset(dataset_dir, mode="rgb"))
        if not samples:
            msg = f"No samples found in dataset directory '{dataset_dir}'."
            raise ValueError(msg)

        emb_cfg = EmbeddingConfig(
            backend=resolved_enc,
            dinov2=Dinov2Config(
                model_name=dinov2_model,
                checkpoint_path=checkpoint,
                pretrained=pretrained or checkpoint is not None,
                model_dir=model_dir,
                device=device,
            ),
            multiscale_patch=MultiScalePatchConfig(device=device),
        )
        extractor = HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)
        pipeline_cfg = LocalizationPipelineConfig(
            backend=resolved_loc,
            canonicalize=CanonicalizeConfig(canvas_size=canvas_size),
            tiling=TilingConfig(scales=scales),
        )

        shared_detector: RegionDetector | None = None
        if resolved_loc != LocalizationBackend.ORACLE:
            shared_detector = _resolve_detector(
                resolved_loc,
                weights=fpn_weights,
                sam_weights=None,
                graph=None,
                device=device,
            )

        bundles = []
        for sample in samples:
            detector = (
                OracleMaskDetector.from_graph(sample.record.expected_graph)
                if shared_detector is None
                else shared_detector
            )
            localizer = HierarchicalLocalizer(detector, config=pipeline_cfg)
            scene = localizer.localize_scene(
                sample.image,
                source_image_id=sample.record.sample_id,
            )
            for obj in scene.objects:
                bundles.append(extractor.extract_object(obj))

        if not bundles:
            msg = (
                f"No parent objects detected across {len(samples)} sample(s) using backend "
                f"'{resolved_loc.value}'."
            )
            raise ValueError(msg)

        bank = FaissNominalMemoryBank.fit(
            bundles,
            embedding_config=emb_cfg,
            config=MemoryBankConfig(metric=resolved_metric, coreset_ratio=coreset_ratio),
            canvas_size=canvas_size,
            tile_scales=scales,
        )
        manifest_path = bank.save(output_dir)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    payload = {
        "bank_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "object_classes": list(bank.object_classes),
        "bundle_count": len(bundles),
        "dim": bank.dim,
        "model_name": bank.model_name,
        "metric": bank.config.metric.value,
    }
    typer.echo(json.dumps(payload, indent=2))


@bank_app.command("score")
def score_bank_command(
    bank_dir: Annotated[
        Path,
        typer.Option("--bank-dir", help="Persisted memory bank directory containing manifest."),
    ],
    image: Annotated[
        Path,
        typer.Option("--image", help="Path to input RGB image file."),
    ],
    backend: Annotated[
        str,
        typer.Option(
            "--backend", help="Localization backend: oracle, neural_fpn, gdino_sam2, yolo_sam2."
        ),
    ] = LocalizationBackend.ORACLE.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional checkpoint path for localization backend."),
    ] = None,
    graph: Annotated[
        Path | None,
        typer.Option("--graph", help="Ground-truth HierarchyGraph JSON required for oracle."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir", help="Optional directory to write scored graphs and heatmaps."
        ),
    ] = None,
    inline_vectors: Annotated[
        bool,
        typer.Option("--inline-vectors/--no-inline-vectors", help="Embed vectors in graph JSON."),
    ] = False,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Score an input image against a persisted FAISS nominal memory bank."""
    try:
        bank = FaissNominalMemoryBank.load(bank_dir)
        emb_cfg = _override_embedding_device(bank.embedding_config, device)
        extractor = HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)

        resolved_loc = LocalizationBackend(backend)
        image_rgb = load_image_file(image, mode="rgb")
        detector = _resolve_detector(
            resolved_loc,
            weights=fpn_weights,
            sam_weights=None,
            graph=graph,
            device=device,
        )
        canvas_size = bank.canvas_size if bank.canvas_size is not None else 256
        scales = bank.tile_scales if bank.tile_scales else (64, 128)
        pipeline_cfg = LocalizationPipelineConfig(
            backend=resolved_loc,
            canonicalize=CanonicalizeConfig(canvas_size=canvas_size),
            tiling=TilingConfig(scales=scales),
        )
        localizer = HierarchicalLocalizer(detector, config=pipeline_cfg)
        scene = localizer.localize_scene(image_rgb, source_image_id=image.stem)

        object_summaries: list[dict[str, object]] = []
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

        for obj in scene.objects:
            bundle, score_res = bank.score_object(obj, extractor)
            scored_graph = bank.attach_scores_to_graph(
                obj.graph,
                score_res,
                bundle=bundle,
                inline_vectors=inline_vectors,
            )
            if output_dir is not None:
                save_graph(scored_graph, output_dir / f"{scored_graph.graph_id}_scored.json")
                if score_res.canonical_score_map is not None:
                    np.save(
                        output_dir / f"{scored_graph.graph_id}_s_mem.npy",
                        score_res.canonical_score_map,
                    )
            object_summaries.append(
                {
                    "graph_id": scored_graph.graph_id,
                    "object_class": scored_graph.object_class,
                    "is_anomalous": score_res.is_anomalous,
                    "parent_score": round(score_res.parent_score.memory_bank_score, 4),
                    "max_node_score": round(score_res.max_node_score, 4),
                    "max_tile_score": round(score_res.max_tile_score, 4),
                }
            )

        summary_payload = {
            "source_image_id": scene.source_image_id,
            "bank_dir": str(bank_dir),
            "object_count": len(object_summaries),
            "objects": object_summaries,
        }
        if output_dir is not None:
            (output_dir / "score_summary.json").write_text(
                json.dumps(summary_payload, indent=2) + "\n",
                encoding="utf-8",
            )
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(summary_payload, indent=2))


def _localize_nominal_dataset(
    dataset_dir: Path,
    *,
    resolved_loc: LocalizationBackend,
    fpn_weights: Path | None,
    canvas_size: int,
    scales: tuple[int, ...],
    device: str,
) -> list[LocalizedObjectResult]:
    samples = list(iter_dataset(dataset_dir, is_anomalous=False, mode="rgb"))
    if not samples:
        samples = list(iter_dataset(dataset_dir, mode="rgb"))
    if not samples:
        msg = f"No samples found in dataset directory '{dataset_dir}'."
        raise ValueError(msg)

    pipeline_cfg = LocalizationPipelineConfig(
        backend=resolved_loc,
        canonicalize=CanonicalizeConfig(canvas_size=canvas_size),
        tiling=TilingConfig(scales=scales),
    )
    shared_detector: RegionDetector | None = None
    if resolved_loc != LocalizationBackend.ORACLE:
        shared_detector = _resolve_detector(
            resolved_loc,
            weights=fpn_weights,
            sam_weights=None,
            graph=None,
            device=device,
        )

    localized_objects: list[LocalizedObjectResult] = []
    for sample in samples:
        detector = (
            OracleMaskDetector.from_graph(sample.record.expected_graph)
            if shared_detector is None
            else shared_detector
        )
        localizer = HierarchicalLocalizer(detector, config=pipeline_cfg)
        scene = localizer.localize_scene(
            sample.image,
            source_image_id=sample.record.sample_id,
        )
        localized_objects.extend(scene.objects)

    if not localized_objects:
        msg = (
            f"No parent objects detected across {len(samples)} sample(s) using backend "
            f"'{resolved_loc.value}'."
        )
        raise ValueError(msg)
    return localized_objects


@jepa_app.command("train")
def train_jepa_command(
    dataset_dir: Annotated[
        Path,
        typer.Option("--dataset-dir", help="Dataset directory containing manifest.json."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory to write jepa_manifest.json & weights."),
    ],
    backend: Annotated[
        str,
        typer.Option("--backend", help="Localization backend: oracle or neural_fpn."),
    ] = LocalizationBackend.ORACLE.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional checkpoint path for neural_fpn."),
    ] = None,
    encoder: Annotated[
        str,
        typer.Option("--encoder", help="Embedding encoder: multiscale_patch or dinov2."),
    ] = EmbeddingBackend.MULTISCALE_PATCH.value,
    dinov2_model: Annotated[
        str,
        typer.Option("--dinov2-model", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Optional local checkpoint path for DINOv2."),
    ] = None,
    pretrained: Annotated[
        bool,
        typer.Option("--pretrained/--no-pretrained", help="Use pretrained DINOv2 weights."),
    ] = False,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    arch: Annotated[
        str,
        typer.Option("--arch", help="JEPA predictor architecture: transformer or mlp."),
    ] = JepaPredictorArch.TRANSFORMER.value,
    epochs: Annotated[
        int,
        typer.Option("--epochs", min=1, max=1000, help="JEPA training epochs."),
    ] = 80,
    canvas_size: Annotated[
        int,
        typer.Option("--canvas-size", min=64, max=2048, help="Canonical parent crop size."),
    ] = 256,
    tile_scales: Annotated[
        str,
        typer.Option("--tile-scales", help="Comma-separated canonical tile sizes (e.g. 64,128)."),
    ] = "64,128",
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Train and calibrate a Pass 2 PyTorch JEPA latent predictor from nominal samples."""
    try:
        resolved_loc = LocalizationBackend(backend)
        resolved_enc = EmbeddingBackend(encoder)
        resolved_arch = JepaPredictorArch(arch)
        scales = _parse_tile_scales(tile_scales)
        localized = _localize_nominal_dataset(
            dataset_dir,
            resolved_loc=resolved_loc,
            fpn_weights=fpn_weights,
            canvas_size=canvas_size,
            scales=scales,
            device=device,
        )
        emb_cfg = EmbeddingConfig(
            backend=resolved_enc,
            dinov2=Dinov2Config(
                model_name=dinov2_model,
                checkpoint_path=checkpoint,
                pretrained=pretrained or checkpoint is not None,
                model_dir=model_dir,
                device=device,
            ),
            multiscale_patch=MultiScalePatchConfig(device=device),
        )
        extractor = HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)
        bundles = [extractor.extract_object(obj) for obj in localized]
        runner, metrics = train_jepa_predictor(
            bundles,
            jepa_config=JepaConfig(arch=resolved_arch, embedding_dim=bundles[0].dim, device=device),
            train_config=JepaTrainConfig(epochs=epochs, device=device),
            embedding_config=emb_cfg,
        )
        manifest_path = runner.save(output_dir)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    payload = metrics.model_dump()
    payload["manifest_path"] = str(manifest_path)
    typer.echo(json.dumps(payload, indent=2))


@jepa_app.command("score")
def score_jepa_command(
    jepa_dir: Annotated[
        Path,
        typer.Option("--jepa-dir", help="Persisted JEPA directory containing jepa_manifest.json."),
    ],
    image: Annotated[
        Path,
        typer.Option("--image", help="Path to input RGB image file."),
    ],
    backend: Annotated[
        str,
        typer.Option(
            "--backend", help="Localization backend: oracle, neural_fpn, gdino_sam2, yolo_sam2."
        ),
    ] = LocalizationBackend.ORACLE.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional checkpoint path for localization backend."),
    ] = None,
    graph: Annotated[
        Path | None,
        typer.Option("--graph", help="Ground-truth HierarchyGraph JSON required for oracle."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Optional directory to write scored graphs & JEPA maps."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Score an input image against a persisted Pass 2 JEPA latent predictor."""
    try:
        jepa_runner = JepaPredictorRunner.load(jepa_dir, device=device)
        base_emb_cfg = jepa_runner.manifest.embedding_config or EmbeddingConfig()
        emb_cfg = _override_embedding_device(base_emb_cfg, device)
        extractor = HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)

        resolved_loc = LocalizationBackend(backend)
        image_rgb = load_image_file(image, mode="rgb")
        detector = _resolve_detector(
            resolved_loc,
            weights=fpn_weights,
            sam_weights=None,
            graph=graph,
            device=device,
        )
        localizer = HierarchicalLocalizer(
            detector,
            config=LocalizationPipelineConfig(backend=resolved_loc),
        )
        scene = localizer.localize_scene(image_rgb, source_image_id=image.stem)

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
        object_summaries: list[dict[str, object]] = []
        for obj in scene.objects:
            _, res = jepa_runner.score_object(obj, extractor)
            scored_graph = jepa_runner.attach_residuals_to_graph(obj.graph, res)
            if output_dir is not None:
                save_graph(scored_graph, output_dir / f"{scored_graph.graph_id}_jepa.json")
                if res.canonical_jepa_map is not None:
                    np.save(
                        output_dir / f"{scored_graph.graph_id}_s_jepa.npy",
                        res.canonical_jepa_map,
                    )
            object_summaries.append(
                {
                    "graph_id": scored_graph.graph_id,
                    "object_class": scored_graph.object_class,
                    "is_anomalous": res.is_anomalous,
                    "max_jepa_score": round(res.max_jepa_score, 4),
                    "mean_jepa_score": round(res.mean_jepa_score, 4),
                }
            )
        summary_payload = {
            "source_image_id": scene.source_image_id,
            "jepa_dir": str(jepa_dir),
            "object_count": len(object_summaries),
            "objects": object_summaries,
        }
        if output_dir is not None:
            (output_dir / "jepa_score_summary.json").write_text(
                json.dumps(summary_payload, indent=2) + "\n",
                encoding="utf-8",
            )
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(summary_payload, indent=2))


@pipeline_app.command("build")
def build_pipeline_command(
    dataset_dir: Annotated[
        Path,
        typer.Option("--dataset-dir", help="Dataset directory containing manifest.json."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory to write unified Pass 2 pipeline bundle."),
    ],
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help="Localization backend: oracle, neural_fpn, gdino_sam2, or yolo_sam2.",
        ),
    ] = LocalizationBackend.ORACLE.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional checkpoint path for neural_fpn."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional local YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional local SAM 2 weights path."),
    ] = None,
    parent_prompts: Annotated[
        str | None,
        typer.Option("--parent-prompts", help="Comma-separated GDINO parent prompts."),
    ] = None,
    child_prompts: Annotated[
        str | None,
        typer.Option("--child-prompts", help="Comma-separated GDINO child prompts."),
    ] = None,
    encoder: Annotated[
        str,
        typer.Option("--encoder", help="Embedding encoder: multiscale_patch or dinov2."),
    ] = EmbeddingBackend.MULTISCALE_PATCH.value,
    dinov2_model: Annotated[
        str,
        typer.Option("--dinov2-model", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Optional local checkpoint path for DINOv2."),
    ] = None,
    pretrained: Annotated[
        bool,
        typer.Option("--pretrained/--no-pretrained", help="Use pretrained DINOv2 weights."),
    ] = False,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    jepa_epochs: Annotated[
        int,
        typer.Option("--jepa-epochs", min=1, max=1000, help="JEPA training epochs."),
    ] = 80,
    canvas_size: Annotated[
        int,
        typer.Option("--canvas-size", min=64, max=2048, help="Canonical parent crop size."),
    ] = 256,
    tile_scales: Annotated[
        str,
        typer.Option("--tile-scales", help="Comma-separated canonical tile sizes (e.g. 64,128)."),
    ] = "64,128",
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
    mem_trigger: Annotated[
        float | None,
        typer.Option("--mem-trigger", help="Optional override for global memory bank trigger."),
    ] = None,
    calibrate_thresholds: Annotated[
        bool,
        typer.Option(
            "--calibrate-thresholds/--no-calibrate-thresholds",
            help="Calibrate per-category operating thresholds from golden holdout.",
        ),
    ] = False,
    target_fpr: Annotated[
        float,
        typer.Option("--target-fpr", min=0.001, max=0.49, help="Target FPR for calibration."),
    ] = 0.05,
) -> None:
    """Fit and persist a unified Pass 2 pipeline (memory bank + JEPA + structural model)."""
    try:
        resolved_loc = LocalizationBackend(backend)
        resolved_enc = EmbeddingBackend(encoder)
        scales = _parse_tile_scales(tile_scales)
        localized = _localize_nominal_dataset(
            dataset_dir,
            resolved_loc=resolved_loc,
            fpn_weights=(
                yolo_weights if resolved_loc == LocalizationBackend.YOLO_SAM2 else fpn_weights
            ),
            canvas_size=canvas_size,
            scales=scales,
            device=device,
        )
        emb_cfg = EmbeddingConfig(
            backend=resolved_enc,
            dinov2=Dinov2Config(
                model_name=dinov2_model,
                checkpoint_path=checkpoint,
                pretrained=pretrained or checkpoint is not None,
                model_dir=model_dir,
                device=device,
            ),
            multiscale_patch=MultiScalePatchConfig(device=device),
        )
        fused_cfg = (
            FusedScorerConfig(mem_trigger=mem_trigger)
            if mem_trigger is not None
            else FusedScorerConfig()
        )
        fit_objs = localized
        cal_objs: list[LocalizedObjectResult] = []
        if calibrate_thresholds and len(localized) >= 6:
            by_cls: dict[str, list[LocalizedObjectResult]] = {}
            for obj in localized:
                by_cls.setdefault(obj.graph.object_class, []).append(obj)
            fit_objs = []
            for objs in by_cls.values():
                if len(objs) >= 6:
                    n_cal = max(2, min(len(objs) - 3, round(0.25 * len(objs))))
                    fit_objs.extend(objs[:-n_cal])
                    cal_objs.extend(objs[-n_cal:])
                else:
                    fit_objs.extend(objs)

        pipeline, jepa_metrics = Pass2AnomalyPipeline.fit_from_localized(
            fit_objs,
            embedding_config=emb_cfg,
            jepa_train_config=JepaTrainConfig(epochs=jepa_epochs, device=device),
            fused_config=fused_cfg,
        )
        calibrated_cats: dict[str, object] = {}
        if calibrate_thresholds and cal_objs:
            raw_cal = pipeline.calibrate_from_localized(
                cal_objs,
                cal_config=OperatingCalibrationConfig(target_fpr=target_fpr),
            )
            calibrated_cats = {k: v.model_dump() for k, v in raw_cal.items()}
        manifest_path = pipeline.save(output_dir)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    payload = {
        "pipeline_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "bundle_id": pipeline.bundle_id,
        "object_classes": list(pipeline.memory_bank.object_classes),
        "object_count": len(localized),
        "calibrated_categories": calibrated_cats,
        "jepa_metrics": jepa_metrics.model_dump(),
    }
    typer.echo(json.dumps(payload, indent=2))


@pipeline_app.command("verify")
def verify_pipeline_command(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Persisted Pass 2 pipeline directory to verify."),
    ],
    require_checksums: Annotated[
        bool,
        typer.Option(
            "--require-checksums/--allow-legacy",
            help="Fail if manifest does not record SHA-256 file_checksums.",
        ),
    ] = True,
) -> None:
    """Verify SHA-256 checksum integrity of a persisted Pass 2 pipeline bundle."""
    try:
        verified, checksums = verify_pipeline_bundle(
            model_dir,
            require_checksums=require_checksums,
        )
    except (BundleIntegrityError, FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            {
                "model_dir": str(model_dir),
                "verified": verified,
                "file_count": len(checksums),
            },
            indent=2,
        )
    )


@app.command("inspect")
def inspect_command(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Persisted Pass 2 pipeline directory."),
    ],
    image: Annotated[
        Path,
        typer.Option("--image", help="Path to input RGB image file."),
    ],
    backend: Annotated[
        str,
        typer.Option(
            "--backend", help="Localization backend: oracle, neural_fpn, gdino_sam2, yolo_sam2."
        ),
    ] = LocalizationBackend.ORACLE.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional checkpoint path for localization backend."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional local YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional local SAM 2 weights path."),
    ] = None,
    model_dir_weights: Annotated[
        Path,
        typer.Option(
            "--weights-model-dir", help="Local directory containing mounted /models weights."
        ),
    ] = Path("/models"),
    parent_prompts: Annotated[
        str | None,
        typer.Option("--parent-prompts", help="Comma-separated GDINO parent prompts."),
    ] = None,
    child_prompts: Annotated[
        str | None,
        typer.Option("--child-prompts", help="Comma-separated GDINO child prompts."),
    ] = None,
    graph: Annotated[
        Path | None,
        typer.Option("--graph", help="Ground-truth HierarchyGraph JSON required for oracle."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Optional directory to write graphs & overlays."),
    ] = None,
    save_overlay: Annotated[
        bool,
        typer.Option(
            "--save-overlay/--no-save-overlay", help="Render spatial residual overlay PNG."
        ),
    ] = True,
    save_panel: Annotated[
        bool,
        typer.Option("--save-panel/--no-save-panel", help="Render canonical 4-panel strip PNG."),
    ] = False,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
    onnx_dir: Annotated[
        Path | None,
        typer.Option("--onnx-dir", help="Optional ONNX directory for dense visual encoder."),
    ] = None,
    verify_checksums: Annotated[
        bool,
        typer.Option(
            "--verify-checksums/--no-verify-checksums",
            help="Verify SHA-256 bundle checksums before loading.",
        ),
    ] = True,
) -> None:
    """Run end-to-end Pass 2 fused micro-anomaly inspection on an input image."""
    try:
        pipeline = Pass2AnomalyPipeline.load(
            model_dir,
            device=device,
            verify_checksums=verify_checksums,
            onnx_dir=onnx_dir,
        )
        resolved_loc = LocalizationBackend(backend)
        image_rgb = load_image_file(image, mode="rgb")
        chosen_w = yolo_weights if resolved_loc == LocalizationBackend.YOLO_SAM2 else fpn_weights
        detector = _resolve_detector(
            resolved_loc,
            weights=chosen_w,
            sam_weights=sam_weights,
            graph=graph,
            device=device,
            model_dir=model_dir_weights,
            parent_prompts=_parse_csv_strings(parent_prompts),
            child_prompts=_parse_csv_strings(child_prompts),
        )
        localizer = HierarchicalLocalizer(
            detector,
            config=LocalizationPipelineConfig(
                backend=resolved_loc,
                canonicalize=CanonicalizeConfig(canvas_size=pipeline.canvas_size),
                tiling=TilingConfig(scales=pipeline.tile_scales or (64, 128)),
            ),
        )
        localized_list, fused_list = pipeline.inspect_scene(
            image_rgb,
            localizer,
            source_image_id=image.stem,
        )
        summary_payload = dict(summarize_fused_results(fused_list))
        summary_payload["source_image_id"] = image.stem
        summary_payload["model_dir"] = str(model_dir)

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            for loc, res in zip(localized_list, fused_list, strict=True):
                save_graph(res.graph, output_dir / f"{res.graph.graph_id}_inspected.json")
                if save_panel:
                    panel = render_canonical_diagnostic_panel(loc, res)
                    save_overlay_rgb(panel, output_dir / f"{res.graph.graph_id}_panel.png")
            if save_overlay:
                overlay = render_scene_overlay(
                    image_rgb,
                    fused_list,
                    parent_masks=[loc.parent_mask for loc in localized_list],
                )
                save_overlay_rgb(overlay, output_dir / f"{image.stem}_overlay.png")
            (output_dir / "inspect_summary.json").write_text(
                json.dumps(summary_payload, indent=2) + "\n",
                encoding="utf-8",
            )
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(summary_payload, indent=2))


@app.command("benchmark")
def benchmark_command(
    mode: Annotated[
        str,
        typer.Option(
            "--mode", help="Benchmark mode: synthetic, stress, multi_object, dataset, all."
        ),
    ] = BenchmarkMode.ALL.value,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help="Localization backend: oracle, neural_fpn, gdino_sam2, yolo_sam2.",
        ),
    ] = LocalizationBackend.ORACLE.value,
    encoder: Annotated[
        str,
        typer.Option("--encoder", help="Embedding encoder: multiscale_patch or dinov2."),
    ] = EmbeddingBackend.MULTISCALE_PATCH.value,
    dinov2_model: Annotated[
        str,
        typer.Option("--dinov2-model", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    dinov2_pretrained: Annotated[
        bool,
        typer.Option(
            "--dinov2-pretrained/--no-dinov2-pretrained",
            help="Load pretrained DINOv2 weights (from --model-dir or --dinov2-checkpoint).",
        ),
    ] = False,
    dinov2_checkpoint: Annotated[
        Path | None,
        typer.Option("--dinov2-checkpoint", help="Optional local checkpoint path for DINOv2."),
    ] = None,
    dinov2_input_size: Annotated[
        int,
        typer.Option("--dinov2-input-size", min=56, max=1024, help="DINOv2 input image size."),
    ] = 224,
    dinov2_layers: Annotated[
        str | None,
        typer.Option(
            "--dinov2-layers",
            help="Optional comma-separated intermediate block indices (e.g. -4,-1).",
        ),
    ] = None,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    local_files_only: Annotated[
        bool,
        typer.Option(
            "--local-files-only/--allow-download",
            help="Restrict pretrained model loading strictly to local files.",
        ),
    ] = True,
    fpn_epochs: Annotated[
        int,
        typer.Option("--fpn-epochs", min=1, max=200, help="NeuralFpn training epochs."),
    ] = 32,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional pre-trained NeuralFpn checkpoint."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional local YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional local SAM 2 weights path."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Dataset directory for dataset/all benchmark modes."),
    ] = None,
    category: Annotated[
        str | None,
        typer.Option("--category", help="Optional single category filter for dataset mode."),
    ] = None,
    parent_prompts: Annotated[
        str | None,
        typer.Option("--parent-prompts", help="Comma-separated GDINO parent prompts."),
    ] = None,
    child_prompts: Annotated[
        str | None,
        typer.Option("--child-prompts", help="Comma-separated GDINO child prompts."),
    ] = None,
    save_overlays_dir: Annotated[
        Path | None,
        typer.Option(
            "--save-overlays-dir",
            help="Optional directory to save overlay & panel PNGs during benchmark.",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Optional directory to write JSON & Markdown reports."),
    ] = None,
    image_size: Annotated[
        int,
        typer.Option("--image-size", min=256, max=2048, help="Synthetic benchmark image size."),
    ] = 512,
    canvas_size: Annotated[
        int,
        typer.Option("--canvas-size", min=64, max=1024, help="Canonical parent canvas size."),
    ] = 256,
    jepa_epochs: Annotated[
        int,
        typer.Option("--jepa-epochs", min=5, max=500, help="JEPA training epochs."),
    ] = 80,
    run_ablation: Annotated[
        bool,
        typer.Option("--ablation/--no-ablation", help="Run single-modality ablation table."),
    ] = True,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
    mem_trigger: Annotated[
        float | None,
        typer.Option("--mem-trigger", help="Optional override for global memory bank trigger."),
    ] = None,
    calibrate_thresholds: Annotated[
        bool,
        typer.Option(
            "--calibrate-thresholds/--no-calibrate-thresholds",
            help="Calibrate per-category operating thresholds from disjoint golden holdout.",
        ),
    ] = False,
    target_fpr: Annotated[
        float,
        typer.Option("--target-fpr", min=0.001, max=0.49, help="Target FPR for calibration."),
    ] = 0.05,
    cuda_precision: Annotated[
        str,
        typer.Option("--cuda-precision", help="CUDA AMP precision: fp16, bf16, or fp32."),
    ] = "fp16",
    compile_model: Annotated[
        bool,
        typer.Option("--compile/--no-compile", help="Enable torch.compile with eager fallback."),
    ] = False,
) -> None:
    """Run Pass 2 vs. Pass 1 benchmarks across synthetic, stress, multi-object, and /data."""
    try:
        if cuda_precision not in ("fp16", "bf16", "fp32"):
            msg = f"Invalid --cuda-precision: {cuda_precision!r} (expected fp16, bf16, or fp32)."
            raise ValueError(msg)
        parsed_layers: tuple[int, ...] | None = None
        if dinov2_layers:
            parsed_layers = tuple(
                int(tok.strip()) for tok in dinov2_layers.split(",") if tok.strip()
            )
        cfg = BenchmarkConfig(
            mode=BenchmarkMode(mode),
            backend=LocalizationBackend(backend),
            encoder=EmbeddingBackend(encoder),
            dinov2_model=dinov2_model,
            dinov2_pretrained=dinov2_pretrained or dinov2_checkpoint is not None,
            dinov2_local_files_only=local_files_only,
            dinov2_checkpoint=dinov2_checkpoint,
            dinov2_input_size=dinov2_input_size,
            dinov2_feature_layers=parsed_layers,
            model_dir=model_dir,
            fpn_weights=fpn_weights,
            yolo_weights=yolo_weights,
            sam_weights=sam_weights,
            image_size=image_size,
            canvas_size=canvas_size,
            jepa_epochs=jepa_epochs,
            fpn_epochs=fpn_epochs,
            run_ablation=run_ablation,
            category=category,
            save_overlays_dir=save_overlays_dir,
            parent_prompts=_parse_csv_strings(parent_prompts),
            child_prompts=_parse_csv_strings(child_prompts),
            mem_trigger_override=mem_trigger,
            calibrate_thresholds=calibrate_thresholds,
            calibration_target_fpr=target_fpr,
            cuda_precision=cuda_precision,  # type: ignore[arg-type]
            compile_model=compile_model,
            device=device,
        )
        report = run_benchmark(cfg, data_dir=data_dir)
        if output_dir is not None:
            save_benchmark_report(report, output_dir)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(report.model_dump_json(indent=2))


@models_app.command("cache-dinov2")
def cache_dinov2_command(
    model_name: Annotated[
        str,
        typer.Option("--model-name", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Target directory to store cached .pt state dict."),
    ] = Path("/models"),
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Re-download even if cached file exists."),
    ] = False,
) -> None:
    """Download a pretrained DINOv2 checkpoint once for offline /models:ro runs."""
    try:
        out_path = cache_dinov2_weights(model_name, output_dir, overwrite=overwrite)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({"model_name": model_name, "checkpoint_path": str(out_path)}, indent=2))


@models_app.command("cache-gdino-sam2")
def cache_gdino_sam2_command(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Target directory to store cached HF model dirs."),
    ] = Path("/models"),
    detector_model_id: Annotated[
        str,
        typer.Option("--detector-model-id", help="Hugging Face Grounding DINO model ID."),
    ] = "IDEA-Research/grounding-dino-tiny",
    sam_model_id: Annotated[
        str,
        typer.Option("--sam-model-id", help="Hugging Face SAM 2 model ID."),
    ] = "facebook/sam2.1-hiera-tiny",
) -> None:
    """Download Grounding DINO + SAM 2 weights once for offline /models:ro runs."""
    try:
        det_dir, sam_dir = cache_gdino_sam2_weights(
            output_dir,
            detector_model_id=detector_model_id,
            sam_model_id=sam_model_id,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            {
                "detector_dir": str(det_dir),
                "sam_dir": str(sam_dir),
            },
            indent=2,
        )
    )


@models_app.command("cache-yolo")
def cache_yolo_command(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Target directory to store cached YOLO weights."),
    ] = Path("/models"),
    yolo_model: Annotated[
        str,
        typer.Option("--yolo-model", help="Ultralytics YOLO weight filename."),
    ] = "yolo11n-seg.pt",
    sam2_model: Annotated[
        str | None,
        typer.Option("--sam2-model", help="Optional Ultralytics SAM 2 weight filename."),
    ] = None,
) -> None:
    """Download Ultralytics YOLO (and optional SAM 2) weights for offline /models:ro runs."""
    try:
        yolo_path, sam_path = cache_yolo_weights(
            output_dir,
            yolo_model=yolo_model,
            sam2_model=sam2_model,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            {
                "yolo_weights": str(yolo_path),
                "sam2_weights": str(sam_path) if sam_path is not None else None,
            },
            indent=2,
        )
    )


@models_app.command("export-onnx")
def export_onnx_command(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Target directory for dinov2.onnx + manifest."),
    ],
    model_name: Annotated[
        str,
        typer.Option("--model-name", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    input_size: Annotated[
        int,
        typer.Option("--input-size", min=56, max=1024, help="Input resolution divisible by 14."),
    ] = 224,
    dinov2_layers: Annotated[
        str | None,
        typer.Option("--dinov2-layers", help="Optional intermediate layers (e.g. -4,-1)."),
    ] = "-4,-1",
    pretrained: Annotated[
        bool,
        typer.Option("--pretrained/--no-pretrained", help="Load cached pretrained weights."),
    ] = True,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Directory containing cached DINOv2 weights."),
    ] = Path("/models"),
    opset_version: Annotated[
        int,
        typer.Option("--opset", min=11, max=22, help="ONNX opset version."),
    ] = 17,
    verify_parity: Annotated[
        bool,
        typer.Option("--verify-parity/--no-verify-parity", help="Verify ORT vs PyTorch parity."),
    ] = True,
) -> None:
    """Export a DINOv2 encoder (single or multi-layer) to ONNX Runtime format."""
    from hfor.embeddings.encoders import TimmDinov2Encoder

    try:
        parsed_layers: tuple[int, ...] | None = None
        if dinov2_layers:
            parsed_layers = tuple(
                int(tok.strip()) for tok in dinov2_layers.split(",") if tok.strip()
            )
        enc = TimmDinov2Encoder(
            Dinov2Config(
                model_name=model_name,
                input_size=input_size,
                feature_layers=parsed_layers,
                pretrained=pretrained,
                model_dir=model_dir,
                local_files_only=True,
                device="cpu",
            )
        )
        onnx_path, manifest = export_dinov2_onnx(
            enc,
            output_dir,
            opset_version=opset_version,
            verify_parity=verify_parity,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    payload = manifest.model_dump()
    payload["onnx_path"] = str(onnx_path)
    typer.echo(json.dumps(payload, indent=2))


@app.command("serve")
def serve_command(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Persisted Pass 2 pipeline bundle directory."),
    ],
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="Bind port.")] = 8000,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Localization backend: neural_fpn, gdino_sam2, yolo_sam2."),
    ] = LocalizationBackend.NEURAL_FPN.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional NeuralFpn checkpoint path."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional SAM 2 weights path."),
    ] = None,
    model_cache_dir: Annotated[
        Path,
        typer.Option("--weights-model-dir", help="Local cache dir for pretrained weights."),
    ] = Path("/models"),
    onnx_dir: Annotated[
        Path | None,
        typer.Option("--onnx-dir", help="Optional ONNX directory for dense visual encoder."),
    ] = None,
    verify_checksums: Annotated[
        bool,
        typer.Option(
            "--verify-checksums/--no-verify-checksums",
            help="Verify SHA-256 bundle checksums on startup.",
        ),
    ] = True,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Start the stateless FastAPI Pass 2 HTTP inspection service."""
    import uvicorn

    try:
        cfg = ServingConfig(
            model_dir=model_dir,
            onnx_dir=onnx_dir,
            backend=LocalizationBackend(backend),
            fpn_weights=fpn_weights,
            yolo_weights=yolo_weights,
            sam_weights=sam_weights,
            model_cache_dir=model_cache_dir,
            verify_checksums=verify_checksums,
            device=device,
        )
        fastapi_app = create_app(cfg)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    uvicorn.run(fastapi_app, host=host, port=port)


@app.command("worker")
def worker_command(
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Persisted Pass 2 pipeline bundle directory."),
    ],
    input_dir: Annotated[
        Path,
        typer.Option("--input-dir", help="Input directory containing images to inspect."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Output directory for atomic JSON/PNG artifacts."),
    ],
    backend: Annotated[
        str,
        typer.Option("--backend", help="Localization backend: neural_fpn, gdino_sam2, yolo_sam2."),
    ] = LocalizationBackend.NEURAL_FPN.value,
    fpn_weights: Annotated[
        Path | None,
        typer.Option("--fpn-weights", help="Optional NeuralFpn checkpoint path."),
    ] = None,
    yolo_weights: Annotated[
        Path | None,
        typer.Option("--yolo-weights", help="Optional YOLO weights path."),
    ] = None,
    sam_weights: Annotated[
        Path | None,
        typer.Option("--sam-weights", help="Optional SAM 2 weights path."),
    ] = None,
    model_cache_dir: Annotated[
        Path,
        typer.Option("--weights-model-dir", help="Local cache dir for pretrained weights."),
    ] = Path("/models"),
    onnx_dir: Annotated[
        Path | None,
        typer.Option("--onnx-dir", help="Optional ONNX directory for dense visual encoder."),
    ] = None,
    save_overlays: Annotated[
        bool,
        typer.Option("--save-overlays/--no-save-overlays", help="Save overlay PNG per image."),
    ] = False,
    save_panels: Annotated[
        bool,
        typer.Option("--save-panels/--no-save-panels", help="Save diagnostic panel PNG."),
    ] = False,
    once: Annotated[
        bool,
        typer.Option("--once/--watch", help="Run a single pass or poll continuously."),
    ] = True,
    poll_interval: Annotated[
        float,
        typer.Option("--poll-interval", min=0.1, max=3600.0, help="Watch polling interval (sec)."),
    ] = 2.0,
    verify_checksums: Annotated[
        bool,
        typer.Option(
            "--verify-checksums/--no-verify-checksums",
            help="Verify SHA-256 bundle checksums on startup.",
        ),
    ] = True,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Run the idempotent batch directory Pass 2 inspection worker."""
    try:
        resolved_dev = detect_device(prefer_cuda=(device != "cpu")).selected_device
        if device != "auto":
            resolved_dev = device
        pipeline = Pass2AnomalyPipeline.load(
            model_dir,
            device=resolved_dev,
            verify_checksums=verify_checksums,
            onnx_dir=onnx_dir,
        )
        cfg = ServingConfig(
            model_dir=model_dir,
            onnx_dir=onnx_dir,
            backend=LocalizationBackend(backend),
            fpn_weights=fpn_weights,
            yolo_weights=yolo_weights,
            sam_weights=sam_weights,
            model_cache_dir=model_cache_dir,
            verify_checksums=verify_checksums,
            device=resolved_dev,
        )
        localizer = build_serving_localizer(
            cfg,
            canvas_size=pipeline.canvas_size,
            tile_scales=pipeline.tile_scales or (64, 128),
            resolved_device=resolved_dev,
        )
        worker = BatchInspectionWorker(
            pipeline,
            localizer,
            input_dir=input_dir,
            output_dir=output_dir,
            save_overlays=save_overlays,
            save_panels=save_panels,
        )
        report = worker.run_once() if once else worker.watch(poll_interval_seconds=poll_interval)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(report.model_dump_json(indent=2))


@app.command("benchmark-accel")
def benchmark_accel_command(
    model_name: Annotated[
        str,
        typer.Option("--model-name", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    input_size: Annotated[
        int,
        typer.Option("--input-size", min=56, max=1024, help="DINOv2 input image size."),
    ] = 224,
    dinov2_layers: Annotated[
        str | None,
        typer.Option("--dinov2-layers", help="Optional intermediate layers (e.g. -4,-1)."),
    ] = "-4,-1",
    pretrained: Annotated[
        bool,
        typer.Option("--pretrained/--no-pretrained", help="Use cached pretrained DINOv2 weights."),
    ] = False,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
    warmup_iters: Annotated[
        int,
        typer.Option("--warmup", min=0, max=50, help="Warmup iterations per backend."),
    ] = 2,
    measure_iters: Annotated[
        int,
        typer.Option("--iters", min=1, max=100, help="Measured iterations per backend."),
    ] = 6,
    include_compile: Annotated[
        bool,
        typer.Option("--compile/--no-compile", help="Include torch.compile benchmark row."),
    ] = False,
    include_onnx: Annotated[
        bool,
        typer.Option("--onnx/--no-onnx", help="Include ONNX Runtime CPU benchmark row."),
    ] = True,
    onnx_dir: Annotated[
        Path | None,
        typer.Option("--onnx-dir", help="Optional pre-exported ONNX directory."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Optional directory for JSON & Markdown reports."),
    ] = None,
) -> None:
    """Profile Pass 2 embedding extraction across batching, AMP, torch.compile, and ORT."""
    try:
        parsed_layers: tuple[int, ...] | None = None
        if dinov2_layers:
            parsed_layers = tuple(
                int(tok.strip()) for tok in dinov2_layers.split(",") if tok.strip()
            )
        report = run_acceleration_benchmark(
            model_name=model_name,
            input_size=input_size,
            feature_layers=parsed_layers,
            pretrained=pretrained,
            model_dir=model_dir,
            device=device,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            include_compile=include_compile,
            include_onnx=include_onnx,
            onnx_dir=onnx_dir,
        )
        if output_dir is not None:
            save_acceleration_report(report, output_dir)
    except (FileNotFoundError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(report.model_dump_json(indent=2))


@app.command("benchmark-compare")
def benchmark_compare_command(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory to write comparative JSON & Markdown."),
    ] = Path("/tmp/hfor_benchmark_matrix"),
    mode: Annotated[
        str,
        typer.Option("--mode", help="Benchmark mode for every matrix entry."),
    ] = BenchmarkMode.ALL.value,
    include_dinov2: Annotated[
        bool,
        typer.Option("--include-dinov2/--no-dinov2", help="Include DINOv2 ViT-S/14 entries."),
    ] = True,
    dinov2_pretrained: Annotated[
        bool,
        typer.Option(
            "--dinov2-pretrained/--no-dinov2-pretrained",
            help="Use pretrained DINOv2 weights from --model-dir.",
        ),
    ] = True,
    dinov2_model: Annotated[
        str,
        typer.Option("--dinov2-model", help="timm DINOv2 model identifier."),
    ] = "vit_small_patch14_dinov2.lvd142m",
    dinov2_input_size: Annotated[
        int,
        typer.Option("--dinov2-input-size", min=56, max=1024, help="DINOv2 input image size."),
    ] = 224,
    dinov2_layers: Annotated[
        str | None,
        typer.Option(
            "--dinov2-layers",
            help="Optional comma-separated intermediate block indices (e.g. -4,-1).",
        ),
    ] = None,
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Local directory containing mounted /models weights."),
    ] = Path("/models"),
    include_fpn: Annotated[
        bool,
        typer.Option("--include-fpn/--no-fpn", help="Include neural_fpn entries."),
    ] = True,
    image_size: Annotated[
        int,
        typer.Option("--image-size", min=256, max=2048, help="Synthetic image size."),
    ] = 512,
    canvas_size: Annotated[
        int,
        typer.Option("--canvas-size", min=64, max=1024, help="Canonical parent canvas size."),
    ] = 256,
    jepa_epochs: Annotated[
        int,
        typer.Option("--jepa-epochs", min=5, max=500, help="JEPA training epochs."),
    ] = 80,
    fpn_epochs: Annotated[
        int,
        typer.Option("--fpn-epochs", min=1, max=200, help="NeuralFpn training epochs."),
    ] = 32,
    device: Annotated[
        str,
        typer.Option("--device", help="Target PyTorch device: auto, cpu, or cuda:0."),
    ] = "auto",
) -> None:
    """Run the Phase 5 comparative benchmark matrix across localizers and encoders."""
    try:
        parsed_layers: tuple[int, ...] | None = None
        if dinov2_layers:
            parsed_layers = tuple(
                int(tok.strip()) for tok in dinov2_layers.split(",") if tok.strip()
            )
        resolved_mode = BenchmarkMode(mode)
        backends: list[LocalizationBackend] = [LocalizationBackend.ORACLE]
        if include_fpn:
            backends.append(LocalizationBackend.NEURAL_FPN)
        encoders: list[EmbeddingBackend] = [EmbeddingBackend.MULTISCALE_PATCH]
        if include_dinov2:
            encoders.append(EmbeddingBackend.DINOV2)

        configs: list[tuple[str, BenchmarkConfig]] = []
        for b_end in backends:
            for enc in encoders:
                label = f"{b_end.value}+{enc.value}"
                configs.append(
                    (
                        label,
                        BenchmarkConfig(
                            mode=resolved_mode,
                            backend=b_end,
                            encoder=enc,
                            dinov2_model=dinov2_model,
                            dinov2_pretrained=dinov2_pretrained and enc == EmbeddingBackend.DINOV2,
                            dinov2_local_files_only=True,
                            dinov2_input_size=dinov2_input_size,
                            dinov2_feature_layers=parsed_layers,
                            model_dir=model_dir,
                            image_size=image_size,
                            canvas_size=canvas_size,
                            jepa_epochs=jepa_epochs,
                            fpn_epochs=fpn_epochs,
                            device=device,
                        ),
                    )
                )
        report = run_comparative_benchmark(configs)
        json_path, md_path = save_comparative_report(report, output_dir)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, pydantic.ValidationError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "json_path": str(json_path),
                "markdown_path": str(md_path),
                "entries": [e.label for e in report.entries],
            },
            indent=2,
        )
    )
