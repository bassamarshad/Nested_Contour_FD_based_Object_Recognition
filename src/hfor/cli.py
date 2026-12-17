"""CLI entrypoint and runtime health verification for hfor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import cv2
import numpy as np
import pydantic
import scipy
import sklearn
import typer
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from hfor import __version__
from hfor.anomaly import inspect_image
from hfor.benchmark import (
    SyntheticBenchmarkConfig,
    format_benchmark_markdown,
    run_benchmark_suite,
    save_benchmark_report,
)
from hfor.datasets import generate_dataset, load_image_file
from hfor.descriptors import DescriptorConfig
from hfor.extraction import (
    ContourTreeConfig,
    ExtractionConfig,
    PreprocessConfig,
    ThresholdMethod,
    extract_hierarchy_graph,
)
from hfor.models import (
    fit_reference_bank_from_dataset,
    load_reference_bank,
    save_reference_bank,
)
from hfor.schema import SCHEMA_VERSION, DatasetSplit, export_json_schema, save_graph
from hfor.viz import render_anomaly_overlay, save_overlay_image

if TYPE_CHECKING:
    from cv2.typing import MatLike

app = typer.Typer(
    name="hfor",
    help="Hierarchical Feature Object Recognition & Micro-Anomaly Localization (Pass 1).",
    no_args_is_help=True,
)


class HealthReport(BaseModel):
    """Structured runtime diagnostics for the classical hierarchy stack."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "error"]
    package: str
    version: str
    python_version: str
    opencv_version: str
    numpy_version: str
    scipy_version: str
    sklearn_version: str
    pydantic_version: str
    retr_tree_ok: bool
    retr_tree_contours: int
    retr_tree_max_depth: int


def _compute_max_tree_depth(hierarchy: MatLike | None, contour_count: int) -> int:
    """Compute maximum parent-chain depth from OpenCV RETR_TREE hierarchy output."""
    if hierarchy is None or contour_count == 0:
        return 0

    tree = np.asarray(hierarchy, dtype=np.int32)
    max_depth = 0
    for idx in range(contour_count):
        depth = 0
        parent_idx = int(tree[0, idx, 3])
        steps = 0
        while parent_idx >= 0 and steps < contour_count:
            depth += 1
            parent_idx = int(tree[0, parent_idx, 3])
            steps += 1
        if depth > max_depth:
            max_depth = depth
    return max_depth


def run_health_check() -> HealthReport:
    """Verify runtime library imports and a 3-level nested RETR_TREE contour extraction."""
    canvas: NDArray[np.uint8] = np.zeros((128, 128), dtype=np.uint8)
    canvas[16:112, 16:112] = 255
    canvas[36:92, 36:92] = 0
    canvas[48:80, 48:80] = 255

    contours, hierarchy = cv2.findContours(canvas, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = len(contours)
    max_depth = _compute_max_tree_depth(hierarchy, contour_count)
    retr_tree_ok = contour_count == 3 and max_depth == 2

    return HealthReport(
        status="ok" if retr_tree_ok else "error",
        package="hfor",
        version=__version__,
        python_version=sys.version.split()[0],
        opencv_version=str(cv2.__version__),
        numpy_version=str(np.__version__),
        scipy_version=str(scipy.__version__),
        sklearn_version=str(sklearn.__version__),
        pydantic_version=str(pydantic.__version__),
        retr_tree_ok=retr_tree_ok,
        retr_tree_contours=contour_count,
        retr_tree_max_depth=max_depth,
    )


@app.command()
def version() -> None:
    """Print the installed hfor package version."""
    typer.echo(f"hfor {__version__}")


@app.command()
def health() -> None:
    """Run runtime stack and RETR_TREE contour hierarchy diagnostics."""
    report = run_health_check()
    typer.echo(report.model_dump_json(indent=2))
    raise typer.Exit(code=0 if report.status == "ok" else 1)


@app.command(name="schema")
def schema_cmd(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write JSON Schema."),
    ] = None,
) -> None:
    """Emit the canonical HierarchyGraph JSON Schema."""
    payload = json.dumps(export_json_schema(), indent=2, sort_keys=True) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        typer.echo(
            json.dumps(
                {
                    "status": "ok",
                    "schema_version": SCHEMA_VERSION,
                    "output_path": str(output),
                },
                indent=2,
            )
        )
        return
    typer.echo(payload, nl=False)


@app.command(name="generate-dataset")
def generate_dataset_cmd(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Directory where dataset files will be written."),
    ],
    seed: Annotated[
        int,
        typer.Option("--seed", help="Base deterministic RNG seed."),
    ] = 42,
    golden_per_archetype: Annotated[
        int,
        typer.Option(min=1, help="Number of clean golden samples per archetype."),
    ] = 3,
    nominal_per_archetype: Annotated[
        int,
        typer.Option(min=0, help="Number of nominal jittered samples per archetype."),
    ] = 2,
    anomalies_per_type: Annotated[
        int,
        typer.Option(min=0, help="Number of samples per anomaly type and archetype."),
    ] = 1,
) -> None:
    """Generate a deterministic synthetic golden and micro-anomaly dataset."""
    manifest, _ = generate_dataset(
        output_dir=output,
        base_seed=seed,
        golden_per_archetype=golden_per_archetype,
        nominal_per_archetype=nominal_per_archetype,
        anomalies_per_type=anomalies_per_type,
    )
    summary = {
        "dataset_name": manifest.dataset_name,
        "schema_version": manifest.schema_version,
        "output_dir": str(output),
        "manifest_path": str(output / "manifest.json"),
        "base_seed": manifest.base_seed,
        "sample_count": manifest.sample_count,
        "golden_count": manifest.golden_count,
        "nominal_val_count": manifest.nominal_val_count,
        "anomaly_count": manifest.anomaly_count,
    }
    typer.echo(json.dumps(summary, indent=2))


def _resolve_threshold_method(method: str) -> ThresholdMethod:
    """Validate and narrow CLI thresholding method string into ``ThresholdMethod``."""
    if method == "otsu":
        return "otsu"
    if method == "adaptive":
        return "adaptive"
    if method == "fixed":
        return "fixed"
    if method == "canny":
        return "canny"
    msg = f"Unsupported --method '{method}'. Expected one of: otsu, adaptive, fixed, canny."
    raise typer.BadParameter(msg, param_hint="--method")


@app.command(name="extract")
def extract_cmd(
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Input grayscale or color image path."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write HierarchyGraph JSON."),
    ] = None,
    method: Annotated[
        str,
        typer.Option("--method", help="Segmentation method (otsu, adaptive, fixed, canny)."),
    ] = "otsu",
    harmonics: Annotated[
        int,
        typer.Option("--harmonics", min=2, max=64, help="EFD and Persoon-Fu harmonics count."),
    ] = 10,
    concentric_filter: Annotated[
        bool,
        typer.Option(
            "--concentric-filter/--no-concentric-filter",
            help="Collapse concentric duplicate border contours.",
        ),
    ] = True,
    object_class: Annotated[
        str,
        typer.Option("--object-class", help="Optional object class label stored on the graph."),
    ] = "unknown",
) -> None:
    """Extract a pose-canonicalized HierarchyGraph and descriptors from an image."""
    resolved_method = _resolve_threshold_method(method)
    image = load_image_file(input_path)
    resample_points = max(128, 2 * harmonics + 16)
    cfg = ExtractionConfig(
        preprocess=PreprocessConfig(method=resolved_method),
        tree_filter=ContourTreeConfig(concentric_filter_enabled=concentric_filter),
        descriptors=DescriptorConfig(
            efd_harmonics=harmonics,
            persoon_fu_harmonics=harmonics,
            resample_points=resample_points,
        ),
    )
    graph = extract_hierarchy_graph(
        image,
        source_image_id=input_path.stem,
        object_class=object_class,
        config=cfg,
    )
    if output is not None:
        save_graph(graph, output)
        summary = {
            "status": "ok",
            "graph_id": graph.graph_id,
            "output_path": str(output),
            "node_count": len(graph.nodes),
            "max_depth": graph.max_depth,
            "preprocess_method": graph.metadata.get("preprocess_method"),
            "collapsed_concentric_count": graph.metadata.get("collapsed_concentric_count"),
        }
        typer.echo(json.dumps(summary, indent=2))
        return
    typer.echo(graph.model_dump_json(indent=2))


def _resolve_dataset_splits(splits_raw: str) -> tuple[DatasetSplit, ...]:
    """Parse and validate comma-separated ``DatasetSplit`` names."""
    items = [part.strip() for part in splits_raw.split(",") if part.strip()]
    if not items:
        msg = "At least one split must be provided via --splits."
        raise typer.BadParameter(msg, param_hint="--splits")

    resolved: list[DatasetSplit] = []
    for item in items:
        if item == "golden":
            resolved.append("golden")
        elif item == "nominal_val":
            resolved.append("nominal_val")
        elif item == "anomaly_test":
            resolved.append("anomaly_test")
        else:
            msg = (
                f"Unsupported split '{item}'. Expected comma-separated values from: "
                "golden, nominal_val, anomaly_test."
            )
            raise typer.BadParameter(msg, param_hint="--splits")
    return tuple(resolved)


@app.command(name="train-bank")
def train_bank_cmd(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", "-d", help="Dataset directory containing manifest.json."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output path for NominalReferenceBank JSON."),
    ],
    splits: Annotated[
        str,
        typer.Option("--splits", help="Comma-separated nominal dataset splits to fit."),
    ] = "golden,nominal_val",
    method: Annotated[
        str,
        typer.Option("--method", help="Segmentation method (otsu, adaptive, fixed, canny)."),
    ] = "otsu",
    harmonics: Annotated[
        int,
        typer.Option("--harmonics", min=2, max=64, help="EFD and Persoon-Fu harmonics count."),
    ] = 10,
) -> None:
    """Fit and persist a NominalReferenceBank from a nominal synthetic/captured dataset."""
    resolved_splits = _resolve_dataset_splits(splits)
    resolved_method = _resolve_threshold_method(method)
    resample_points = max(128, 2 * harmonics + 16)
    e_cfg = ExtractionConfig(
        preprocess=PreprocessConfig(method=resolved_method),
        descriptors=DescriptorConfig(
            efd_harmonics=harmonics,
            persoon_fu_harmonics=harmonics,
            resample_points=resample_points,
        ),
    )
    bank = fit_reference_bank_from_dataset(
        dataset,
        splits=resolved_splits,
        extraction_config=e_cfg,
    )
    save_reference_bank(bank, output)
    summary = {
        "status": "ok",
        "output_path": str(output),
        "archetypes": list(bank.list_object_classes()),
        "slot_counts": {k: len(v.slots) for k, v in bank.archetypes.items()},
        "sample_counts": {k: v.sample_count for k, v in bank.archetypes.items()},
    }
    typer.echo(json.dumps(summary, indent=2))


@app.command(name="inspect")
def inspect_cmd(
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Input grayscale or color image path."),
    ],
    bank_path: Annotated[
        Path,
        typer.Option("--bank", "-b", help="NominalReferenceBank JSON path."),
    ],
    object_class: Annotated[
        str | None,
        typer.Option("--object-class", help="Optional target object class (auto if omitted)."),
    ] = None,
    output_graph: Annotated[
        Path | None,
        typer.Option("--output-graph", "-g", help="Optional path to write scored HierarchyGraph."),
    ] = None,
    output_overlay: Annotated[
        Path | None,
        typer.Option("--output-overlay", "-v", help="Optional path to write overlay PNG."),
    ] = None,
    output_report: Annotated[
        Path | None,
        typer.Option("--output-report", "-r", help="Optional path to write InspectionReport JSON."),
    ] = None,
    fail_on_anomaly: Annotated[
        bool,
        typer.Option(
            "--fail-on-anomaly/--no-fail-on-anomaly",
            help="Exit with code 2 when an anomaly is detected.",
        ),
    ] = False,
) -> None:
    """Inspect an image against a NominalReferenceBank and localize micro-anomalies."""
    image = load_image_file(input_path)
    bank = load_reference_bank(bank_path)
    report = inspect_image(
        image,
        bank,
        source_image_id=input_path.stem,
        object_class=object_class,
    )

    if output_graph is not None:
        save_graph(report.scored_graph, output_graph)
    if output_overlay is not None:
        overlay = render_anomaly_overlay(image, report)
        save_overlay_image(overlay, output_overlay)
    if output_report is not None:
        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    summary = {
        "status": "anomalous" if report.is_anomalous else "ok",
        "object_class": report.object_class,
        "is_anomalous": report.is_anomalous,
        "max_fused_score": report.max_fused_score,
        "matched_slot_count": report.matched_slot_count,
        "expected_slot_count": report.expected_slot_count,
        "anomaly_count": len(report.localized_regions),
        "anomaly_types": [flag.anomaly_type.value for flag in report.scored_graph.anomaly_summary],
        "output_graph": str(output_graph) if output_graph is not None else None,
        "output_overlay": str(output_overlay) if output_overlay is not None else None,
        "output_report": str(output_report) if output_report is not None else None,
    }
    typer.echo(json.dumps(summary, indent=2))
    if fail_on_anomaly and report.is_anomalous:
        raise typer.Exit(code=2)


def _resolve_benchmark_mode(mode: str) -> Literal["synthetic", "data", "all"]:
    """Validate and narrow CLI benchmark mode string."""
    if mode == "synthetic":
        return "synthetic"
    if mode == "data":
        return "data"
    if mode == "all":
        return "all"
    msg = f"Unsupported --mode '{mode}'. Expected one of: synthetic, data, all."
    raise typer.BadParameter(msg, param_hint="--mode")


@app.command(name="benchmark")
def benchmark_cmd(
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Benchmark mode (synthetic, data, all)."),
    ] = "synthetic",
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", "-d", help="Mounted fixture directory (e.g. /data)."),
    ] = None,
    bank_path: Annotated[
        Path | None,
        typer.Option("--bank", "-b", help="Optional NominalReferenceBank JSON path."),
    ] = None,
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", "-o", help="Optional path to write BenchmarkReport JSON."),
    ] = None,
    output_md: Annotated[
        Path | None,
        typer.Option("--output-md", help="Optional path to write Markdown summary."),
    ] = None,
    train_seed: Annotated[
        int,
        typer.Option("--train-seed", help="Training seed for default synthetic bank."),
    ] = 42,
    eval_seed: Annotated[
        int,
        typer.Option("--eval-seed", help="Disjoint evaluation seed for synthetic split."),
    ] = 1042,
    nominal_per_archetype: Annotated[
        int,
        typer.Option("--nominal-per-archetype", min=1, max=20, help="Eval nominal samples/class."),
    ] = 4,
    anomalies_per_type: Annotated[
        int,
        typer.Option("--anomalies-per-type", min=1, max=10, help="Eval anomalies/type/class."),
    ] = 1,
    include_multi_object: Annotated[
        bool,
        typer.Option(
            "--include-multi-object/--no-multi-object",
            help="Include multi-object scene inspection benchmark.",
        ),
    ] = True,
    include_overlay: Annotated[
        bool,
        typer.Option(
            "--include-overlay/--no-overlay",
            help="Measure overlay rendering latency during synthetic benchmark.",
        ),
    ] = True,
) -> None:
    """Run offline CPU accuracy, localization, and latency benchmarks."""
    resolved_mode = _resolve_benchmark_mode(mode)
    run_syn = resolved_mode in ("synthetic", "all")
    run_data = resolved_mode in ("data", "all")

    if run_data and data_dir is None:
        msg = "--data-dir is required when --mode is 'data' or 'all'."
        raise typer.BadParameter(msg, param_hint="--data-dir")
    if run_syn and train_seed == eval_seed:
        msg = "--train-seed and --eval-seed must differ for disjoint synthetic evaluation."
        raise typer.BadParameter(msg, param_hint="--eval-seed")

    loaded_bank = load_reference_bank(bank_path) if bank_path is not None else None
    syn_cfg = (
        SyntheticBenchmarkConfig(
            train_seed=train_seed,
            eval_seed=eval_seed,
            eval_nominal_per_archetype=nominal_per_archetype,
            eval_anomalies_per_type=anomalies_per_type,
            include_overlay=include_overlay,
        )
        if run_syn
        else None
    )

    report = run_benchmark_suite(
        run_synthetic=run_syn,
        run_multi_object=include_multi_object and run_syn,
        synthetic_config=syn_cfg,
        data_dir=data_dir if run_data else None,
        bank=loaded_bank,
    )

    if output_json is not None:
        save_benchmark_report(report, output_json)
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(format_benchmark_markdown(report) + "\n", encoding="utf-8")

    summary: dict[str, object] = {
        "status": "ok",
        "mode": resolved_mode,
        "output_json": str(output_json) if output_json is not None else None,
        "output_md": str(output_md) if output_md is not None else None,
    }
    if report.synthetic is not None:
        syn = report.synthetic
        summary["synthetic"] = {
            "nominal_samples": syn.nominal_sample_count,
            "anomalous_samples": syn.anomalous_sample_count,
            "true_positive_rate": round(syn.true_positive_rate, 4),
            "false_positive_rate": round(syn.false_positive_rate, 4),
            "f1_score": round(syn.f1_score, 4),
            "archetype_accuracy": round(syn.archetype_accuracy, 4),
            "warm_mean_ms": round(syn.latency.total_warm.mean_ms, 3),
            "cold_mean_ms": round(syn.latency.cold_sample_mean_ms, 3),
            "warm_speedup_factor": round(syn.latency.warm_speedup_factor, 2),
            "throughput_fps": round(syn.latency.throughput_fps, 2),
        }
    if report.multi_object is not None:
        mo = report.multi_object
        summary["multi_object"] = {
            "scene_count": mo.scene_count,
            "count_accuracy": round(mo.count_accuracy, 4),
            "class_accuracy": round(mo.class_accuracy, 4),
            "anomaly_detection_accuracy": round(mo.anomaly_detection_accuracy, 4),
            "scene_mean_ms": round(mo.scene_latency.mean_ms, 3),
        }
    if report.data_dir is not None:
        dd = report.data_dir
        summary["data_dir"] = {
            "mode": dd.mode,
            "sample_count": dd.sample_count,
            "anomalous_predicted_count": dd.anomalous_predicted_count,
            "archetype_accuracy": dd.archetype_accuracy,
            "detection_accuracy": dd.detection_accuracy,
            "mean_ms": round(dd.latency.mean_ms, 3),
        }
    typer.echo(json.dumps(summary, indent=2))
