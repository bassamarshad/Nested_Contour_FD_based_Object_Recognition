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
from hfor.datasets import generate_dataset, load_image_file
from hfor.descriptors import DescriptorConfig
from hfor.extraction import (
    ContourTreeConfig,
    ExtractionConfig,
    PreprocessConfig,
    ThresholdMethod,
    extract_hierarchy_graph,
)
from hfor.schema import SCHEMA_VERSION, export_json_schema, save_graph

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
