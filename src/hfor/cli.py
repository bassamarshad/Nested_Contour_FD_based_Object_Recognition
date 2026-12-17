"""CLI entrypoint and runtime health verification for hfor."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
import pydantic
import scipy
import sklearn
import typer
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from hfor import __version__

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
