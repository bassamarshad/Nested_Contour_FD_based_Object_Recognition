"""Hierarchical Feature Object Recognition and Micro-Anomaly Localization (Pass 1)."""

__version__ = "0.1.0"

from hfor.anomaly import (
    BankInspector,
    InspectionReport,
    compile_bank_scorers,
    inspect_graph,
    inspect_image,
    inspect_scene,
)
from hfor.benchmark import BenchmarkReport, run_benchmark_suite
from hfor.extraction import extract_all_hierarchy_graphs, extract_hierarchy_graph
from hfor.models import NominalReferenceBank
from hfor.schema.graph import SCHEMA_VERSION
from hfor.viz import render_anomaly_overlay

__all__ = [
    "SCHEMA_VERSION",
    "BankInspector",
    "BenchmarkReport",
    "InspectionReport",
    "NominalReferenceBank",
    "__version__",
    "compile_bank_scorers",
    "extract_all_hierarchy_graphs",
    "extract_hierarchy_graph",
    "inspect_graph",
    "inspect_image",
    "inspect_scene",
    "render_anomaly_overlay",
    "run_benchmark_suite",
]
