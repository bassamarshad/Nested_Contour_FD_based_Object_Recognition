"""Hierarchical Feature Object Recognition and Micro-Anomaly Localization (Pass 1)."""

from hfor.anomaly import InspectionReport, inspect_graph, inspect_image
from hfor.extraction import extract_all_hierarchy_graphs, extract_hierarchy_graph
from hfor.models import NominalReferenceBank
from hfor.schema.graph import SCHEMA_VERSION
from hfor.viz import render_anomaly_overlay

__version__ = "0.1.0"

__all__ = [
    "SCHEMA_VERSION",
    "InspectionReport",
    "NominalReferenceBank",
    "__version__",
    "extract_all_hierarchy_graphs",
    "extract_hierarchy_graph",
    "inspect_graph",
    "inspect_image",
    "render_anomaly_overlay",
]
