"""Hierarchical Feature Object Recognition & Micro-Anomaly Localization (Pass 2)."""

from __future__ import annotations

__version__ = "0.2.0"

from hfor.cli import HealthReport, collect_health_report
from hfor.datasets import (
    AssemblyType,
    DatasetSummary,
    GeneratedSample,
    GeneratedScene,
    RenderConfig,
    generate_dataset,
    generate_multi_object_scene,
    generate_sample,
    summarize_dataset,
)
from hfor.runtime import DeviceInfo, detect_device
from hfor.schema.dataset import DatasetManifest, SampleRecord
from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    EmbeddingRef,
    HierarchyGraph,
    HierarchyNode,
    JepaResidual,
    StatisticalScores,
)

__all__ = [
    "SCHEMA_VERSION",
    "AnomalyFlag",
    "AnomalySeverity",
    "AnomalyType",
    "AssemblyType",
    "DatasetManifest",
    "DatasetSummary",
    "DeviceInfo",
    "EmbeddingRef",
    "GeneratedSample",
    "GeneratedScene",
    "HealthReport",
    "HierarchyGraph",
    "HierarchyNode",
    "JepaResidual",
    "RenderConfig",
    "SampleRecord",
    "StatisticalScores",
    "__version__",
    "collect_health_report",
    "detect_device",
    "generate_dataset",
    "generate_multi_object_scene",
    "generate_sample",
    "summarize_dataset",
]
