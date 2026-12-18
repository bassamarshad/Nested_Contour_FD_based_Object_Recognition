"""Hierarchical Feature Object Recognition & Micro-Anomaly Localization (Pass 2)."""

from __future__ import annotations

__version__ = "0.2.0"

from hfor.cli import HealthReport, collect_health_report
from hfor.runtime import DeviceInfo, detect_device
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
    "DeviceInfo",
    "EmbeddingRef",
    "HealthReport",
    "HierarchyGraph",
    "HierarchyNode",
    "JepaResidual",
    "StatisticalScores",
    "__version__",
    "collect_health_report",
    "detect_device",
]
