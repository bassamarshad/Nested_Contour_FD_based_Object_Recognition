"""Phase 4 Pass 2 vs. Pass 1 cross-host evaluation and benchmarking suite."""

from __future__ import annotations

from hfor.benchmark.metrics import (
    compute_mask_dice_iou,
    compute_pixel_aupro,
    compute_roc_auc,
)
from hfor.benchmark.runner import (
    format_benchmark_markdown,
    format_comparative_markdown,
    run_benchmark,
    run_comparative_benchmark,
    save_benchmark_report,
    save_comparative_report,
)
from hfor.benchmark.types import (
    BenchmarkConfig,
    BenchmarkMode,
    BenchmarkReport,
    CategoryBenchmarkMetrics,
    ComparativeBenchmarkEntry,
    ComparativeBenchmarkReport,
    LatencyTelemetry,
    ModalityAblationRow,
    MultiObjectBenchmarkResult,
    Pass1BaselineReference,
    PerAnomalyMetrics,
    SplitBenchmarkResult,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkMode",
    "BenchmarkReport",
    "CategoryBenchmarkMetrics",
    "ComparativeBenchmarkEntry",
    "ComparativeBenchmarkReport",
    "LatencyTelemetry",
    "ModalityAblationRow",
    "MultiObjectBenchmarkResult",
    "Pass1BaselineReference",
    "PerAnomalyMetrics",
    "SplitBenchmarkResult",
    "compute_mask_dice_iou",
    "compute_pixel_aupro",
    "compute_roc_auc",
    "format_benchmark_markdown",
    "format_comparative_markdown",
    "run_benchmark",
    "run_comparative_benchmark",
    "save_benchmark_report",
    "save_comparative_report",
]
