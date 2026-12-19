"""Phase 4 Pass 2 vs. Pass 1 cross-host evaluation and benchmarking suite."""

from __future__ import annotations

from hfor.benchmark.runner import (
    format_benchmark_markdown,
    run_benchmark,
    save_benchmark_report,
)
from hfor.benchmark.types import (
    BenchmarkConfig,
    BenchmarkMode,
    BenchmarkReport,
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
    "LatencyTelemetry",
    "ModalityAblationRow",
    "MultiObjectBenchmarkResult",
    "Pass1BaselineReference",
    "PerAnomalyMetrics",
    "SplitBenchmarkResult",
    "format_benchmark_markdown",
    "run_benchmark",
    "save_benchmark_report",
]
