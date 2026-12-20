"""ONNX export, ONNX Runtime dense encoder, and acceleration profiling for Phase 7."""

from __future__ import annotations

from hfor.acceleration.onnx_encoder import OnnxDenseVisualEncoder
from hfor.acceleration.onnx_export import (
    OnnxExportManifest,
    export_dinov2_onnx,
    export_jepa_onnx,
    export_neural_fpn_onnx,
)
from hfor.acceleration.profiler import (
    AccelBenchmarkReport,
    AccelProfileRow,
    format_acceleration_markdown,
    run_acceleration_benchmark,
    save_acceleration_report,
)

__all__ = [
    "AccelBenchmarkReport",
    "AccelProfileRow",
    "OnnxDenseVisualEncoder",
    "OnnxExportManifest",
    "export_dinov2_onnx",
    "export_jepa_onnx",
    "export_neural_fpn_onnx",
    "format_acceleration_markdown",
    "run_acceleration_benchmark",
    "save_acceleration_report",
]
