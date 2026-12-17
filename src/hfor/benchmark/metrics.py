"""Benchmark metric contracts, localization scoring, and report formatting."""

from __future__ import annotations

import os
import platform
import socket
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hfor import __version__
from hfor.anomaly.scorer import LocalizedAnomalyRegion
from hfor.schema.graph import SCHEMA_VERSION, BoundingBox, Point2D


class BenchmarkEnvironment(BaseModel):
    """Host and runtime environment metadata captured alongside benchmark results."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hostname: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    architecture: str = Field(min_length=1)
    python_version: str = Field(min_length=1)
    cpu_count: int = Field(ge=1)
    hfor_version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    timestamp_utc: str = Field(min_length=1)


class LatencyStats(BaseModel):
    """Summary latency distribution in milliseconds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(ge=0)
    mean_ms: float = Field(ge=0.0, allow_inf_nan=False)
    std_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p50_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_ms: float = Field(ge=0.0, allow_inf_nan=False)
    min_ms: float = Field(ge=0.0, allow_inf_nan=False)
    max_ms: float = Field(ge=0.0, allow_inf_nan=False)


class PipelineLatencyBreakdown(BaseModel):
    """Stage-by-stage Pass 1 CPU latency breakdown (warm cached vs. cold uncached)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bank_compile_ms: float = Field(ge=0.0, allow_inf_nan=False)
    extract: LatencyStats
    match_and_score: LatencyStats
    overlay: LatencyStats | None = None
    total_warm: LatencyStats
    cold_sample_mean_ms: float = Field(ge=0.0, allow_inf_nan=False)
    warm_speedup_factor: float = Field(ge=0.0, allow_inf_nan=False)
    throughput_fps: float = Field(ge=0.0, allow_inf_nan=False)


class AnomalyTypeMetrics(BaseModel):
    """Detection and localization metrics aggregated for a single anomaly category."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    anomaly_type: str = Field(min_length=1)
    sample_count: int = Field(ge=0)
    detected_count: int = Field(ge=0)
    exact_type_count: int = Field(ge=0)
    detection_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    exact_type_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    localized_iou_hit_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    localized_center_hit_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    mean_iou: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class SyntheticBenchmarkResult(BaseModel):
    """Disjoint-seed synthetic recognition, anomaly detection, and latency benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_seed: int
    eval_seed: int
    archetypes: tuple[str, ...]
    nominal_sample_count: int = Field(ge=0)
    anomalous_sample_count: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    true_negatives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    false_positive_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    true_positive_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    precision: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    f1_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    archetype_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    nominal_slot_recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    per_anomaly_type: dict[str, AnomalyTypeMetrics]
    latency: PipelineLatencyBreakdown


class MultiObjectBenchmarkResult(BaseModel):
    """Multi-object scene inspection benchmark summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_count: int = Field(ge=0)
    total_objects_expected: int = Field(ge=0)
    total_objects_detected: int = Field(ge=0)
    exact_object_count_scenes: int = Field(ge=0)
    count_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    class_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    anomaly_detection_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    scene_latency: LatencyStats
    per_object_mean_ms: float = Field(ge=0.0, allow_inf_nan=False)


class DataFixtureSampleSummary(BaseModel):
    """Per-file summary emitted when benchmarking a mounted `/data` directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    relpath: str = Field(min_length=1)
    predicted_class: str = Field(min_length=1)
    is_anomalous: bool
    max_fused_score: float = Field(ge=0.0, allow_inf_nan=False)
    matched_slot_count: int = Field(ge=0)
    expected_slot_count: int = Field(ge=1)
    anomaly_types: tuple[str, ...] = ()
    total_ms: float = Field(ge=0.0, allow_inf_nan=False)
    ground_truth_class: str | None = None
    ground_truth_anomalous: bool | None = None
    localized_iou_hit: bool | None = None


class DataDirBenchmarkResult(BaseModel):
    """Summary of evaluating a mounted `/data` directory (manifest or raw images)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_dir: str = Field(min_length=1)
    mode: Literal["manifest", "raw_images"]
    sample_count: int = Field(ge=0)
    anomalous_predicted_count: int = Field(ge=0)
    archetype_accuracy: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    detection_accuracy: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    false_positive_rate: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    true_positive_rate: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    localized_iou_hit_rate: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    latency: LatencyStats
    samples: tuple[DataFixtureSampleSummary, ...] = ()


class BenchmarkReport(BaseModel):
    """Top-level serializable Pass 1 benchmark report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    environment: BenchmarkEnvironment
    synthetic: SyntheticBenchmarkResult | None = None
    multi_object: MultiObjectBenchmarkResult | None = None
    data_dir: DataDirBenchmarkResult | None = None


def collect_benchmark_environment() -> BenchmarkEnvironment:
    """Capture host/container environment metadata for cross-host reproducibility."""
    cpu_cnt = os.cpu_count() or 1
    return BenchmarkEnvironment(
        hostname=socket.gethostname() or "unknown",
        platform=platform.platform(),
        architecture=platform.machine() or "unknown",
        python_version=sys.version.split()[0],
        cpu_count=max(1, cpu_cnt),
        hfor_version=__version__,
        schema_version=SCHEMA_VERSION,
        timestamp_utc=datetime.now(UTC).isoformat(),
    )


def summarize_latencies(samples_ms: Sequence[float]) -> LatencyStats:
    """Compute mean, std, percentiles, min, and max for millisecond timings."""
    if not samples_ms:
        return LatencyStats(
            count=0,
            mean_ms=0.0,
            std_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
        )
    arr = np.asarray(samples_ms, dtype=np.float64)
    return LatencyStats(
        count=int(arr.size),
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr)),
        p50_ms=float(np.percentile(arr, 50.0)),
        p95_ms=float(np.percentile(arr, 95.0)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
    )


def compute_bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute intersection-over-union between two axis-aligned bounding boxes."""
    ix_min = max(a.x_min, b.x_min)
    iy_min = max(a.y_min, b.y_min)
    ix_max = min(a.x_max, b.x_max)
    iy_max = min(a.y_max, b.y_max)
    inter_w = max(0.0, ix_max - ix_min)
    inter_h = max(0.0, iy_max - iy_min)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    union_area = a.area + b.area - inter_area
    if union_area <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, inter_area / union_area)))


def bbox_center(box: BoundingBox) -> Point2D:
    """Return the geometric center of ``box``."""
    return Point2D(x=0.5 * (box.x_min + box.x_max), y=0.5 * (box.y_min + box.y_max))


def point_in_bbox(pt: Point2D, box: BoundingBox, *, margin_px: float = 6.0) -> bool:
    """Return True when ``pt`` lies inside ``box`` expanded by ``margin_px``."""
    x_ok = (box.x_min - margin_px) <= pt.x <= (box.x_max + margin_px)
    y_ok = (box.y_min - margin_px) <= pt.y <= (box.y_max + margin_px)
    return x_ok and y_ok


def evaluate_localization_match(
    expected_boxes: Sequence[BoundingBox],
    predicted_regions: Sequence[LocalizedAnomalyRegion],
    *,
    iou_threshold: float = 0.25,
) -> tuple[bool, bool, float]:
    """Evaluate predicted anomaly regions against ground-truth bounding boxes.

    Returns ``(iou_hit, center_hit, mean_best_iou)``.
    """
    if not expected_boxes or not predicted_regions:
        return (False, False, 0.0)

    best_ious: list[float] = []
    center_hits: list[bool] = []
    for exp_box in expected_boxes:
        exp_center = bbox_center(exp_box)
        best_iou = 0.0
        hit_center = False
        for reg in predicted_regions:
            iou = compute_bbox_iou(exp_box, reg.bbox)
            if iou > best_iou:
                best_iou = iou
            reg_center = bbox_center(reg.bbox)
            if (
                point_in_bbox(reg_center, exp_box)
                or point_in_bbox(exp_center, reg.bbox)
                or (reg.observed_center is not None and point_in_bbox(reg.observed_center, exp_box))
                or (reg.expected_center is not None and point_in_bbox(reg.expected_center, exp_box))
            ):
                hit_center = True
        best_ious.append(best_iou)
        center_hits.append(hit_center)

    mean_iou = float(sum(best_ious) / len(best_ious))
    iou_hit = all(val >= iou_threshold for val in best_ious)
    center_hit = all(center_hits)
    return (iou_hit, center_hit, mean_iou)


def save_benchmark_report(report: BenchmarkReport, path: Path) -> None:
    """Persist a ``BenchmarkReport`` as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_benchmark_report(path: Path) -> BenchmarkReport:
    """Load and validate a ``BenchmarkReport`` JSON file from disk."""
    if not path.is_file():
        msg = f"Benchmark report file not found: '{path}'."
        raise FileNotFoundError(msg)
    return BenchmarkReport.model_validate_json(path.read_text(encoding="utf-8"))


def format_benchmark_markdown(report: BenchmarkReport) -> str:
    """Render a concise human-readable Markdown summary of ``report``."""
    env = report.environment
    lines: list[str] = [
        "# HFOR Pass 1 Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: `{env.timestamp_utc}`",
        f"- **Host / Platform**: `{env.hostname}` (`{env.platform}`, `{env.architecture}`, "
        f"{env.cpu_count} vCPU)",
        f"- **Versions**: `hfor=={env.hfor_version}`, `schema=={env.schema_version}`, "
        f"`python=={env.python_version}`",
        "",
    ]

    if report.synthetic is not None:
        syn = report.synthetic
        lat = syn.latency
        lines.extend(
            [
                "## Synthetic Evaluation (Disjoint Seeds)",
                "",
                f"- **Seeds**: train=`{syn.train_seed}`, eval=`{syn.eval_seed}`",
                f"- **Samples**: `{syn.nominal_sample_count}` nominal, "
                f"`{syn.anomalous_sample_count}` anomalous across `{', '.join(syn.archetypes)}`",
                f"- **Accuracy**: TPR=`{syn.true_positive_rate:.2%}`, "
                f"FPR=`{syn.false_positive_rate:.2%}`, Precision=`{syn.precision:.2%}`, "
                f"F1=`{syn.f1_score:.2%}`",
                f"- **Recognition & Slots**: Archetype Acc=`{syn.archetype_accuracy:.2%}`, "
                f"Nominal Slot Recall=`{syn.nominal_slot_recall:.2%}`",
                f"- **Latency (Warm Cached)**: mean=`{lat.total_warm.mean_ms:.2f} ms` "
                f"(p50=`{lat.total_warm.p50_ms:.2f} ms`, p95=`{lat.total_warm.p95_ms:.2f} ms`), "
                f"throughput=`{lat.throughput_fps:.1f} FPS`",
                f"- **Cache Compile & Speedup**: bank compile=`{lat.bank_compile_ms:.2f} ms`, "
                f"cold mean=`{lat.cold_sample_mean_ms:.2f} ms`, "
                f"warm speedup=`{lat.warm_speedup_factor:.2f}x`",
                "",
                (
                    "| Anomaly Type | Samples | Detection | Exact Type | "
                    "IoU Hit | Center Hit | Mean IoU |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key in sorted(syn.per_anomaly_type.keys()):
            item = syn.per_anomaly_type[key]
            lines.append(
                f"| `{item.anomaly_type}` | {item.sample_count} | "
                f"{item.detection_rate:.1%} | {item.exact_type_rate:.1%} | "
                f"{item.localized_iou_hit_rate:.1%} | {item.localized_center_hit_rate:.1%} | "
                f"{item.mean_iou:.3f} |"
            )
        lines.append("")

    if report.multi_object is not None:
        mo = report.multi_object
        lines.extend(
            [
                "## Multi-Object Scene Inspection",
                "",
                f"- **Scenes**: `{mo.scene_count}` (`{mo.total_objects_detected}` / "
                f"`{mo.total_objects_expected}` objects detected)",
                f"- **Scene Count Acc**: `{mo.count_accuracy:.2%}`, "
                f"**Class Acc**: `{mo.class_accuracy:.2%}`, "
                f"**Anomaly Acc**: `{mo.anomaly_detection_accuracy:.2%}`",
                f"- **Latency**: mean=`{mo.scene_latency.mean_ms:.2f} ms`/scene "
                f"(`{mo.per_object_mean_ms:.2f} ms`/object)",
                "",
            ]
        )

    if report.data_dir is not None:
        dd = report.data_dir
        lines.extend(
            [
                "## Mounted `/data` Fixture Evaluation",
                "",
                f"- **Directory**: `{dd.data_dir}` (`mode={dd.mode}`)",
                f"- **Samples**: `{dd.sample_count}` total, "
                f"`{dd.anomalous_predicted_count}` predicted anomalous",
                f"- **Latency**: mean=`{dd.latency.mean_ms:.2f} ms` "
                f"(p95=`{dd.latency.p95_ms:.2f} ms`)",
            ]
        )
        if dd.detection_accuracy is not None and dd.archetype_accuracy is not None:
            lines.append(
                f"- **Ground-Truth Metrics**: Archetype Acc=`{dd.archetype_accuracy:.2%}`, "
                f"Detection Acc=`{dd.detection_accuracy:.2%}`, "
                f"TPR=`{(dd.true_positive_rate or 0.0):.2%}`, "
                f"FPR=`{(dd.false_positive_rate or 0.0):.2%}`, "
                f"IoU Hit=`{(dd.localized_iou_hit_rate or 0.0):.2%}`"
            )
        lines.append("")

    return "\n".join(lines)
