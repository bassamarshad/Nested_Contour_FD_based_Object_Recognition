"""Pydantic evaluation contracts and verified Pass 1 baseline references for Phase 4."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hfor.embeddings.types import EmbeddingBackend
from hfor.localization.types import LocalizationBackend
from hfor.runtime import DeviceInfo
from hfor.schema.graph import SCHEMA_VERSION, AnomalyType


class BenchmarkMode(StrEnum):
    """Supported evaluation modes for ``hfor benchmark``."""

    SYNTHETIC = "synthetic"
    STRESS = "stress"
    MULTI_OBJECT = "multi_object"
    DATASET = "dataset"
    ALL = "all"


class BenchmarkConfig(BaseModel):
    """Configuration for Pass 2 vs. Pass 1 cross-host benchmark execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: BenchmarkMode = BenchmarkMode.ALL
    backend: LocalizationBackend = LocalizationBackend.ORACLE
    encoder: EmbeddingBackend = EmbeddingBackend.MULTISCALE_PATCH
    dinov2_model: str = Field(default="vit_small_patch14_dinov2.lvd142m", min_length=1)
    dinov2_pretrained: bool = False
    dinov2_local_files_only: bool = True
    dinov2_checkpoint: Path | None = None
    dinov2_input_size: int = Field(default=224, ge=56, le=1024)
    dinov2_feature_layers: tuple[int, ...] | None = None
    model_dir: Path = Path("/models")
    fpn_weights: Path | None = None
    yolo_weights: Path | None = None
    sam_weights: Path | None = None
    train_seed: int = 42
    eval_seed: int = 1042
    train_per_archetype: int = Field(default=12, ge=3, le=100)
    val_per_archetype: int = Field(default=3, ge=1, le=50)
    eval_nominal_per_archetype: int = Field(default=6, ge=1, le=50)
    anomalies_per_type: int = Field(default=2, ge=1, le=20)
    image_size: int = Field(default=512, ge=256, le=2048)
    canvas_size: int = Field(default=256, ge=64, le=1024)
    tile_scales: tuple[int, ...] = (64, 128)
    jepa_epochs: int = Field(default=100, ge=5, le=500)
    fpn_epochs: int = Field(default=32, ge=1, le=200)
    run_ablation: bool = True
    render_overlays: bool = False
    category: str | None = None
    save_overlays_dir: Path | None = None
    parent_prompts: tuple[str, ...] | None = None
    child_prompts: tuple[str, ...] | None = None
    mem_trigger_override: float | None = Field(default=None, gt=0.0, le=10.0, allow_inf_nan=False)
    calibrate_thresholds: bool = False
    calibration_target_fpr: float = Field(default=0.05, gt=0.0, lt=0.5, allow_inf_nan=False)
    min_golden_for_calibration: int = Field(default=6, ge=2, le=100)
    cuda_precision: Literal["fp16", "bf16", "fp32"] = "fp16"
    compile_model: bool = False
    onnx_dir: Path | None = None
    device: str = Field(default="auto", min_length=1)


class PerAnomalyMetrics(BaseModel):
    """Per-anomaly detection, attribution, and localization metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    anomaly_type: AnomalyType
    sample_count: int = Field(ge=0)
    detection_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    exact_type_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    iou_hit_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    center_hit_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    mean_iou: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class LatencyTelemetry(BaseModel):
    """Per-stage runtime latency and peak VRAM telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mean_total_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_total_ms: float = Field(ge=0.0, allow_inf_nan=False)
    fps: float = Field(ge=0.0, allow_inf_nan=False)
    localization_ms: float = Field(ge=0.0, allow_inf_nan=False)
    embedding_ms: float = Field(ge=0.0, allow_inf_nan=False)
    memory_bank_ms: float = Field(ge=0.0, allow_inf_nan=False)
    jepa_ms: float = Field(ge=0.0, allow_inf_nan=False)
    structural_ms: float = Field(ge=0.0, allow_inf_nan=False)
    overlay_ms: float = Field(ge=0.0, allow_inf_nan=False)
    peak_vram_mb: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


class CategoryBenchmarkMetrics(BaseModel):
    """Per-category industrial benchmark summary metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str = Field(min_length=1)
    nominal_count: int = Field(ge=0)
    anomalous_count: int = Field(ge=0)
    tpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    fpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    f1: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    image_auroc: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    pixel_auroc: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    pixel_aupro: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    mask_dice: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    mask_iou: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)


class SplitBenchmarkResult(BaseModel):
    """Aggregated binary/multi-class anomaly detection and localization metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split_name: str = Field(min_length=1)
    nominal_count: int = Field(ge=0)
    anomalous_count: int = Field(ge=0)
    tpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    fpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    precision: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    f1: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    archetype_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    nominal_slot_recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    per_anomaly: tuple[PerAnomalyMetrics, ...]
    latency: LatencyTelemetry
    image_auroc: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    pixel_auroc: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    pixel_aupro: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    mask_dice: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    mask_iou: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    mask_sample_count: int = Field(default=0, ge=0)
    per_category: tuple[CategoryBenchmarkMetrics, ...] = ()


class MultiObjectBenchmarkResult(BaseModel):
    """Multi-object cluttered scene accuracy and throughput metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_count: int = Field(ge=0)
    total_objects: int = Field(ge=0)
    count_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    class_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    anomaly_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    mean_scene_ms: float = Field(ge=0.0, allow_inf_nan=False)
    mean_object_ms: float = Field(ge=0.0, allow_inf_nan=False)


class ModalityAblationRow(BaseModel):
    """Single row of the Phase 4 modality ablation table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    modality: str = Field(min_length=1)
    tpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    fpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    f1: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    pass1_geom_tpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    appearance_tpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    jepa_mismatch_tpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class Pass1BaselineReference(BaseModel):
    """Verified Pass 1 (`firstpass`) cross-host reference numbers from secondpass_handoff.md."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    wsl2_tpr: float = 0.9722
    wsl2_fpr: float = 0.0
    wsl2_f1: float = 0.9859
    wsl2_warm_ms: float = 51.51
    wsl2_fps: float = 19.4
    wsl2_multi_object_ms: float = 140.32
    gpu_host_tpr: float = 0.9722
    gpu_host_fpr: float = 0.0
    gpu_host_f1: float = 0.9859
    gpu_host_warm_ms: float = 44.70
    gpu_host_fps: float = 22.4
    gpu_host_multi_object_ms: float = 120.77
    note: str = (
        "Pass 1 evaluated on clean/geometric anomalies only; Pass 1 cannot detect "
        "APPEARANCE_DEFECT or JEPA_CONTEXT_MISMATCH and degrades under heavy textured clutter."
    )


class BenchmarkReport(BaseModel):
    """Complete Pass 2 vs. Pass 1 benchmark report serialized to JSON & Markdown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    package_version: str = Field(min_length=1)
    device_info: DeviceInfo
    config: BenchmarkConfig
    fit_time_ms: float = Field(ge=0.0, allow_inf_nan=False)
    synthetic: SplitBenchmarkResult | None = None
    stress: SplitBenchmarkResult | None = None
    multi_object: MultiObjectBenchmarkResult | None = None
    dataset: SplitBenchmarkResult | None = None
    modality_ablation: tuple[ModalityAblationRow, ...] = ()
    pass1_reference: Pass1BaselineReference = Field(default_factory=Pass1BaselineReference)


class ComparativeBenchmarkEntry(BaseModel):
    """Single configuration entry inside a ``ComparativeBenchmarkReport`` matrix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    backend: LocalizationBackend
    encoder: EmbeddingBackend
    dinov2_model: str = Field(min_length=1)
    dinov2_pretrained: bool = False
    report: BenchmarkReport


class ComparativeBenchmarkReport(BaseModel):
    """Multi-configuration matrix comparing backends and encoders side-by-side."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    package_version: str = Field(min_length=1)
    device_info: DeviceInfo
    entries: tuple[ComparativeBenchmarkEntry, ...]
