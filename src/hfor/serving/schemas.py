"""Pydantic v2 configuration and response schemas for Pass 2 production serving."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from hfor.localization.types import LocalizationBackend
from hfor.schema.graph import SCHEMA_VERSION, AnomalyType, BoundingBox, HierarchyGraph


class ServingConfig(BaseModel):
    """Runtime configuration for the stateless FastAPI Pass 2 inference server."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_dir: Path
    onnx_dir: Path | None = None
    backend: LocalizationBackend = LocalizationBackend.NEURAL_FPN
    fpn_weights: Path | None = None
    yolo_weights: Path | None = None
    sam_weights: Path | None = None
    parent_prompts: tuple[str, ...] | None = None
    child_prompts: tuple[str, ...] | None = None
    model_cache_dir: Path = Path("/models")
    local_files_only: bool = True
    device: str = Field(default="auto", min_length=1)
    verify_checksums: bool = True
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    max_batch_size: int = Field(default=16, ge=1, le=64)


class StageTimingSchema(BaseModel):
    """Per-stage inference latency breakdown (milliseconds)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding_ms: float = Field(ge=0.0, allow_inf_nan=False)
    memory_bank_ms: float = Field(ge=0.0, allow_inf_nan=False)
    jepa_ms: float = Field(ge=0.0, allow_inf_nan=False)
    structural_ms: float = Field(ge=0.0, allow_inf_nan=False)
    fusion_ms: float = Field(ge=0.0, allow_inf_nan=False)


class HealthResponse(BaseModel):
    """Liveness and runtime metadata returned by ``GET /health``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = "ok"
    package: str = "hfor"
    version: str
    schema_version: str = SCHEMA_VERSION
    device: str
    bundle_id: str | None = None
    checksums_verified: bool = False
    ready: bool = False


class ReadyResponse(BaseModel):
    """Readiness probe payload returned by ``GET /ready``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ready: bool
    bundle_id: str | None = None
    checksums_verified: bool = False
    detail: str = ""


class ObjectInspectionItem(BaseModel):
    """Single detected object result embedding canonical ``HierarchyGraph`` v1.0.0."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    graph: HierarchyGraph
    is_anomalous: bool
    primary_anomaly_type: AnomalyType | None = None
    max_fused_score: float = Field(ge=0.0, allow_inf_nan=False)
    max_memory_score: float = Field(ge=0.0, allow_inf_nan=False)
    max_jepa_score: float = Field(ge=0.0, allow_inf_nan=False)
    max_structural_score: float = Field(ge=0.0, allow_inf_nan=False)
    localized_defect_bboxes: tuple[BoundingBox, ...] = ()
    anomalous_tile_bboxes: tuple[BoundingBox, ...] = ()
    timing_ms: StageTimingSchema


class InspectResponse(BaseModel):
    """Structured response payload returned by ``POST /inspect``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_image_id: str
    bundle_id: str | None = None
    object_count: int = Field(ge=0)
    anomalous_count: int = Field(ge=0)
    total_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    objects: tuple[ObjectInspectionItem, ...] = ()
    overlay_png_base64: str | None = None
    panel_png_base64: str | None = None


class BatchInspectResponse(BaseModel):
    """Structured response payload returned by ``POST /inspect/batch``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_size: int = Field(ge=0)
    total_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    results: tuple[InspectResponse, ...] = ()


class BatchWorkerReport(BaseModel):
    """Summary emitted by ``BatchInspectionWorker`` runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_dir: str
    output_dir: str
    processed_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    anomalous_images: int = Field(ge=0)
    total_objects: int = Field(ge=0)
    processed_files: tuple[str, ...] = ()
    failed_files: tuple[str, ...] = ()
