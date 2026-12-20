"""Pydantic configuration, score contracts, and pipeline manifests for Phase 4 anomaly scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.embeddings.types import EmbeddingConfig
from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalyType,
    BoundingBox,
    HierarchyGraph,
    Point2D,
)


class StructuralConfig(BaseModel):
    """Hyperparameters and tolerances for ``NominalStructuralModel`` ($S_{\\text{struct}}$)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    radial_bins: int = Field(default=72, ge=36, le=360)
    geometry_tolerance: float = Field(default=0.45, gt=0.0, le=5.0, allow_inf_nan=False)
    presence_threshold: float = Field(default=0.80, gt=0.0, le=1.0, allow_inf_nan=False)
    offset_std_mult: float = Field(default=3.5, gt=0.5, le=20.0, allow_inf_nan=False)
    min_offset_tol: float = Field(default=0.045, gt=0.0, le=1.0, allow_inf_nan=False)
    scale_std_mult: float = Field(default=3.5, gt=0.5, le=20.0, allow_inf_nan=False)
    min_scale_tol: float = Field(default=0.10, gt=0.0, le=1.0, allow_inf_nan=False)
    rotation_std_mult: float = Field(default=3.5, gt=0.5, le=20.0, allow_inf_nan=False)
    min_rotation_tol_deg: float = Field(default=12.0, gt=1.0, le=90.0, allow_inf_nan=False)
    shape_std_mult: float = Field(default=3.5, gt=0.5, le=20.0, allow_inf_nan=False)
    min_shape_tol: float = Field(default=0.065, gt=0.0, le=1.0, allow_inf_nan=False)
    aspect_tol: float = Field(default=0.22, gt=0.0, le=2.0, allow_inf_nan=False)
    solidity_tol: float = Field(default=0.08, gt=0.0, le=1.0, allow_inf_nan=False)
    isotropic_contrast_threshold: float = Field(default=0.03, gt=0.0, le=0.5, allow_inf_nan=False)
    extra_child_score: float = Field(default=1.60, gt=0.0, le=10.0, allow_inf_nan=False)
    missing_child_score: float = Field(default=1.60, gt=0.0, le=10.0, allow_inf_nan=False)
    abnormal_depth_score: float = Field(default=1.50, gt=0.0, le=10.0, allow_inf_nan=False)


class SlotStructuralPrototype(BaseModel):
    """Canonical geometric and contour radial-profile prototype for one hierarchy slot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot_id: str = Field(min_length=1)
    parent_slot_id: str | None = None
    depth: int = Field(ge=0)
    class_label: str = Field(min_length=1)
    presence_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    sample_count: int = Field(ge=1)
    mean_offset: Point2D
    std_offset: float = Field(ge=0.0, allow_inf_nan=False)
    mean_scale_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    std_scale_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    mean_area_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    std_area_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    mean_aspect_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    std_aspect_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    mean_solidity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    std_solidity: float = Field(ge=0.0, allow_inf_nan=False)
    mean_circularity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    std_circularity: float = Field(ge=0.0, allow_inf_nan=False)
    mean_radial_profile: tuple[float, ...] = Field(min_length=12)
    mean_aligned_profile_l2: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    std_aligned_profile_l2: float = Field(ge=0.0, allow_inf_nan=False)
    std_rotation_deg: float = Field(ge=0.0, allow_inf_nan=False)
    is_rotationally_isotropic: bool


class ArchetypeStructuralModel(BaseModel):
    """Nominal hierarchy prototypes for a single object archetype."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_class: str = Field(min_length=1)
    sample_count: int = Field(ge=1)
    max_depth: int = Field(ge=0)
    slots: dict[str, SlotStructuralPrototype]


class StructuralModelManifest(BaseModel):
    """Serializable container for ``NominalStructuralModel`` persistence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    structural_version: str = Field(default="1.0.0", min_length=1)
    config: StructuralConfig
    archetypes: dict[str, ArchetypeStructuralModel]


class NodeStructuralScore(BaseModel):
    """Calibrated structural hierarchy delta breakdown for a single node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    matched_slot_id: str | None = None
    drift_score: float = Field(ge=0.0, allow_inf_nan=False)
    scale_score: float = Field(ge=0.0, allow_inf_nan=False)
    rotation_score: float = Field(ge=0.0, allow_inf_nan=False)
    shape_score: float = Field(ge=0.0, allow_inf_nan=False)
    structural_delta_score: float = Field(ge=0.0, allow_inf_nan=False)
    observed_rotation_deg: float = Field(default=0.0, allow_inf_nan=False)
    is_extra: bool = False
    abnormal_depth: bool = False
    is_anomalous: bool = False
    flags: tuple[AnomalyFlag, ...] = ()


class MissingSlotDetection(BaseModel):
    """Detected missing expected child slot with reconstructed expected image bbox."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot_id: str = Field(min_length=1)
    parent_node_id: str = Field(min_length=1)
    expected_offset: Point2D
    expected_image_bbox: BoundingBox
    structural_delta_score: float = Field(ge=0.0, allow_inf_nan=False)
    flag: AnomalyFlag


@dataclass(frozen=True)
class ObjectStructuralScoreResult:
    """Complete Phase 4 $S_{\\text{struct}}$ evaluation result for one parent assembly."""

    graph_id: str
    source_image_id: str
    object_class: str
    node_scores: dict[str, NodeStructuralScore]
    missing_slots: tuple[MissingSlotDetection, ...]
    max_structural_score: float
    is_anomalous: bool
    canonical_struct_map: NDArray[np.float32] | None = None
    image_struct_map: NDArray[np.float32] | None = None


class CategoryOperatingThreshold(BaseModel):
    """Calibrated per-category operating-point thresholds derived from nominal data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mem_trigger: float = Field(gt=0.0, le=10.0, allow_inf_nan=False)
    slot_mem_trigger: float = Field(gt=0.0, le=10.0, allow_inf_nan=False)
    fused_threshold: float = Field(gt=0.0, le=10.0, allow_inf_nan=False)
    target_fpr: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    calibration_sample_count: int = Field(ge=1)
    nominal_p99: float = Field(ge=0.0, allow_inf_nan=False)
    nominal_max: float = Field(ge=0.0, allow_inf_nan=False)


class FusedScorerConfig(BaseModel):
    """Weights, triggers, and failure-mode attribution thresholds for ``FusedAnomalyScorer``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    w_mem: float = Field(default=0.40, ge=0.0, le=1.0, allow_inf_nan=False)
    w_jepa: float = Field(default=0.35, ge=0.0, le=1.0, allow_inf_nan=False)
    w_struct: float = Field(default=0.25, ge=0.0, le=1.0, allow_inf_nan=False)
    fused_threshold: float = Field(default=1.0, gt=0.0, le=10.0, allow_inf_nan=False)
    mem_trigger: float = Field(default=1.25, gt=0.0, le=10.0, allow_inf_nan=False)
    slot_mem_trigger: float = Field(default=1.08, gt=0.0, le=10.0, allow_inf_nan=False)
    jepa_trigger: float = Field(default=1.0, gt=0.0, le=10.0, allow_inf_nan=False)
    struct_trigger: float = Field(default=1.0, gt=0.0, le=10.0, allow_inf_nan=False)
    jepa_dominant_ratio: float = Field(default=1.15, ge=1.0, le=5.0, allow_inf_nan=False)
    subtle_upper: float = Field(default=1.35, gt=0.0, le=10.0, allow_inf_nan=False)
    moderate_upper: float = Field(default=2.20, gt=0.0, le=20.0, allow_inf_nan=False)
    residual_box_threshold: float = Field(default=0.85, gt=0.0, le=10.0, allow_inf_nan=False)
    residual_box_peak_fraction: float = Field(default=0.55, gt=0.0, le=1.0, allow_inf_nan=False)
    residual_box_min_area_px: int = Field(default=8, ge=1, le=10000)
    residual_box_max_boxes: int = Field(default=3, ge=1, le=20)
    per_category_thresholds: dict[str, CategoryOperatingThreshold] = Field(default_factory=dict)

    def resolve_thresholds(self, object_class: str) -> tuple[float, float, float]:
        """Return ``(fused_threshold, mem_trigger, slot_mem_trigger)`` for ``object_class``."""
        cat = self.per_category_thresholds.get(object_class)
        if cat is not None:
            return cat.fused_threshold, cat.mem_trigger, cat.slot_mem_trigger
        return self.fused_threshold, self.mem_trigger, self.slot_mem_trigger


class NodeFusedScore(BaseModel):
    """Fused Phase 4 micro-anomaly scores and attributed failure mode for one node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    matched_slot_id: str | None = None
    memory_bank_score: float = Field(ge=0.0, allow_inf_nan=False)
    jepa_residual_score: float = Field(ge=0.0, allow_inf_nan=False)
    structural_delta_score: float = Field(ge=0.0, allow_inf_nan=False)
    fused_anomaly_score: float = Field(ge=0.0, allow_inf_nan=False)
    primary_modality: Literal["memory_bank", "jepa", "structural", "nominal"] = "nominal"
    primary_anomaly_type: AnomalyType | None = None
    is_anomalous: bool
    flags: tuple[AnomalyFlag, ...] = ()


@dataclass(frozen=True)
class StageTimingMs:
    """Per-stage inference latency breakdown (milliseconds) for one object inspection."""

    embedding_ms: float = 0.0
    memory_bank_ms: float = 0.0
    jepa_ms: float = 0.0
    structural_ms: float = 0.0
    fusion_ms: float = 0.0


@dataclass(frozen=True)
class ObjectFusedAnomalyResult:
    """Complete Pass 2 fused anomaly detection, attribution, graph, and heatmaps."""

    graph: HierarchyGraph
    node_scores: dict[str, NodeFusedScore]
    missing_slots: tuple[MissingSlotDetection, ...]
    max_fused_score: float
    max_memory_score: float
    max_jepa_score: float
    max_structural_score: float
    is_anomalous: bool
    primary_anomaly_type: AnomalyType | None
    canonical_fused_map: NDArray[np.float32] | None = None
    image_fused_map: NDArray[np.float32] | None = None
    canonical_mem_map: NDArray[np.float32] | None = None
    canonical_jepa_map: NDArray[np.float32] | None = None
    canonical_struct_map: NDArray[np.float32] | None = None
    anomalous_tile_bboxes: tuple[BoundingBox, ...] = ()
    localized_defect_bboxes: tuple[BoundingBox, ...] = ()
    timing_ms: StageTimingMs = field(default_factory=StageTimingMs)


class Pass2PipelineManifest(BaseModel):
    """Top-level manifest persisted for unified ``Pass2AnomalyPipeline`` bundles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    pipeline_version: str = Field(default="1.0.0", min_length=1)
    embedding_config: EmbeddingConfig
    fused_config: FusedScorerConfig
    canvas_size: int = Field(gt=0)
    tile_scales: tuple[int, ...] = ()
    bundle_id: str | None = None
    created_at_utc: str | None = None
    file_checksums: dict[str, str] = Field(default_factory=dict)
