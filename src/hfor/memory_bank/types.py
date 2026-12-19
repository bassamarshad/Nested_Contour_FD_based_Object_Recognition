"""Pydantic contracts, calibration stats, and score results for Phase 3 memory banks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.embeddings.types import EmbeddingConfig
from hfor.schema.graph import SCHEMA_VERSION, BoundingBox, Point2D


class DistanceMetric(StrEnum):
    """Supported FAISS nearest-neighbor distance metrics."""

    L2 = "l2"
    COSINE = "cosine"


class MemoryBankConfig(BaseModel):
    """Hyperparameters for coreset selection, spatial retrieval, and LOO calibration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: DistanceMetric = DistanceMetric.L2
    k_neighbors: int = Field(default=1, ge=1, le=100)
    coreset_ratio: float = Field(default=1.0, gt=0.0, le=1.0, allow_inf_nan=False)
    max_vectors_per_index: int | None = Field(default=None, ge=1)
    spatial_pos_weight: float = Field(default=0.35, ge=0.0, le=5.0, allow_inf_nan=False)
    spatial_radius: float | None = Field(default=0.35, gt=0.0, le=5.0, allow_inf_nan=False)
    geometry_tolerance: float = Field(default=0.45, gt=0.0, le=5.0, allow_inf_nan=False)
    calibration_quantile: float = Field(default=0.99, gt=0.0, le=1.0, allow_inf_nan=False)
    threshold_margin: float = Field(default=1.25, gt=0.0, le=10.0, allow_inf_nan=False)
    min_calibration_scale: float = Field(default=1e-4, gt=0.0, le=1.0, allow_inf_nan=False)
    slot_patch_top_k: int = Field(default=2, ge=1, le=32)
    slot_patch_margin: float = Field(default=1.15, gt=0.0, le=10.0, allow_inf_nan=False)
    slot_patch_spatial_weight: float = Field(default=0.45, ge=0.0, le=5.0, allow_inf_nan=False)
    slot_patch_spatial_radius: float | None = Field(
        default=0.45, gt=0.0, le=5.0, allow_inf_nan=False
    )
    enable_dense_parent_grid: bool = True
    dense_patch_top_k: int = Field(default=5, ge=1, le=32)
    use_mad_slot_patch_calibration: bool = True
    node_tile_fusion: Literal["max", "mean", "weighted"] = "max"
    node_tile_weight: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    seed: int = 42


class CalibrationStats(BaseModel):
    """Leave-one-sample-out (LOO) nominal distance distribution & decision threshold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int = Field(ge=0)
    vector_count: int = Field(ge=0)
    median: float = Field(ge=0.0, allow_inf_nan=False)
    mad: float = Field(ge=0.0, allow_inf_nan=False)
    mean: float = Field(ge=0.0, allow_inf_nan=False)
    std: float = Field(ge=0.0, allow_inf_nan=False)
    p95: float = Field(ge=0.0, allow_inf_nan=False)
    p99: float = Field(ge=0.0, allow_inf_nan=False)
    threshold: float = Field(gt=0.0, allow_inf_nan=False)


class SlotPrototypeMeta(BaseModel):
    """Canonical geometric prototype metadata for a nominal hierarchy slot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot_id: str = Field(min_length=1)
    depth: int = Field(ge=0)
    class_label: str = Field(min_length=1)
    mean_relative_center: Point2D
    sample_count: int = Field(ge=1)


class NodeMemoryScore(BaseModel):
    """Calibrated FAISS nominal memory-bank anomaly score for a hierarchy node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    matched_slot_id: str | None = None
    slot_match_fallback: bool = False
    raw_distance: float = Field(ge=0.0, allow_inf_nan=False)
    slot_normalized_score: float = Field(ge=0.0, allow_inf_nan=False)
    tile_normalized_score: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    memory_bank_score: float = Field(ge=0.0, allow_inf_nan=False)
    robust_z: float = Field(ge=0.0, allow_inf_nan=False)
    threshold: float = Field(gt=0.0, allow_inf_nan=False)
    is_anomalous: bool
    nearest_keys: tuple[str, ...] = ()


class TileMemoryScore(BaseModel):
    """Spatially grounded FAISS memory-bank score for a single multi-scale ``PatchTile``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tile_id: str = Field(min_length=1)
    scale_level: int = Field(ge=0)
    canonical_bbox: BoundingBox
    image_bbox: BoundingBox
    relative_center: Point2D
    primary_child_id: str | None = None
    overlapping_child_ids: tuple[str, ...] = ()
    raw_distance: float = Field(ge=0.0, allow_inf_nan=False)
    normalized_score: float = Field(ge=0.0, allow_inf_nan=False)
    robust_z: float = Field(ge=0.0, allow_inf_nan=False)
    threshold: float = Field(gt=0.0, allow_inf_nan=False)
    is_anomalous: bool
    nearest_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObjectMemoryScoreResult:
    """Complete Phase 3 $S_{\\text{mem}}$ node, tile, and spatial heatmap scoring output."""

    graph_id: str
    source_image_id: str
    object_class: str
    parent_score: NodeMemoryScore
    node_scores: dict[str, NodeMemoryScore]
    tile_scores: tuple[TileMemoryScore, ...]
    max_node_score: float
    max_tile_score: float
    is_anomalous: bool
    canonical_score_map: NDArray[np.float32] | None = None
    image_score_map: NDArray[np.float32] | None = None


class ArchetypeBankManifest(BaseModel):
    """Serialized index & calibration metadata for one object archetype."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_class: str = Field(min_length=1)
    sample_count: int = Field(ge=1)
    parent_stats: CalibrationStats
    slot_metas: dict[str, SlotPrototypeMeta]
    slot_stats: dict[str, CalibrationStats]
    slot_patch_stats: dict[str, CalibrationStats] = Field(default_factory=dict)
    dense_patch_stats: CalibrationStats | None = None
    depth_levels: tuple[int, ...]
    depth_stats: dict[str, CalibrationStats]
    patch_scales: tuple[int, ...]
    patch_stats: dict[str, CalibrationStats]


class BankManifest(BaseModel):
    """Top-level manifest persisted alongside FAISS indices on disk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    bank_version: str = Field(default="1.0.0", min_length=1)
    dim: int = Field(gt=0)
    model_name: str = Field(min_length=1)
    layer: str = Field(min_length=1)
    embedding_config: EmbeddingConfig
    bank_config: MemoryBankConfig
    canvas_size: int | None = Field(default=None, gt=0)
    tile_scales: tuple[int, ...] = ()
    archetypes: dict[str, ArchetypeBankManifest]
