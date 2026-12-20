"""Pydantic configuration models and typed embedding bundle contracts for Phase 3."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.localization.types import PatchTileSpec
from hfor.schema.graph import EmbeddingRef, Point2D


class EmbeddingBackend(StrEnum):
    """Supported dense visual embedding encoder backends."""

    DINOV2 = "dinov2"
    MULTISCALE_PATCH = "multiscale_patch"


class NodeExtractionMode(StrEnum):
    """Strategies for extracting per-node embeddings inside canonical parent frames."""

    DENSE_MASK_POOL = "dense_mask_pool"
    FOCUSED_CROP = "focused_crop"
    HYBRID = "hybrid"


class Dinov2Config(BaseModel):
    """Configuration for ``timm`` DINOv2 / DINOv2-reg4 dense visual encoders."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(default="vit_small_patch14_dinov2.lvd142m", min_length=1)
    input_size: int = Field(default=224, ge=56, le=1024)
    layer: str = Field(default="final_norm", min_length=1)
    pretrained: bool = False
    checkpoint_path: Path | None = None
    model_dir: Path = Path("/models")
    local_files_only: bool = True
    device: str = Field(default="auto", min_length=1)
    use_fp16_on_cuda: bool = True
    cuda_precision: Literal["fp16", "bf16", "fp32"] = "fp16"
    compile_model: bool = False
    compile_mode: str = Field(default="default", min_length=1)
    batch_size: int = Field(default=32, ge=1, le=256)
    normalize_embeddings: bool = True
    init_seed: int = 42
    feature_layers: tuple[int, ...] | None = None

    @model_validator(mode="after")
    def _validate_patch_divisibility(self) -> Dinov2Config:
        if self.input_size % 14 != 0:
            msg = f"Dinov2Config.input_size must be divisible by 14, got {self.input_size}."
            raise ValueError(msg)
        if self.feature_layers is not None and len(self.feature_layers) == 0:
            msg = "Dinov2Config.feature_layers must contain at least one layer index when set."
            raise ValueError(msg)
        return self


class MultiScalePatchConfig(BaseModel):
    """Configuration for the zero-download deterministic ``MultiScalePatchEncoder``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_size: int = Field(default=256, ge=32, le=1024)
    patch_size: int = Field(default=8, ge=4, le=64)
    embedding_dim: int = Field(default=192, ge=32, le=1024)
    device: str = Field(default="auto", min_length=1)
    batch_size: int = Field(default=16, ge=1, le=256)
    normalize_embeddings: bool = True
    projection_seed: int = 42

    @model_validator(mode="after")
    def _validate_grid_divisibility(self) -> MultiScalePatchConfig:
        if self.input_size % self.patch_size != 0:
            msg = (
                f"MultiScalePatchConfig.input_size ({self.input_size}) must be divisible by "
                f"patch_size ({self.patch_size})."
            )
            raise ValueError(msg)
        return self


class EmbeddingConfig(BaseModel):
    """Top-level configuration for hierarchical node and tile embedding extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: EmbeddingBackend = EmbeddingBackend.MULTISCALE_PATCH
    dinov2: Dinov2Config = Field(default_factory=Dinov2Config)
    multiscale_patch: MultiScalePatchConfig = Field(default_factory=MultiScalePatchConfig)
    node_extraction_mode: NodeExtractionMode = NodeExtractionMode.HYBRID
    crop_padding_ratio: float = Field(default=0.15, ge=0.0, lt=1.0, allow_inf_nan=False)
    min_crop_size: int = Field(default=24, ge=8, le=512)
    hybrid_crop_weight: float = Field(default=0.60, ge=0.0, le=1.0, allow_inf_nan=False)
    max_node_patches: int = Field(default=384, ge=16, le=2048)
    unified_batch_encoding: bool = True
    inline_vectors: bool = False


@dataclass(frozen=True)
class DenseFeatureOutput:
    """Batched global CLS/summary tokens and dense spatial patch grids."""

    global_tokens: NDArray[np.float32]
    patch_grids: NDArray[np.float32]
    patch_size: int
    model_name: str
    layer: str


@dataclass(frozen=True)
class NodeEmbedding:
    """Dense embedding vector and schema ``EmbeddingRef`` for a single hierarchy node."""

    node_id: str
    slot_id: str | None
    class_label: str
    depth: int
    relative_center: Point2D
    vector: NDArray[np.float32]
    embedding_ref: EmbeddingRef
    patch_vectors: NDArray[np.float32] | None = None
    patch_positions: NDArray[np.float32] | None = None
    patch_canonical_bboxes: NDArray[np.float32] | None = None


@dataclass(frozen=True)
class TileEmbedding:
    """Dense embedding vector and ``EmbeddingRef`` for a parent-masked ``PatchTile``."""

    spec: PatchTileSpec
    vector: NDArray[np.float32]
    embedding_ref: EmbeddingRef


@dataclass(frozen=True)
class ObjectEmbeddingBundle:
    """Complete parent, child, and multi-scale patch embeddings for one parent assembly."""

    graph_id: str
    source_image_id: str
    object_class: str
    parent_node_id: str
    model_name: str
    layer: str
    dim: int
    parent_embedding: NodeEmbedding
    node_embeddings: dict[str, NodeEmbedding]
    tile_embeddings: tuple[TileEmbedding, ...]
    dense_feature_map: NDArray[np.float32]
