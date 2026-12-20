"""Pydantic configuration models, calibration stats, and score results for Phase 4 JEPA."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.embeddings.types import EmbeddingConfig
from hfor.memory_bank.types import CalibrationStats, SlotPrototypeMeta
from hfor.schema.graph import SCHEMA_VERSION, EmbeddingRef


class JepaPredictorArch(StrEnum):
    """Supported PyTorch JEPA latent predictor architectures."""

    TRANSFORMER = "transformer"
    MLP = "mlp"


class JepaConfig(BaseModel):
    """Architecture and inference hyperparameters for ``HierarchicalJepaPredictor``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arch: JepaPredictorArch = JepaPredictorArch.TRANSFORMER
    embedding_dim: int = Field(default=192, ge=16, le=2048)
    hidden_dim: int = Field(default=192, ge=32, le=1024)
    num_heads: int = Field(default=4, ge=1, le=16)
    num_layers: int = Field(default=2, ge=1, le=6)
    ffn_dim: int = Field(default=384, ge=64, le=4096)
    pos_encoding_freqs: int = Field(default=8, ge=1, le=32)
    dropout: float = Field(default=0.10, ge=0.0, lt=0.5, allow_inf_nan=False)
    normalize_output: bool = True
    predictor_name: str = Field(default="hfor_jepa_v1", min_length=1)
    device: str = Field(default="auto", min_length=1)
    use_fp16_on_cuda: bool = True

    @model_validator(mode="after")
    def _validate_attention_heads(self) -> JepaConfig:
        if self.hidden_dim % self.num_heads != 0:
            msg = (
                f"JepaConfig.hidden_dim ({self.hidden_dim}) must be divisible by "
                f"num_heads ({self.num_heads})."
            )
            raise ValueError(msg)
        return self


class JepaTrainConfig(BaseModel):
    """Training, regularization, and out-of-sample calibration settings for JEPA."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    epochs: int = Field(default=100, ge=1, le=1000)
    batch_size: int = Field(default=16, ge=1, le=512)
    learning_rate: float = Field(default=3e-3, gt=0.0, le=1.0, allow_inf_nan=False)
    weight_decay: float = Field(default=1e-2, ge=0.0, le=1.0, allow_inf_nan=False)
    smooth_l1_weight: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    cosine_weight: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    vicreg_var_weight: float = Field(default=0.05, ge=0.0, allow_inf_nan=False)
    vicreg_cov_weight: float = Field(default=0.01, ge=0.0, allow_inf_nan=False)
    input_noise_std: float = Field(default=0.015, ge=0.0, le=0.5, allow_inf_nan=False)
    val_fraction: float = Field(default=0.25, ge=0.0, le=0.5, allow_inf_nan=False)
    calibration_quantile: float = Field(default=0.99, gt=0.0, le=1.0, allow_inf_nan=False)
    threshold_margin: float = Field(default=1.35, gt=0.0, le=10.0, allow_inf_nan=False)
    min_calibration_scale: float = Field(default=0.035, gt=0.0, le=1.0, allow_inf_nan=False)
    geometry_tolerance: float = Field(default=0.45, gt=0.0, le=5.0, allow_inf_nan=False)
    allow_empty_targets: bool = False
    seed: int = 42
    device: str = Field(default="auto", min_length=1)


class JepaTrainMetrics(BaseModel):
    """Training and validation calibration telemetry emitted by ``train_jepa_predictor``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    epochs: int = Field(ge=0)
    train_samples: int = Field(ge=1)
    val_samples: int = Field(ge=0)
    target_count: int = Field(ge=0)
    final_train_loss: float = Field(ge=0.0, allow_inf_nan=False)
    final_val_loss: float = Field(ge=0.0, allow_inf_nan=False)
    mean_val_l2_residual: float = Field(ge=0.0, allow_inf_nan=False)
    mean_val_cosine_distance: float = Field(ge=0.0, le=2.0, allow_inf_nan=False)
    device: str = Field(min_length=1)
    train_time_ms: float = Field(ge=0.0, allow_inf_nan=False)
    peak_vram_mb: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


class ArchetypeJepaCalibration(BaseModel):
    """Per-archetype slot metadata and residual ``CalibrationStats`` for JEPA scoring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_class: str = Field(min_length=1)
    sample_count: int = Field(ge=1)
    slot_metas: dict[str, SlotPrototypeMeta]
    slot_stats: dict[str, CalibrationStats]
    depth_stats: dict[str, CalibrationStats]
    global_stats: CalibrationStats


class NodeJepaScore(BaseModel):
    """Calibrated JEPA latent prediction residual score for a single child node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    matched_slot_id: str | None = None
    l2_residual: float = Field(ge=0.0, allow_inf_nan=False)
    cosine_distance: float = Field(ge=0.0, le=2.0, allow_inf_nan=False)
    jepa_residual_score: float = Field(ge=0.0, allow_inf_nan=False)
    robust_z: float = Field(ge=0.0, allow_inf_nan=False)
    threshold: float = Field(gt=0.0, allow_inf_nan=False)
    is_anomalous: bool
    context_node_ids: tuple[str, ...] = ()
    predicted_embedding_ref: EmbeddingRef | None = None


@dataclass(frozen=True)
class ObjectJepaScoreResult:
    """Complete Phase 4 $S_{\\text{JEPA}}$ node and spatial residual heatmap result."""

    graph_id: str
    source_image_id: str
    object_class: str
    predictor_name: str
    node_scores: dict[str, NodeJepaScore]
    max_jepa_score: float
    mean_jepa_score: float
    is_anomalous: bool
    canonical_jepa_map: NDArray[np.float32] | None = None
    image_jepa_map: NDArray[np.float32] | None = None


class JepaManifest(BaseModel):
    """Top-level manifest persisted alongside ``jepa_predictor.pt`` on disk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    jepa_version: str = Field(default="1.0.0", min_length=1)
    dim: int = Field(gt=0)
    model_name: str = Field(min_length=1)
    layer: str = Field(min_length=1)
    archetype_vocab: tuple[str, ...] = Field(min_length=1)
    jepa_config: JepaConfig
    train_config: JepaTrainConfig
    embedding_config: EmbeddingConfig | None = None
    calibrations: dict[str, ArchetypeJepaCalibration]
    train_metrics: JepaTrainMetrics | None = None
