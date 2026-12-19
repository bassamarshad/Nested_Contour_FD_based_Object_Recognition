"""Phase 4 PyTorch JEPA latent predictor, training, calibration, and S_JEPA scoring."""

from __future__ import annotations

from hfor.jepa.predictor import (
    HierarchicalJepaPredictor,
    JepaPredictorRunner,
    compute_jepa_loss,
    train_jepa_predictor,
)
from hfor.jepa.types import (
    ArchetypeJepaCalibration,
    JepaConfig,
    JepaManifest,
    JepaPredictorArch,
    JepaTrainConfig,
    JepaTrainMetrics,
    NodeJepaScore,
    ObjectJepaScoreResult,
)

__all__ = [
    "ArchetypeJepaCalibration",
    "HierarchicalJepaPredictor",
    "JepaConfig",
    "JepaManifest",
    "JepaPredictorArch",
    "JepaPredictorRunner",
    "JepaTrainConfig",
    "JepaTrainMetrics",
    "NodeJepaScore",
    "ObjectJepaScoreResult",
    "compute_jepa_loss",
    "train_jepa_predictor",
]
