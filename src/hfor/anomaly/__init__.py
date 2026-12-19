"""Phase 4 structural delta, fused scoring (S_mem + S_JEPA + S_struct), and unified pipeline."""

from __future__ import annotations

from hfor.anomaly.pipeline import Pass2AnomalyPipeline
from hfor.anomaly.scorer import (
    FusedAnomalyScorer,
    collect_predicted_anomaly_bboxes,
    extract_residual_defect_bboxes,
    summarize_fused_results,
)
from hfor.anomaly.structural import NominalStructuralModel
from hfor.anomaly.types import (
    ArchetypeStructuralModel,
    FusedScorerConfig,
    MissingSlotDetection,
    NodeFusedScore,
    NodeStructuralScore,
    ObjectFusedAnomalyResult,
    ObjectStructuralScoreResult,
    Pass2PipelineManifest,
    SlotStructuralPrototype,
    StageTimingMs,
    StructuralConfig,
    StructuralModelManifest,
)

__all__ = [
    "ArchetypeStructuralModel",
    "FusedAnomalyScorer",
    "FusedScorerConfig",
    "MissingSlotDetection",
    "NodeFusedScore",
    "NodeStructuralScore",
    "NominalStructuralModel",
    "ObjectFusedAnomalyResult",
    "ObjectStructuralScoreResult",
    "Pass2AnomalyPipeline",
    "Pass2PipelineManifest",
    "SlotStructuralPrototype",
    "StageTimingMs",
    "StructuralConfig",
    "StructuralModelManifest",
    "collect_predicted_anomaly_bboxes",
    "extract_residual_defect_bboxes",
    "summarize_fused_results",
]
