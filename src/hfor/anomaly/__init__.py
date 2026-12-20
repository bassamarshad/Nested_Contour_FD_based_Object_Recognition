"""Phase 4 structural delta, fused scoring (S_mem + S_JEPA + S_struct), and unified pipeline."""

from __future__ import annotations

from hfor.anomaly.bundle import (
    BundleIntegrityError,
    compute_bundle_checksums,
    derive_bundle_id,
    verify_pipeline_bundle,
)
from hfor.anomaly.calibration import (
    OperatingCalibrationConfig,
    calibrate_operating_thresholds,
)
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
    CategoryOperatingThreshold,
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
    "BundleIntegrityError",
    "CategoryOperatingThreshold",
    "FusedAnomalyScorer",
    "FusedScorerConfig",
    "MissingSlotDetection",
    "NodeFusedScore",
    "NodeStructuralScore",
    "NominalStructuralModel",
    "ObjectFusedAnomalyResult",
    "ObjectStructuralScoreResult",
    "OperatingCalibrationConfig",
    "Pass2AnomalyPipeline",
    "Pass2PipelineManifest",
    "SlotStructuralPrototype",
    "StageTimingMs",
    "StructuralConfig",
    "StructuralModelManifest",
    "calibrate_operating_thresholds",
    "collect_predicted_anomaly_bboxes",
    "compute_bundle_checksums",
    "derive_bundle_id",
    "extract_residual_defect_bboxes",
    "summarize_fused_results",
    "verify_pipeline_bundle",
]
