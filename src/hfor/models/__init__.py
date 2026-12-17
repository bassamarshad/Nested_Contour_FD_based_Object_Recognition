"""Nominal statistical reference banks and per-slot anomaly scorers."""

from hfor.models.features import (
    ShapeFeatureConfig,
    canonicalize_contour_in_frame,
    compute_node_area,
    compute_symmetry_aware_procrustes_metrics,
    extract_shape_feature_vector,
    feature_sigma_floor,
    rotate_points_xy,
)
from hfor.models.reference_bank import (
    BANK_VERSION,
    ArchetypeReferenceModel,
    NominalReferenceBank,
    SlotPrototype,
    build_template_archetype_from_graph,
    fit_archetype_model,
    fit_reference_bank_from_dataset,
    fit_reference_bank_from_graphs,
    load_reference_bank,
    save_reference_bank,
)
from hfor.models.scorers import (
    SlotScoreOutput,
    SlotScorerParameters,
    SlotStatisticalScorer,
    StatisticalScorerConfig,
)

__all__ = [
    "BANK_VERSION",
    "ArchetypeReferenceModel",
    "NominalReferenceBank",
    "ShapeFeatureConfig",
    "SlotPrototype",
    "SlotScoreOutput",
    "SlotScorerParameters",
    "SlotStatisticalScorer",
    "StatisticalScorerConfig",
    "build_template_archetype_from_graph",
    "canonicalize_contour_in_frame",
    "compute_node_area",
    "compute_symmetry_aware_procrustes_metrics",
    "extract_shape_feature_vector",
    "feature_sigma_floor",
    "fit_archetype_model",
    "fit_reference_bank_from_dataset",
    "fit_reference_bank_from_graphs",
    "load_reference_bank",
    "rotate_points_xy",
    "save_reference_bank",
]
