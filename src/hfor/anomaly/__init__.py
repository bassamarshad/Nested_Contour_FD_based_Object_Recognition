"""Hierarchical slot matching and Pass 1 micro-anomaly scoring."""

from hfor.anomaly.matcher import (
    MatcherConfig,
    SlotMatch,
    TreeMatchResult,
    identify_best_archetype,
    match_graph_to_archetype,
)
from hfor.anomaly.scorer import (
    InspectionReport,
    LocalizedAnomalyRegion,
    ScoringConfig,
    ShapeScorerMode,
    inspect_graph,
    inspect_image,
)

__all__ = [
    "InspectionReport",
    "LocalizedAnomalyRegion",
    "MatcherConfig",
    "ScoringConfig",
    "ShapeScorerMode",
    "SlotMatch",
    "TreeMatchResult",
    "identify_best_archetype",
    "inspect_graph",
    "inspect_image",
    "match_graph_to_archetype",
]
