"""Hierarchical slot matching and Pass 1 micro-anomaly scoring."""

from hfor.anomaly.matcher import (
    MatcherConfig,
    SlotMatch,
    TreeMatchResult,
    identify_best_archetype,
    match_graph_to_archetype,
)
from hfor.anomaly.scorer import (
    BankInspector,
    CompiledBankScorers,
    InspectionReport,
    LocalizedAnomalyRegion,
    ScoringConfig,
    ShapeScorerMode,
    compile_bank_scorers,
    inspect_graph,
    inspect_image,
    inspect_scene,
)

__all__ = [
    "BankInspector",
    "CompiledBankScorers",
    "InspectionReport",
    "LocalizedAnomalyRegion",
    "MatcherConfig",
    "ScoringConfig",
    "ShapeScorerMode",
    "SlotMatch",
    "TreeMatchResult",
    "compile_bank_scorers",
    "identify_best_archetype",
    "inspect_graph",
    "inspect_image",
    "inspect_scene",
    "match_graph_to_archetype",
]
