"""Phase 3 FAISS nominal memory bank, coreset selection, and S_mem scoring."""

from __future__ import annotations

from hfor.memory_bank.bank import FaissNominalMemoryBank, compute_tile_coverage_overlay
from hfor.memory_bank.coreset import match_nodes_to_slots, select_coreset_indices
from hfor.memory_bank.index import FaissVectorIndex
from hfor.memory_bank.types import (
    ArchetypeBankManifest,
    BankManifest,
    CalibrationStats,
    DistanceMetric,
    MemoryBankConfig,
    NodeMemoryScore,
    ObjectMemoryScoreResult,
    SlotPrototypeMeta,
    TileMemoryScore,
)

__all__ = [
    "ArchetypeBankManifest",
    "BankManifest",
    "CalibrationStats",
    "DistanceMetric",
    "FaissNominalMemoryBank",
    "FaissVectorIndex",
    "MemoryBankConfig",
    "NodeMemoryScore",
    "ObjectMemoryScoreResult",
    "SlotPrototypeMeta",
    "TileMemoryScore",
    "compute_tile_coverage_overlay",
    "match_nodes_to_slots",
    "select_coreset_indices",
]
