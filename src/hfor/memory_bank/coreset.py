"""Deterministic greedy k-center coreset subsampling and zero-SciPy slot matching."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from hfor.embeddings.types import NodeEmbedding
from hfor.memory_bank.types import SlotPrototypeMeta


def select_coreset_indices(
    vectors: NDArray[np.float32],
    *,
    ratio: float = 1.0,
    max_vectors: int | None = None,
    seed: int = 42,
) -> NDArray[np.int64]:
    """Select representative vector indices via deterministic greedy k-center coreset."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        msg = f"Expected 2D vector array (N, D), got shape {arr.shape}."
        raise ValueError(msg)
    total = arr.shape[0]
    if total == 0:
        return np.empty(0, dtype=np.int64)
    if not (0.0 < ratio <= 1.0):
        msg = f"coreset ratio must be in (0.0, 1.0], got {ratio}."
        raise ValueError(msg)

    target = max(1, round(float(total) * ratio))
    if max_vectors is not None:
        target = min(target, max_vectors)
    if target >= total:
        return np.arange(total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    first_idx = int(rng.integers(0, total))
    selected = [first_idx]

    diff = arr - arr[first_idx : first_idx + 1]
    min_sq_dists = np.sum(diff * diff, axis=1)
    min_sq_dists[first_idx] = -1.0

    for _ in range(1, target):
        next_idx = int(np.argmax(min_sq_dists))
        selected.append(next_idx)
        diff_next = arr - arr[next_idx : next_idx + 1]
        sq_dists_next = np.sum(diff_next * diff_next, axis=1)
        min_sq_dists = np.minimum(min_sq_dists, sq_dists_next)
        min_sq_dists[next_idx] = -1.0

    return np.sort(np.asarray(selected, dtype=np.int64))


def _solve_exact_assignment(
    cost_matrix: NDArray[np.float64],
    tolerance: float,
) -> dict[int, int]:
    """Exact minimum-cost partial one-to-one assignment for small bipartite graphs."""
    n_rows, n_cols = cost_matrix.shape
    best_cost = float("inf")
    best_matches: dict[int, int] = {}

    row_mins = [
        min((float(cost_matrix[r, c]) for c in range(n_cols)), default=tolerance)
        for r in range(n_rows)
    ]

    def _dfs(
        row: int,
        used_cols: int,
        cur_cost: float,
        cur_matches: dict[int, int],
    ) -> None:
        nonlocal best_cost, best_matches
        if row == n_rows:
            # Prefer more matched nodes first, then lower cost.
            cur_score = cur_cost - float(len(cur_matches)) * (tolerance + 1.0)
            best_score = best_cost - float(len(best_matches)) * (tolerance + 1.0)
            if cur_score < best_score - 1e-12:
                best_cost = cur_cost
                best_matches = dict(cur_matches)
            return

        # Branch-and-bound lower bound on optimistic remaining score
        rem_rows = n_rows - row
        optimistic_matches = len(cur_matches) + min(rem_rows, n_cols - used_cols.bit_count())
        optimistic_score = (cur_cost + sum(row_mins[row:])) - float(optimistic_matches) * (
            tolerance + 1.0
        )
        best_score = best_cost - float(len(best_matches)) * (tolerance + 1.0)
        if optimistic_score >= best_score - 1e-12:
            return

        for col in range(n_cols):
            if used_cols & (1 << col):
                continue
            cost = float(cost_matrix[row, col])
            if cost <= tolerance:
                cur_matches[row] = col
                _dfs(row + 1, used_cols | (1 << col), cur_cost + cost, cur_matches)
                del cur_matches[row]

        # Allow leaving this node unmatched (e.g. extra child beyond tolerance)
        _dfs(row + 1, used_cols, cur_cost, cur_matches)

    _dfs(0, 0, 0.0, {})
    return best_matches


def match_nodes_to_slots(
    nodes: Sequence[NodeEmbedding],
    slot_metas: Mapping[str, SlotPrototypeMeta],
    *,
    geometry_tolerance: float = 0.45,
) -> dict[str, str | None]:
    """Match detected ``NodeEmbedding``s to canonical slot prototypes without SciPy.

    1. Direct match when ``node.slot_id`` is present in ``slot_metas``.
    2. Depth-0 root nodes match the depth-0 slot automatically when present.
    3. Remaining nodes without explicit slots (e.g., neural localizer outputs) match
       one-to-one per depth minimizing canonical relative offset distance + label mismatch.
    """
    assignments: dict[str, str | None] = {node.node_id: None for node in nodes}
    used_slots: set[str] = set()

    # Pass 1: explicit slot_id matches
    for node in nodes:
        if (
            node.slot_id is not None
            and node.slot_id in slot_metas
            and node.slot_id not in used_slots
        ):
            assignments[node.node_id] = node.slot_id
            used_slots.add(node.slot_id)

    # Pass 2: root node match by depth == 0
    root_slots = [
        sid for sid, meta in slot_metas.items() if meta.depth == 0 and sid not in used_slots
    ]
    if root_slots:
        for node in nodes:
            if node.depth == 0 and assignments[node.node_id] is None:
                assignments[node.node_id] = root_slots[0]
                used_slots.add(root_slots[0])
                break

    # Pass 3: geometric one-to-one assignment per depth level
    unmatched_by_depth: dict[int, list[NodeEmbedding]] = {}
    for node in nodes:
        if assignments[node.node_id] is None:
            unmatched_by_depth.setdefault(node.depth, []).append(node)

    slots_by_depth: dict[int, list[SlotPrototypeMeta]] = {}
    for sid, meta in slot_metas.items():
        if sid not in used_slots:
            slots_by_depth.setdefault(meta.depth, []).append(meta)

    for depth, depth_nodes in unmatched_by_depth.items():
        depth_slots = slots_by_depth.get(depth, [])
        if not depth_slots:
            continue

        n_rows = len(depth_nodes)
        n_cols = len(depth_slots)
        cost_matrix = np.full((n_rows, n_cols), fill_value=1e9, dtype=np.float64)
        for r, node in enumerate(depth_nodes):
            for c, meta in enumerate(depth_slots):
                dist = math.hypot(
                    node.relative_center.x - meta.mean_relative_center.x,
                    node.relative_center.y - meta.mean_relative_center.y,
                )
                label_penalty = 0.0 if node.class_label == meta.class_label else 0.15
                cost_matrix[r, c] = dist + label_penalty

        if n_rows <= 8 and n_cols <= 8:
            matched_pairs = _solve_exact_assignment(cost_matrix, geometry_tolerance)
            for r, c in matched_pairs.items():
                slot_id = depth_slots[c].slot_id
                assignments[depth_nodes[r].node_id] = slot_id
                used_slots.add(slot_id)
        else:
            candidates: list[tuple[float, int, int]] = []
            for r in range(n_rows):
                for c in range(n_cols):
                    cost = float(cost_matrix[r, c])
                    if cost <= geometry_tolerance:
                        candidates.append((cost, r, c))
            candidates.sort()
            taken_rows: set[int] = set()
            taken_cols: set[int] = set()
            for _, r, c in candidates:
                if r in taken_rows or c in taken_cols:
                    continue
                taken_rows.add(r)
                taken_cols.add(c)
                slot_id = depth_slots[c].slot_id
                assignments[depth_nodes[r].node_id] = slot_id
                used_slots.add(slot_id)

    return assignments
