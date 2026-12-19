"""Typed FAISS vector index wrapper with LOO filtering and spatial patch retrieval."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

from hfor.memory_bank.types import DistanceMetric


def _l2_normalize_rows(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.maximum(norms, 1e-8)
    return np.asarray(arr / safe, dtype=np.float32)


def _compute_appearance_distances(
    query: NDArray[np.float32],
    refs: NDArray[np.float32],
    metric: DistanceMetric,
) -> NDArray[np.float32]:
    """Compute exact Euclidean L2 or cosine distance between ``query`` (D,) and ``refs`` (M, D)."""
    if metric == DistanceMetric.COSINE:
        dots = refs @ query
        return np.asarray(np.clip(1.0 - dots, 0.0, 2.0), dtype=np.float32)
    diff = refs - query[None, :]
    return np.asarray(np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0)), dtype=np.float32)


class FaissVectorIndex:
    """Typed wrapper over ``faiss-cpu`` flat indices with LOO and spatial support."""

    def __init__(
        self,
        *,
        dim: int,
        metric: DistanceMetric = DistanceMetric.L2,
        spatial_pos_weight: float = 0.0,
        vectors: NDArray[np.float32] | None = None,
        positions: NDArray[np.float32] | None = None,
        keys: Sequence[str] = (),
        sample_ids: Sequence[str] = (),
    ) -> None:
        if dim <= 0:
            msg = f"dim must be positive, got {dim}."
            raise ValueError(msg)
        self.dim = dim
        self.metric = metric
        self.spatial_pos_weight = float(spatial_pos_weight)

        self._faiss_mod: Any = faiss
        self._has_positions = positions is not None
        self._index_dim = dim + 2 if self._has_positions else dim

        if vectors is not None:
            vec_arr = np.ascontiguousarray(vectors, dtype=np.float32)
            if vec_arr.ndim != 2 or vec_arr.shape[1] != dim:
                msg = f"Expected vectors shape (N, {dim}), got {vec_arr.shape}."
                raise ValueError(msg)
            if metric == DistanceMetric.COSINE:
                vec_arr = _l2_normalize_rows(vec_arr)
        else:
            vec_arr = np.empty((0, dim), dtype=np.float32)

        if positions is not None:
            pos_arr = np.ascontiguousarray(positions, dtype=np.float32)
            if pos_arr.ndim != 2 or pos_arr.shape != (vec_arr.shape[0], 2):
                msg = f"Expected positions shape ({vec_arr.shape[0]}, 2), got {pos_arr.shape}."
                raise ValueError(msg)
            self._positions: NDArray[np.float32] | None = pos_arr
        else:
            self._positions = None

        if len(keys) != vec_arr.shape[0] or len(sample_ids) != vec_arr.shape[0]:
            msg = (
                f"keys ({len(keys)}) and sample_ids ({len(sample_ids)}) must match "
                f"vector count ({vec_arr.shape[0]})."
            )
            raise ValueError(msg)

        self._vectors = vec_arr
        self._keys = tuple(keys)
        self._sample_ids = tuple(sample_ids)
        self._index = self._build_faiss_index()

    def _build_faiss_index(self) -> Any:
        if self._has_positions or self.metric == DistanceMetric.L2:
            index = self._faiss_mod.IndexFlatL2(self._index_dim)
        else:
            index = self._faiss_mod.IndexFlatIP(self._index_dim)
        if self._vectors.shape[0] > 0:
            payload = self._make_index_payload(self._vectors, self._positions)
            index.add(payload)
        return index

    def _make_index_payload(
        self,
        vectors: NDArray[np.float32],
        positions: NDArray[np.float32] | None,
    ) -> NDArray[np.float32]:
        if self._has_positions:
            if positions is None:
                msg = "Query positions are required when searching a spatially indexed bank."
                raise ValueError(msg)
            scaled_pos = np.asarray(positions, dtype=np.float32) * self.spatial_pos_weight
            return np.ascontiguousarray(np.concatenate([vectors, scaled_pos], axis=1), np.float32)
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def __len__(self) -> int:
        return int(self._vectors.shape[0])

    @property
    def keys(self) -> tuple[str, ...]:
        """Ordered unique key per indexed vector."""
        return self._keys

    @property
    def sample_ids(self) -> tuple[str, ...]:
        """Source sample identifier per indexed vector (used for LOO filtering)."""
        return self._sample_ids

    @property
    def vectors(self) -> NDArray[np.float32]:
        """Stored ``(N, D)`` float32 vectors."""
        return self._vectors

    @property
    def positions(self) -> NDArray[np.float32] | None:
        """Optional ``(N, 2)`` canonical relative positions."""
        return self._positions

    def search(
        self,
        query_vectors: NDArray[np.float32],
        *,
        k: int = 5,
        query_positions: NDArray[np.float32] | None = None,
        exclude_sample_ids: Sequence[str] | None = None,
        spatial_radius: float | None = None,
    ) -> tuple[NDArray[np.float32], list[tuple[str, ...]]]:
        """Return mean top-k appearance distances and matched keys for ``query_vectors``.

        If ``exclude_sample_ids`` leaves zero eligible references for a query row,
        that row's distance is returned as ``-1.0`` with an empty key tuple.
        """
        q_vecs = np.ascontiguousarray(query_vectors, dtype=np.float32)
        if q_vecs.ndim != 2 or q_vecs.shape[1] != self.dim:
            msg = f"Expected query_vectors shape (M, {self.dim}), got {q_vecs.shape}."
            raise ValueError(msg)
        n_queries = q_vecs.shape[0]
        if n_queries == 0:
            return np.empty(0, dtype=np.float32), []
        if len(self) == 0:
            return np.full(n_queries, -1.0, dtype=np.float32), [() for _ in range(n_queries)]

        if self.metric == DistanceMetric.COSINE:
            q_vecs = _l2_normalize_rows(q_vecs)

        q_pos: NDArray[np.float32] | None = None
        if self._has_positions:
            if query_positions is None:
                msg = "query_positions must be supplied when searching a spatial index."
                raise ValueError(msg)
            q_pos = np.ascontiguousarray(query_positions, dtype=np.float32)
            if q_pos.shape != (n_queries, 2):
                msg = f"Expected query_positions shape ({n_queries}, 2), got {q_pos.shape}."
                raise ValueError(msg)

        if exclude_sample_ids is not None and len(exclude_sample_ids) != n_queries:
            msg = (
                f"exclude_sample_ids length ({len(exclude_sample_ids)}) must match "
                f"query count ({n_queries})."
            )
            raise ValueError(msg)

        need_filtering = exclude_sample_ids is not None or (
            self._has_positions and spatial_radius is not None
        )
        k_eff = min(k, len(self))
        k_cand = min(len(self), max(k_eff * 8, 64)) if need_filtering else k_eff

        q_payload = self._make_index_payload(q_vecs, q_pos)
        search_res: tuple[object, object] = self._index.search(q_payload, k_cand)
        cand_indices = np.asarray(search_res[1], dtype=np.int64)

        out_dists = np.full(n_queries, -1.0, dtype=np.float32)
        out_keys: list[tuple[str, ...]] = [() for _ in range(n_queries)]

        ref_codes: NDArray[np.int32] | None = None
        query_codes: NDArray[np.int32] | None = None
        if exclude_sample_ids is not None:
            sid_to_code: dict[str, int] = {}
            ref_list: list[int] = []
            for sid in self._sample_ids:
                code = sid_to_code.get(sid)
                if code is None:
                    code = len(sid_to_code)
                    sid_to_code[sid] = code
                ref_list.append(code)
            q_list: list[int] = []
            for sid in exclude_sample_ids:
                code = sid_to_code.get(sid)
                if code is None:
                    code = -1
                q_list.append(code)
            ref_codes = np.asarray(ref_list, dtype=np.int32)
            query_codes = np.asarray(q_list, dtype=np.int32)

        use_spatial = (
            self._positions is not None and q_pos is not None and spatial_radius is not None
        )
        chunk_size = 256
        for start in range(0, n_queries, chunk_size):
            end = min(n_queries, start + chunk_size)
            chunk_cands = cand_indices[start:end]
            safe_idx = np.maximum(chunk_cands, 0)
            valid = chunk_cands >= 0

            if ref_codes is not None and query_codes is not None:
                valid &= ref_codes[safe_idx] != query_codes[start:end, None]

            # Track rows with zero eligible candidates from k_cand before spatial filtering.
            has_eligible = np.any(valid, axis=1)
            if use_spatial and self._positions is not None and q_pos is not None:
                assert spatial_radius is not None
                cand_pos = self._positions[safe_idx]
                pos_diff = cand_pos - q_pos[start:end, None, :]
                pos_dists = np.linalg.norm(pos_diff, axis=2)
                within = valid & (pos_dists <= spatial_radius)
                any_within = np.any(within, axis=1, keepdims=True)
                valid = np.where(any_within, within, valid)

            q_chunk = q_vecs[start:end]
            cand_vecs = self._vectors[safe_idx]
            if self.metric == DistanceMetric.COSINE:
                dots = np.einsum("bkd,bd->bk", cand_vecs, q_chunk)
                app_dists = np.clip(1.0 - dots, 0.0, 2.0).astype(np.float32)
            else:
                diff = cand_vecs - q_chunk[:, None, :]
                app_dists = np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0)).astype(np.float32)

            masked_dists = np.where(valid, app_dists, np.inf)
            order_all = np.argsort(masked_dists, axis=1)[:, :k_eff]
            batch_rows = end - start
            for local_i in range(batch_rows):
                row_idx = start + local_i
                if not bool(has_eligible[local_i]):
                    if ref_codes is not None and query_codes is not None:
                        q_code = int(query_codes[row_idx])
                        eligible = np.flatnonzero(ref_codes != q_code)
                        if eligible.size == 0:
                            continue
                        if use_spatial and self._positions is not None and q_pos is not None:
                            assert spatial_radius is not None
                            p_dists = np.linalg.norm(
                                self._positions[eligible] - q_pos[row_idx : row_idx + 1],
                                axis=1,
                            )
                            within_fb = eligible[p_dists <= spatial_radius]
                            if within_fb.size > 0:
                                eligible = within_fb
                        fb_dists = _compute_appearance_distances(
                            q_vecs[row_idx],
                            self._vectors[eligible],
                            self.metric,
                        )
                        fb_order = np.argsort(fb_dists)[:k_eff]
                        out_dists[row_idx] = float(np.mean(fb_dists[fb_order]))
                        out_keys[row_idx] = tuple(self._keys[int(eligible[i])] for i in fb_order)
                    continue

                top_cols = order_all[local_i]
                top_vals = masked_dists[local_i, top_cols]
                finite_mask = np.isfinite(top_vals)
                if not np.any(finite_mask):
                    continue
                chosen_cols = top_cols[finite_mask]
                out_dists[row_idx] = float(np.mean(top_vals[finite_mask]))
                out_keys[row_idx] = tuple(
                    self._keys[int(chunk_cands[local_i, int(c)])] for c in chosen_cols
                )

        return out_dists, out_keys

    def save(self, directory: Path, stem: str) -> None:
        """Persist FAISS index, vectors, positions, and key metadata under ``directory``."""
        directory.mkdir(parents=True, exist_ok=True)
        self._faiss_mod.write_index(self._index, str(directory / f"{stem}.faiss"))
        np.save(directory / f"{stem}_vectors.npy", self._vectors)
        if self._positions is not None:
            np.save(directory / f"{stem}_positions.npy", self._positions)
        meta = {
            "dim": self.dim,
            "metric": self.metric.value,
            "spatial_pos_weight": self.spatial_pos_weight,
            "has_positions": self._has_positions,
            "keys": list(self._keys),
            "sample_ids": list(self._sample_ids),
        }
        (directory / f"{stem}_meta.json").write_text(
            json.dumps(meta, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path, stem: str) -> FaissVectorIndex:
        """Load a persisted ``FaissVectorIndex`` from ``directory`` without disk writes."""
        meta_path = directory / f"{stem}_meta.json"
        if not meta_path.is_file():
            msg = f"FAISS index metadata not found: {meta_path}"
            raise FileNotFoundError(msg)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vectors = np.load(directory / f"{stem}_vectors.npy").astype(np.float32)
        has_positions = bool(meta["has_positions"])
        positions: NDArray[np.float32] | None = None
        if has_positions:
            positions = np.load(directory / f"{stem}_positions.npy").astype(np.float32)

        instance = cls.__new__(cls)
        instance.dim = int(meta["dim"])
        instance.metric = DistanceMetric(str(meta["metric"]))
        instance.spatial_pos_weight = float(meta["spatial_pos_weight"])
        instance._faiss_mod = faiss
        instance._has_positions = has_positions
        instance._index_dim = instance.dim + 2 if has_positions else instance.dim
        instance._vectors = vectors
        instance._positions = positions
        instance._keys = tuple(str(k) for k in meta["keys"])
        instance._sample_ids = tuple(str(s) for s in meta["sample_ids"])
        faiss_path = directory / f"{stem}.faiss"
        if faiss_path.is_file():
            instance._index = instance._faiss_mod.read_index(str(faiss_path))
        else:
            instance._index = instance._build_faiss_index()
        return instance
