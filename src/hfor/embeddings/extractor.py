"""Hierarchical node and parent-masked tile embedding extraction for Phase 3."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.embeddings.encoders import DenseVisualEncoder, build_encoder
from hfor.embeddings.types import (
    EmbeddingBackend,
    EmbeddingConfig,
    NodeEmbedding,
    NodeExtractionMode,
    ObjectEmbeddingBundle,
    TileEmbedding,
)
from hfor.localization.types import CanonicalParentCrop, LocalizedObjectResult
from hfor.schema.graph import EmbeddingRef, HierarchyGraph, HierarchyNode, Point2D


def _normalize_vector(vec: NDArray[np.float32], *, normalize: bool) -> NDArray[np.float32]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if not normalize:
        return arr
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return arr
    return np.asarray(arr / norm, dtype=np.float32)


def build_embedding_ref(
    vector: NDArray[np.float32],
    *,
    model_name: str,
    layer: str,
    index_key: str | None = None,
    uri: str | None = None,
    inline_vector: bool = False,
) -> EmbeddingRef:
    """Build a canonical ``HierarchyGraph`` v1.0.0 ``EmbeddingRef``."""
    vec_tuple = tuple(float(v) for v in vector.reshape(-1)) if inline_vector else None
    return EmbeddingRef(
        model_name=model_name,
        dim=int(vector.size),
        layer=layer,
        vector=vec_tuple,
        index_key=index_key,
        uri=uri,
    )


def _rasterize_canonical_bbox(
    crop: CanonicalParentCrop,
    node: HierarchyNode,
) -> NDArray[np.uint8]:
    canvas = crop.transform.canvas_size
    c_bbox = crop.transform.to_canonical_bbox(node.bbox)
    x0 = max(0, min(canvas - 1, round(c_bbox.x_min)))
    y0 = max(0, min(canvas - 1, round(c_bbox.y_min)))
    x1 = max(x0 + 1, min(canvas, round(c_bbox.x_max)))
    y1 = max(y0 + 1, min(canvas, round(c_bbox.y_max)))
    mask = np.zeros((canvas, canvas), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask


def _canonical_relative_center(
    mask: NDArray[np.uint8],
    *,
    canvas_size: int,
    parent_scale: float,
    fallback_point: Point2D,
) -> Point2D:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return fallback_point
    half = float(canvas_size) / 2.0
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    return Point2D(x=(cx - half) / parent_scale, y=(cy - half) / parent_scale)


def _pool_patch_grid_with_mask(
    patch_grid: NDArray[np.float32],
    mask: NDArray[np.uint8],
    *,
    normalize: bool,
) -> NDArray[np.float32]:
    """Area-weighted pooling of ``(H_p, W_p, D)`` patch embeddings over ``mask``."""
    h_p, w_p, _ = patch_grid.shape
    mask_f = (mask > 0).astype(np.float32)
    active_count = float(np.count_nonzero(mask_f > 0.0))
    if active_count <= 0.0:
        pooled = np.mean(patch_grid, axis=(0, 1))
        return _normalize_vector(pooled, normalize=normalize)

    weights = cv2.resize(mask_f, (w_p, h_p), interpolation=cv2.INTER_AREA)
    weight_sum = float(np.sum(weights))
    if weight_sum > 1e-5:
        pooled = np.sum(patch_grid * weights[..., None], axis=(0, 1)) / weight_sum
        return _normalize_vector(pooled, normalize=normalize)

    # Fallback for tiny masks (< 1 patch cell): sample nearest patch cell to mask centroid.
    ys, xs = np.nonzero(mask_f > 0.0)
    mh, mw = mask.shape[:2]
    cy_norm = float(np.mean(ys)) / max(float(mh), 1.0)
    cx_norm = float(np.mean(xs)) / max(float(mw), 1.0)
    gy = max(0, min(h_p - 1, round(cy_norm * float(h_p - 1))))
    gx = max(0, min(w_p - 1, round(cx_norm * float(w_p - 1))))
    return _normalize_vector(patch_grid[gy, gx], normalize=normalize)


def _extract_foreground_patch_data(
    patch_grid: NDArray[np.float32],
    mask: NDArray[np.uint8],
    *,
    crop_window: tuple[int, int, int, int],
    normalize: bool,
    max_patches: int = 384,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Extract foreground ``(vectors, local_uv, canonical_bboxes)`` inside ``mask``."""
    h_p, w_p, dim = patch_grid.shape
    mask_f = (mask > 0).astype(np.float32)
    fg_mask: NDArray[np.bool_]
    if float(np.count_nonzero(mask_f > 0.0)) <= 0.0:
        fg_mask = np.ones((h_p, w_p), dtype=bool)
    else:
        weights = cv2.resize(mask_f, (w_p, h_p), interpolation=cv2.INTER_AREA)
        fg_mask = weights >= 0.35
        if not np.any(fg_mask):
            fg_mask = weights > 0.0
        if not np.any(fg_mask):
            ys, xs = np.nonzero(mask_f > 0.0)
            mh, mw = mask.shape[:2]
            gy = max(0, min(h_p - 1, round((float(np.mean(ys)) / max(float(mh), 1.0)) * (h_p - 1))))
            gx = max(0, min(w_p - 1, round((float(np.mean(xs)) / max(float(mw), 1.0)) * (w_p - 1))))
            fg_mask = np.zeros((h_p, w_p), dtype=bool)
            fg_mask[gy, gx] = True

    ys_g, xs_g = np.nonzero(fg_mask)
    arr = np.asarray(patch_grid[ys_g, xs_g], dtype=np.float32).reshape(-1, dim)

    xs_f = xs_g.astype(np.float32)
    ys_f = ys_g.astype(np.float32)
    u_lo, u_hi = float(np.min(xs_f)), float(np.max(xs_f))
    v_lo, v_hi = float(np.min(ys_f)), float(np.max(ys_f))
    u_norm = 2.0 * (xs_f - u_lo) / (u_hi - u_lo) - 1.0 if u_hi > u_lo else np.zeros_like(xs_f)
    v_norm = 2.0 * (ys_f - v_lo) / (v_hi - v_lo) - 1.0 if v_hi > v_lo else np.zeros_like(ys_f)
    positions = np.stack([u_norm, v_norm], axis=1).astype(np.float32)

    rx0, ry0, rx1, ry1 = crop_window
    cw = float(max(rx1 - rx0, 1))
    ch = float(max(ry1 - ry0, 1))
    cx0 = float(rx0) + (xs_f / float(w_p)) * cw
    cx1 = float(rx0) + ((xs_f + 1.0) / float(w_p)) * cw
    cy0 = float(ry0) + (ys_f / float(h_p)) * ch
    cy1 = float(ry0) + ((ys_f + 1.0) / float(h_p)) * ch
    bboxes = np.stack([cx0, cy0, cx1, cy1], axis=1).astype(np.float32)

    if arr.shape[0] > max_patches:
        step_idx = np.linspace(0, arr.shape[0] - 1, num=max_patches, dtype=np.int64)
        arr = arr[step_idx]
        positions = positions[step_idx]
        bboxes = bboxes[step_idx]
    if normalize and arr.shape[0] > 0:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = np.asarray(arr / np.maximum(norms, 1e-8), dtype=np.float32)
    return arr, positions, bboxes


def _extract_node_crop(
    canonical_rgb: NDArray[np.uint8],
    node_mask: NDArray[np.uint8],
    *,
    padding_ratio: float,
    min_crop_size: int,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], tuple[int, int, int, int]]:
    height, width = canonical_rgb.shape[:2]
    ys, xs = np.nonzero(node_mask > 0)
    if len(xs) == 0:
        return canonical_rgb, node_mask, (0, 0, width, height)

    x0 = int(np.min(xs))
    y0 = int(np.min(ys))
    x1 = int(np.max(xs)) + 1
    y1 = int(np.max(ys)) + 1
    bw = x1 - x0
    bh = y1 - y0

    side = max(min_crop_size, round(float(max(bw, bh)) * (1.0 + 2.0 * padding_ratio)))
    cx = 0.5 * float(x0 + x1)
    cy = 0.5 * float(y0 + y1)

    half = 0.5 * float(side)
    rx0 = max(0, round(cx - half))
    ry0 = max(0, round(cy - half))
    rx1 = min(width, rx0 + side)
    ry1 = min(height, ry0 + side)
    rx0 = max(0, rx1 - side)
    ry0 = max(0, ry1 - side)

    rgb_crop = canonical_rgb[ry0:ry1, rx0:rx1].copy()
    mask_crop = node_mask[ry0:ry1, rx0:rx1].copy()
    return rgb_crop, mask_crop, (rx0, ry0, rx1, ry1)


class HierarchicalEmbeddingExtractor:
    """Extracts parent, child, and parent-masked multi-scale tile embeddings."""

    def __init__(
        self,
        encoder: DenseVisualEncoder | None = None,
        *,
        config: EmbeddingConfig | None = None,
    ) -> None:
        self.config = config if config is not None else EmbeddingConfig()
        self.encoder: DenseVisualEncoder = (
            encoder if encoder is not None else build_encoder(self.config)
        )

    @property
    def normalize_embeddings(self) -> bool:
        """Whether extracted node and tile embeddings are L2-normalized."""
        if self.config.backend == EmbeddingBackend.DINOV2:
            return self.config.dinov2.normalize_embeddings
        return self.config.multiscale_patch.normalize_embeddings

    def extract_object(self, localized: LocalizedObjectResult) -> ObjectEmbeddingBundle:
        """Extract dense canonical parent, node, and tile embeddings for ``localized``."""
        graph = localized.graph
        crop = localized.canonical_crop
        canvas_size = crop.transform.canvas_size
        parent_area = float(max(int(np.count_nonzero(crop.canonical_parent_mask > 0)), 1))
        parent_scale = math.sqrt(parent_area)
        norm_flag = self.normalize_embeddings

        node_masks_canonical: dict[str, NDArray[np.uint8]] = {}
        for node in graph.nodes:
            if node.parent_id is None:
                node_masks_canonical[node.node_id] = crop.canonical_parent_mask
            elif node.node_id in crop.canonical_child_masks:
                node_masks_canonical[node.node_id] = crop.canonical_child_masks[node.node_id]
            else:
                node_masks_canonical[node.node_id] = _rasterize_canonical_bbox(crop, node)

        mode = self.config.node_extraction_mode
        crop_node_ids: list[str] = []
        crop_rgbs: list[NDArray[np.uint8]] = []
        crop_masks: list[NDArray[np.uint8]] = []
        crop_windows: list[tuple[int, int, int, int]] = []
        if mode in (NodeExtractionMode.FOCUSED_CROP, NodeExtractionMode.HYBRID):
            for node in graph.nodes:
                if mode == NodeExtractionMode.HYBRID and node.parent_id is None:
                    continue
                rgb_c, mask_c, win_c = _extract_node_crop(
                    crop.canonical_rgb,
                    node_masks_canonical[node.node_id],
                    padding_ratio=self.config.crop_padding_ratio,
                    min_crop_size=self.config.min_crop_size,
                )
                crop_node_ids.append(node.node_id)
                crop_rgbs.append(rgb_c)
                crop_masks.append(mask_c)
                crop_windows.append(win_c)

        tiles = localized.tile_grid.tiles
        crop_vecs: dict[str, NDArray[np.float32]] = {}
        crop_patch_data: dict[
            str, tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]
        ] = {}
        tile_embeddings: list[TileEmbedding] = []

        if self.config.unified_batch_encoding and (crop_rgbs or tiles):
            combined_images: list[NDArray[np.uint8]] = [crop.canonical_rgb]
            combined_images.extend(crop_rgbs)
            combined_images.extend(tile.rgb for tile in tiles)
            combined_out = self.encoder.encode_batch(combined_images)
            model_name = combined_out.model_name
            layer_name = combined_out.layer

            dense_feature_map = np.asarray(combined_out.patch_grids[0], dtype=np.float32)
            parent_global = np.asarray(combined_out.global_tokens[0], dtype=np.float32)

            crop_offset = 1
            for idx, nid in enumerate(crop_node_ids):
                grid_idx = crop_offset + idx
                crop_vecs[nid] = _pool_patch_grid_with_mask(
                    combined_out.patch_grids[grid_idx],
                    crop_masks[idx],
                    normalize=norm_flag,
                )
                crop_patch_data[nid] = _extract_foreground_patch_data(
                    combined_out.patch_grids[grid_idx],
                    crop_masks[idx],
                    crop_window=crop_windows[idx],
                    normalize=norm_flag,
                    max_patches=self.config.max_node_patches,
                )

            tile_offset = crop_offset + len(crop_rgbs)
            for idx, tile in enumerate(tiles):
                t_vec = _pool_patch_grid_with_mask(
                    combined_out.patch_grids[tile_offset + idx],
                    tile.mask,
                    normalize=norm_flag,
                )
                t_key = f"{graph.graph_id}:tile:{tile.spec.tile_id}"
                t_ref = build_embedding_ref(
                    t_vec,
                    model_name=model_name,
                    layer=layer_name,
                    index_key=t_key,
                    inline_vector=self.config.inline_vectors,
                )
                tile_embeddings.append(
                    TileEmbedding(
                        spec=tile.spec,
                        vector=t_vec,
                        embedding_ref=t_ref,
                    )
                )
        else:
            parent_out = self.encoder.encode_batch([crop.canonical_rgb])
            model_name = parent_out.model_name
            layer_name = parent_out.layer
            dense_feature_map = np.asarray(parent_out.patch_grids[0], dtype=np.float32)
            parent_global = np.asarray(parent_out.global_tokens[0], dtype=np.float32)

            if crop_rgbs:
                crop_out = self.encoder.encode_batch(crop_rgbs)
                for idx, nid in enumerate(crop_node_ids):
                    crop_vecs[nid] = _pool_patch_grid_with_mask(
                        crop_out.patch_grids[idx],
                        crop_masks[idx],
                        normalize=norm_flag,
                    )
                    crop_patch_data[nid] = _extract_foreground_patch_data(
                        crop_out.patch_grids[idx],
                        crop_masks[idx],
                        crop_window=crop_windows[idx],
                        normalize=norm_flag,
                        max_patches=self.config.max_node_patches,
                    )

            if tiles:
                tile_out = self.encoder.encode_batch([tile.rgb for tile in tiles])
                for idx, tile in enumerate(tiles):
                    t_vec = _pool_patch_grid_with_mask(
                        tile_out.patch_grids[idx],
                        tile.mask,
                        normalize=norm_flag,
                    )
                    t_key = f"{graph.graph_id}:tile:{tile.spec.tile_id}"
                    t_ref = build_embedding_ref(
                        t_vec,
                        model_name=tile_out.model_name,
                        layer=tile_out.layer,
                        index_key=t_key,
                        inline_vector=self.config.inline_vectors,
                    )
                    tile_embeddings.append(
                        TileEmbedding(
                            spec=tile.spec,
                            vector=t_vec,
                            embedding_ref=t_ref,
                        )
                    )

        full_window = (0, 0, canvas_size, canvas_size)
        node_embeddings: dict[str, NodeEmbedding] = {}
        for node in graph.nodes:
            n_mask = node_masks_canonical[node.node_id]
            dense_vec = _pool_patch_grid_with_mask(
                dense_feature_map,
                n_mask,
                normalize=norm_flag,
            )
            if node.parent_id is None:
                dense_vec = _normalize_vector(
                    0.5 * dense_vec + 0.5 * parent_global,
                    normalize=norm_flag,
                )

            if mode == NodeExtractionMode.DENSE_MASK_POOL or node.node_id not in crop_vecs:
                final_vec = dense_vec
            elif mode == NodeExtractionMode.FOCUSED_CROP:
                final_vec = crop_vecs[node.node_id]
            else:
                w_crop = self.config.hybrid_crop_weight
                final_vec = _normalize_vector(
                    (1.0 - w_crop) * dense_vec + w_crop * crop_vecs[node.node_id],
                    normalize=norm_flag,
                )

            patch_data = crop_patch_data.get(node.node_id)
            if patch_data is None:
                patch_data = _extract_foreground_patch_data(
                    dense_feature_map,
                    n_mask,
                    crop_window=full_window,
                    normalize=norm_flag,
                    max_patches=self.config.max_node_patches,
                )
            node_patch_vecs, node_patch_pos, node_patch_bboxes = patch_data

            rel_center = (
                Point2D(x=0.0, y=0.0)
                if node.parent_id is None
                else _canonical_relative_center(
                    n_mask,
                    canvas_size=canvas_size,
                    parent_scale=parent_scale,
                    fallback_point=node.relative_geometry.offset,
                )
            )
            index_key = f"{graph.graph_id}:node:{node.node_id}"
            emb_ref = build_embedding_ref(
                final_vec,
                model_name=model_name,
                layer=layer_name,
                index_key=index_key,
                inline_vector=self.config.inline_vectors,
            )
            node_embeddings[node.node_id] = NodeEmbedding(
                node_id=node.node_id,
                slot_id=node.slot_id,
                class_label=node.class_label,
                depth=node.depth,
                relative_center=rel_center,
                vector=final_vec,
                embedding_ref=emb_ref,
                patch_vectors=node_patch_vecs,
                patch_positions=node_patch_pos,
                patch_canonical_bboxes=node_patch_bboxes,
            )

        parent_embedding = node_embeddings[graph.root_node_id]
        return ObjectEmbeddingBundle(
            graph_id=graph.graph_id,
            source_image_id=graph.source_image_id,
            object_class=graph.object_class,
            parent_node_id=graph.root_node_id,
            model_name=model_name,
            layer=layer_name,
            dim=self.encoder.embedding_dim,
            parent_embedding=parent_embedding,
            node_embeddings=node_embeddings,
            tile_embeddings=tuple(tile_embeddings),
            dense_feature_map=dense_feature_map,
        )


def attach_embeddings_to_graph(
    graph: HierarchyGraph,
    bundle: ObjectEmbeddingBundle,
    *,
    inline_vectors: bool | None = None,
) -> HierarchyGraph:
    """Return a copy of ``graph`` with ``EmbeddingRef`` attached to every node."""
    updated_nodes: list[HierarchyNode] = []
    for node in graph.nodes:
        node_emb = bundle.node_embeddings.get(node.node_id)
        if node_emb is None:
            updated_nodes.append(node)
            continue
        if inline_vectors is None:
            emb_ref = node_emb.embedding_ref
        else:
            emb_ref = build_embedding_ref(
                node_emb.vector,
                model_name=bundle.model_name,
                layer=bundle.layer,
                index_key=node_emb.embedding_ref.index_key,
                uri=node_emb.embedding_ref.uri,
                inline_vector=inline_vectors,
            )
        updated_nodes.append(node.model_copy(update={"embedding_ref": emb_ref}))
    return graph.model_copy(update={"nodes": tuple(updated_nodes)})
