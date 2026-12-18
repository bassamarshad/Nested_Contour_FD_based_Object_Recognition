"""High-resolution multi-scale patch tiling inside canonicalized parent masks."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.localization.types import CanonicalParentCrop, PatchTile, PatchTileGrid, PatchTileSpec
from hfor.schema.graph import BoundingBox, Point2D


class TilingConfig(BaseModel):
    """Configuration for multi-scale sliding-window tiling inside canonical parent masks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scales: tuple[int, ...] = (64, 128)
    stride_ratio: float = Field(default=0.5, gt=0.0, le=1.0, allow_inf_nan=False)
    min_parent_coverage: float = Field(default=0.25, gt=0.0, le=1.0, allow_inf_nan=False)
    child_overlap_threshold: float = Field(default=0.10, gt=0.0, le=1.0, allow_inf_nan=False)
    output_tile_size: int | None = Field(default=None, ge=16, le=512)
    include_boundary_tiles: bool = True
    max_tiles_per_scale: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_scales(self) -> TilingConfig:
        if not self.scales:
            msg = "TilingConfig.scales must contain at least one positive tile size."
            raise ValueError(msg)
        for scale in self.scales:
            if scale < 16:
                msg = f"All tile scales must be >= 16 px, got {scale}."
                raise ValueError(msg)
        return self


def _axis_positions(
    start: int,
    end: int,
    window: int,
    stride: int,
    canvas_limit: int,
    include_boundary: bool,
) -> list[int]:
    """Compute sorted unique window top/left positions covering ``[start, end]``."""
    max_start = max(0, canvas_limit - window)
    lo = max(0, min(start, max_start))
    hi = max(lo, min(end - window, max_start))
    positions = list(range(lo, hi + 1, stride))
    if not positions:
        positions = [lo]
    if include_boundary and positions[-1] < hi:
        positions.append(hi)
    return sorted(set(positions))


def extract_multiscale_tiles(
    crop: CanonicalParentCrop,
    *,
    config: TilingConfig | None = None,
) -> PatchTileGrid:
    """Extract multi-scale parent-masked tiles with child linkage and image back-projections."""
    cfg = config if config is not None else TilingConfig()
    canvas_size = crop.transform.canvas_size
    parent_mask = crop.canonical_parent_mask
    parent_ys, parent_xs = np.nonzero(parent_mask > 0)
    if len(parent_xs) == 0:
        return PatchTileGrid(
            parent_node_id=crop.parent_node_id,
            canonical_size=canvas_size,
            scales=cfg.scales,
            tiles=(),
        )

    x0 = int(np.min(parent_xs))
    y0 = int(np.min(parent_ys))
    x1 = int(np.max(parent_xs)) + 1
    y1 = int(np.max(parent_ys)) + 1
    parent_area = float(len(parent_xs))
    parent_scale = math.sqrt(max(parent_area, 1.0))
    half_canvas = float(canvas_size) / 2.0

    child_areas: dict[str, int] = {
        cid: int(np.count_nonzero(cmask > 0)) for cid, cmask in crop.canonical_child_masks.items()
    }

    all_tiles: list[PatchTile] = []
    for scale_level, raw_scale in enumerate(cfg.scales):
        win = min(raw_scale, canvas_size)
        stride = max(1, round(win * cfg.stride_ratio))
        xs = _axis_positions(x0, x1, win, stride, canvas_size, cfg.include_boundary_tiles)
        ys = _axis_positions(y0, y1, win, stride, canvas_size, cfg.include_boundary_tiles)

        scale_tiles: list[PatchTile] = []
        win_area = float(win * win)
        for row_idx, ty in enumerate(ys):
            for col_idx, tx in enumerate(xs):
                mask_patch = parent_mask[ty : ty + win, tx : tx + win]
                coverage = float(np.count_nonzero(mask_patch > 0)) / win_area
                if coverage < cfg.min_parent_coverage:
                    continue

                rgb_patch = crop.canonical_rgb[ty : ty + win, tx : tx + win]
                if cfg.output_tile_size is not None and cfg.output_tile_size != win:
                    interp = cv2.INTER_AREA if cfg.output_tile_size < win else cv2.INTER_LINEAR
                    rgb_out = cv2.resize(
                        rgb_patch,
                        (cfg.output_tile_size, cfg.output_tile_size),
                        interpolation=interp,
                    )
                    mask_out = cv2.resize(
                        mask_patch,
                        (cfg.output_tile_size, cfg.output_tile_size),
                        interpolation=cv2.INTER_NEAREST,
                    )
                else:
                    rgb_out = rgb_patch.copy()
                    mask_out = mask_patch.copy()

                overlapping: list[tuple[float, str]] = []
                for cid, cmask in crop.canonical_child_masks.items():
                    c_area = child_areas[cid]
                    if c_area == 0:
                        continue
                    c_patch = cmask[ty : ty + win, tx : tx + win]
                    inter = int(np.count_nonzero(c_patch > 0))
                    if inter == 0:
                        continue
                    tile_ratio = float(inter) / win_area
                    child_ratio = float(inter) / float(c_area)
                    if (
                        tile_ratio >= cfg.child_overlap_threshold
                        or child_ratio >= cfg.child_overlap_threshold
                    ):
                        overlapping.append((max(tile_ratio, child_ratio), cid))

                overlapping.sort(key=lambda item: (-item[0], item[1]))
                overlapping_ids = tuple(cid for _, cid in overlapping)
                primary_child_id = overlapping_ids[0] if overlapping_ids else None

                canonical_bbox = BoundingBox(
                    x=float(tx),
                    y=float(ty),
                    width=float(win),
                    height=float(win),
                )
                cx = float(tx) + float(win) / 2.0
                cy = float(ty) + float(win) / 2.0
                rel_center = Point2D(
                    x=(cx - half_canvas) / parent_scale,
                    y=(cy - half_canvas) / parent_scale,
                )
                spec = PatchTileSpec(
                    tile_id=f"{crop.parent_node_id}_s{scale_level}_r{row_idx}_c{col_idx}",
                    parent_node_id=crop.parent_node_id,
                    scale_level=scale_level,
                    tile_size=win,
                    stride=stride,
                    grid_row=row_idx,
                    grid_col=col_idx,
                    canonical_bbox=canonical_bbox,
                    image_bbox=crop.transform.to_image_bbox(canonical_bbox),
                    image_quad=crop.transform.to_image_quad(canonical_bbox),
                    relative_center=rel_center,
                    parent_mask_coverage=min(1.0, max(0.0, coverage)),
                    overlapping_child_ids=overlapping_ids,
                    primary_child_id=primary_child_id,
                )
                scale_tiles.append(
                    PatchTile(
                        spec=spec,
                        rgb=np.asarray(rgb_out, dtype=np.uint8),
                        mask=np.asarray(mask_out, dtype=np.uint8),
                    )
                )

        if cfg.max_tiles_per_scale is not None and len(scale_tiles) > cfg.max_tiles_per_scale:
            ranked = sorted(
                scale_tiles,
                key=lambda t: (-t.spec.parent_mask_coverage, t.spec.grid_row, t.spec.grid_col),
            )
            scale_tiles = sorted(
                ranked[: cfg.max_tiles_per_scale],
                key=lambda t: (t.spec.grid_row, t.spec.grid_col),
            )
        all_tiles.extend(scale_tiles)

    return PatchTileGrid(
        parent_node_id=crop.parent_node_id,
        canonical_size=canvas_size,
        scales=cfg.scales,
        tiles=tuple(all_tiles),
    )


def reconstruct_tile_coverage_map(
    tile_grid: PatchTileGrid,
    *,
    scale_level: int | None = None,
) -> NDArray[np.float32]:
    """Build a canonical-canvas ``(C, C)`` float32 map counting tile coverage per pixel."""
    coverage = np.zeros((tile_grid.canonical_size, tile_grid.canonical_size), dtype=np.float32)
    tiles = tile_grid.tiles_at_scale(scale_level) if scale_level is not None else tile_grid.tiles
    for tile in tiles:
        bbox = tile.spec.canonical_bbox
        x0 = max(0, round(bbox.x_min))
        y0 = max(0, round(bbox.y_min))
        x1 = min(tile_grid.canonical_size, round(bbox.x_max))
        y1 = min(tile_grid.canonical_size, round(bbox.y_max))
        if x1 > x0 and y1 > y0:
            coverage[y0:y1, x0:x1] += 1.0
    return coverage
