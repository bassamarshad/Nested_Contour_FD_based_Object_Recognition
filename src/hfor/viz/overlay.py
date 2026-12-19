"""Pure-OpenCV RGB-internal spatial residual heatmap and anomaly bounding-box overlays."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.anomaly.types import ObjectFusedAnomalyResult
from hfor.localization.types import LocalizedObjectResult
from hfor.schema.graph import BoundingBox
from hfor.viz.types import OverlayConfig

_COLORMAP_IDS: Final[dict[str, int]] = {
    "turbo": cv2.COLORMAP_TURBO,
    "inferno": cv2.COLORMAP_INFERNO,
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
}

_NOMINAL_PARENT_RGB: Final[tuple[int, int, int]] = (46, 204, 113)
_ANOMALOUS_PARENT_RGB: Final[tuple[int, int, int]] = (235, 59, 90)
_NOMINAL_CHILD_RGB: Final[tuple[int, int, int]] = (64, 196, 255)
_ANOMALOUS_CHILD_RGB: Final[tuple[int, int, int]] = (255, 72, 66)
_DEFECT_BOX_RGB: Final[tuple[int, int, int]] = (255, 0, 255)
_MISSING_SLOT_RGB: Final[tuple[int, int, int]] = (255, 195, 18)


def _validate_rgb_image(image_rgb: NDArray[np.uint8]) -> None:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        msg = f"Expected (H, W, 3) RGB uint8 image, got shape {image_rgb.shape}."
        raise ValueError(msg)


def score_map_to_rgb_heatmap(
    score_map: NDArray[np.float32],
    *,
    config: OverlayConfig | None = None,
) -> NDArray[np.uint8]:
    """Convert a 2D ``float32`` anomaly score map into a ``(H, W, 3)`` RGB heatmap."""
    if score_map.ndim != 2:
        msg = f"Expected 2D score_map, got shape {score_map.shape}."
        raise ValueError(msg)
    cfg = config if config is not None else OverlayConfig()
    norm = np.clip(score_map.astype(np.float32) / max(cfg.score_vmax, 1e-6), 0.0, 1.0)
    gray = np.round(norm * 255.0).astype(np.uint8)
    cmap_id = _COLORMAP_IDS.get(cfg.colormap, cv2.COLORMAP_TURBO)
    bgr = cv2.applyColorMap(gray, cmap_id)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.asarray(rgb, dtype=np.uint8)


def _blend_heatmap(
    canvas: NDArray[np.uint8],
    score_map: NDArray[np.float32],
    *,
    parent_mask: NDArray[np.uint8] | None,
    config: OverlayConfig,
) -> NDArray[np.uint8]:
    h, w = canvas.shape[:2]
    if score_map.shape != (h, w):
        resized = np.asarray(
            cv2.resize(
                score_map.astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            ),
            dtype=np.float32,
        )
    else:
        resized = np.asarray(score_map, dtype=np.float32)

    heatmap_rgb = score_map_to_rgb_heatmap(resized, config=config)
    low = 0.5 * config.score_threshold
    high = max(config.score_vmax, low + 1e-4)
    ramp = np.clip((resized - low) / (high - low), 0.0, 1.0)
    alpha = (ramp * config.heatmap_alpha).astype(np.float32)

    if config.mask_to_parent and parent_mask is not None:
        if parent_mask.shape != (h, w):
            pm = cv2.resize(parent_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        else:
            pm = parent_mask > 0
        alpha = np.where(pm, alpha, 0.0)

    alpha_3 = alpha[:, :, None]
    blended = canvas.astype(np.float32) * (1.0 - alpha_3) + heatmap_rgb.astype(np.float32) * alpha_3
    return np.asarray(np.clip(np.round(blended), 0.0, 255.0), dtype=np.uint8)


def _draw_dashed_rect(
    canvas: NDArray[np.uint8],
    bbox: BoundingBox,
    *,
    color: tuple[int, int, int],
    thickness: int,
    dash_len: int = 8,
) -> None:
    h, w = canvas.shape[:2]
    x0 = max(0, min(w - 1, round(bbox.x_min)))
    y0 = max(0, min(h - 1, round(bbox.y_min)))
    x1 = max(x0 + 1, min(w - 1, round(bbox.x_max)))
    y1 = max(y0 + 1, min(h - 1, round(bbox.y_max)))
    edges = [
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ]
    for (ax, ay), (bx, by) in edges:
        dist = max(abs(bx - ax), abs(by - ay))
        if dist == 0:
            continue
        steps = max(1, dist // dash_len)
        for s in range(0, steps, 2):
            t0 = float(s) / float(steps)
            t1 = min(1.0, float(s + 1) / float(steps))
            p0 = (round(ax + (bx - ax) * t0), round(ay + (by - ay) * t0))
            p1 = (round(ax + (bx - ax) * t1), round(ay + (by - ay) * t1))
            cv2.line(canvas, p0, p1, color, thickness, lineType=cv2.LINE_AA)


def _draw_text_badge(
    canvas: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    *,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.42,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    h, w = canvas.shape[:2]
    x = max(2, min(w - tw - 8, origin[0]))
    y = max(th + 6, min(h - baseline - 4, origin[1]))
    cv2.rectangle(canvas, (x - 3, y - th - 4), (x + tw + 3, y + baseline + 2), bg_color, -1)
    cv2.putText(canvas, text, (x, y), font, font_scale, fg_color, thickness, lineType=cv2.LINE_AA)


def _draw_colorbar(canvas: NDArray[np.uint8], config: OverlayConfig) -> None:
    h, w = canvas.shape[:2]
    if h < 80 or w < 80:
        return
    bar_w = 14
    bar_h = min(140, h - 40)
    x0 = w - bar_w - 14
    y0 = 20
    grad = np.linspace(config.score_vmax, 0.0, num=bar_h, dtype=np.float32)[:, None]
    grad_grid = np.repeat(grad, bar_w, axis=1)
    bar_rgb = score_map_to_rgb_heatmap(grad_grid, config=config)
    canvas[y0 : y0 + bar_h, x0 : x0 + bar_w] = bar_rgb
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (240, 240, 240), 1)
    _draw_text_badge(
        canvas,
        f"{config.score_vmax:.1f}",
        (x0 - 30, y0 + 10),
        bg_color=(24, 28, 34),
        font_scale=0.34,
    )
    _draw_text_badge(
        canvas,
        "0.0",
        (x0 - 28, y0 + bar_h),
        bg_color=(24, 28, 34),
        font_scale=0.34,
    )


def _annotate_object_geometry(
    canvas: NDArray[np.uint8],
    result: ObjectFusedAnomalyResult,
    *,
    config: OverlayConfig,
) -> None:
    graph = result.graph
    h, w = canvas.shape[:2]
    root_node = graph.get_node(graph.root_node_id)

    if config.draw_parent_contours:
        parent_color = _ANOMALOUS_PARENT_RGB if result.is_anomalous else _NOMINAL_PARENT_RGB
        pts = np.array([[round(p.x), round(p.y)] for p in root_node.contour_points], np.int32)
        if len(pts) >= 3:
            cv2.polylines(
                canvas,
                [pts.reshape(-1, 1, 2)],
                isClosed=True,
                color=parent_color,
                thickness=config.line_thickness,
                lineType=cv2.LINE_AA,
            )

    if config.draw_child_boxes:
        for node in graph.nodes:
            if node.parent_id is None:
                continue
            n_score = result.node_scores.get(node.node_id)
            is_anom = n_score.is_anomalous if n_score is not None else False
            color = _ANOMALOUS_CHILD_RGB if is_anom else _NOMINAL_CHILD_RGB
            thick = config.line_thickness if is_anom else 1
            x0 = max(0, min(w - 1, round(node.bbox.x_min)))
            y0 = max(0, min(h - 1, round(node.bbox.y_min)))
            x1 = max(x0 + 1, min(w - 1, round(node.bbox.x_max)))
            y1 = max(y0 + 1, min(h - 1, round(node.bbox.y_max)))
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thick, lineType=cv2.LINE_AA)
            if is_anom and config.draw_anomaly_labels and n_score is not None:
                atype = (
                    n_score.primary_anomaly_type.value
                    if n_score.primary_anomaly_type is not None
                    else "anomaly"
                )
                label = f"{node.node_id}: {atype} ({n_score.fused_anomaly_score:.2f})"
                _draw_text_badge(canvas, label, (x0, max(16, y0 - 4)), bg_color=(170, 32, 40))

        for miss in result.missing_slots:
            _draw_dashed_rect(
                canvas,
                miss.expected_image_bbox,
                color=_MISSING_SLOT_RGB,
                thickness=config.line_thickness,
            )
            if config.draw_anomaly_labels:
                _draw_text_badge(
                    canvas,
                    f"missing:{miss.slot_id}",
                    (round(miss.expected_image_bbox.x_min), round(miss.expected_image_bbox.y_min)),
                    bg_color=(165, 110, 12),
                )

        for d_box in result.localized_defect_bboxes:
            dx0 = max(0, min(w - 1, round(d_box.x_min)))
            dy0 = max(0, min(h - 1, round(d_box.y_min)))
            dx1 = max(dx0 + 1, min(w - 1, round(d_box.x_max)))
            dy1 = max(dy0 + 1, min(h - 1, round(d_box.y_max)))
            cv2.rectangle(
                canvas,
                (dx0, dy0),
                (dx1, dy1),
                _DEFECT_BOX_RGB,
                max(1, config.line_thickness),
                lineType=cv2.LINE_AA,
            )
            if config.draw_anomaly_labels:
                _draw_text_badge(
                    canvas,
                    "defect",
                    (dx0, max(16, dy0 - 4)),
                    bg_color=(148, 24, 148),
                    font_scale=0.36,
                )


def render_object_overlay(
    image_rgb: NDArray[np.uint8],
    fused_result: ObjectFusedAnomalyResult,
    *,
    parent_mask: NDArray[np.uint8] | None = None,
    config: OverlayConfig | None = None,
) -> NDArray[np.uint8]:
    """Render a spatial residual heatmap + hierarchical bounding-box overlay (RGB uint8)."""
    _validate_rgb_image(image_rgb)
    cfg = config if config is not None else OverlayConfig()
    canvas = image_rgb.copy()

    if fused_result.image_fused_map is not None:
        canvas = _blend_heatmap(
            canvas,
            fused_result.image_fused_map,
            parent_mask=parent_mask,
            config=cfg,
        )

    _annotate_object_geometry(canvas, fused_result, config=cfg)

    if cfg.draw_legend:
        status = "ANOMALOUS" if fused_result.is_anomalous else "NOMINAL"
        atype = (
            fused_result.primary_anomaly_type.value
            if fused_result.primary_anomaly_type is not None
            else "none"
        )
        summary_text = (
            f"{fused_result.graph.object_class} | {status} ({atype}) | "
            f"mem={fused_result.max_memory_score:.2f} "
            f"jepa={fused_result.max_jepa_score:.2f} "
            f"struct={fused_result.max_structural_score:.2f}"
        )
        badge_bg = (168, 30, 42) if fused_result.is_anomalous else (30, 128, 72)
        _draw_text_badge(canvas, summary_text, (10, 22), bg_color=badge_bg)

    if cfg.draw_colorbar:
        _draw_colorbar(canvas, cfg)

    return canvas


def render_scene_overlay(
    image_rgb: NDArray[np.uint8],
    fused_results: Sequence[ObjectFusedAnomalyResult],
    *,
    parent_masks: Sequence[NDArray[np.uint8]] | None = None,
    config: OverlayConfig | None = None,
) -> NDArray[np.uint8]:
    """Render combined spatial residual heatmaps and annotations across a scene."""
    _validate_rgb_image(image_rgb)
    cfg = config if config is not None else OverlayConfig()
    canvas = image_rgb.copy()

    if not fused_results:
        return canvas

    h, w = canvas.shape[:2]
    combined_map = np.zeros((h, w), dtype=np.float32)
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    has_mask = parent_masks is not None and len(parent_masks) == len(fused_results)

    for idx, res in enumerate(fused_results):
        if res.image_fused_map is not None:
            s_map = (
                cv2.resize(res.image_fused_map, (w, h), interpolation=cv2.INTER_LINEAR)
                if res.image_fused_map.shape != (h, w)
                else res.image_fused_map
            )
            combined_map = np.maximum(combined_map, s_map.astype(np.float32))
        if has_mask and parent_masks is not None:
            pm = parent_masks[idx]
            pm_res = (
                cv2.resize(pm, (w, h), interpolation=cv2.INTER_NEAREST)
                if pm.shape != (h, w)
                else pm
            )
            combined_mask = np.maximum(combined_mask, np.where(pm_res > 0, 255, 0).astype(np.uint8))

    canvas = _blend_heatmap(
        canvas,
        combined_map,
        parent_mask=combined_mask if has_mask else None,
        config=cfg,
    )

    for res in fused_results:
        _annotate_object_geometry(canvas, res, config=cfg)

    if cfg.draw_legend:
        anom_cnt = sum(1 for r in fused_results if r.is_anomalous)
        badge_bg = (168, 30, 42) if anom_cnt > 0 else (30, 128, 72)
        _draw_text_badge(
            canvas,
            f"Scene Objects: {len(fused_results)} | Anomalous: {anom_cnt}",
            (10, 22),
            bg_color=badge_bg,
        )

    if cfg.draw_colorbar:
        _draw_colorbar(canvas, cfg)

    return canvas


def render_canonical_diagnostic_panel(
    localized: LocalizedObjectResult,
    fused_result: ObjectFusedAnomalyResult,
    *,
    config: OverlayConfig | None = None,
) -> NDArray[np.uint8]:
    """Render a 4-panel horizontal canonical diagnostic strip ``(C, 4*C, 3)`` RGB."""
    cfg = config if config is not None else OverlayConfig()
    canon_rgb = localized.canonical_crop.canonical_rgb
    c_size = canon_rgb.shape[0]
    p_mask = localized.canonical_crop.canonical_parent_mask

    mem_map = (
        fused_result.canonical_mem_map
        if fused_result.canonical_mem_map is not None
        else np.zeros((c_size, c_size), dtype=np.float32)
    )
    jepa_map = (
        fused_result.canonical_jepa_map
        if fused_result.canonical_jepa_map is not None
        else np.zeros((c_size, c_size), dtype=np.float32)
    )
    fused_map = (
        fused_result.canonical_fused_map
        if fused_result.canonical_fused_map is not None
        else np.zeros((c_size, c_size), dtype=np.float32)
    )

    panel_raw = canon_rgb.copy()
    panel_mem = score_map_to_rgb_heatmap(mem_map, config=cfg)
    panel_jepa = score_map_to_rgb_heatmap(jepa_map, config=cfg)
    panel_fused = _blend_heatmap(canon_rgb.copy(), fused_map, parent_mask=p_mask, config=cfg)

    titles = [
        ("Canonical RGB", panel_raw),
        (f"S_mem (max={fused_result.max_memory_score:.2f})", panel_mem),
        (f"S_JEPA (max={fused_result.max_jepa_score:.2f})", panel_jepa),
        (f"Fused (max={fused_result.max_fused_score:.2f})", panel_fused),
    ]
    for title, panel in titles:
        _draw_text_badge(panel, title, (8, 20), bg_color=(24, 28, 34), font_scale=0.38)

    strip = np.concatenate([p for _, p in titles], axis=1)
    return np.asarray(strip, dtype=np.uint8)


def save_overlay_rgb(overlay_rgb: NDArray[np.uint8], path: Path) -> Path:
    """Save an RGB uint8 overlay image to ``path`` (converting RGB->BGR at the OpenCV boundary)."""
    _validate_rgb_image(overlay_rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr)
    if not ok:
        msg = f"Failed to write overlay image to {path}"
        raise OSError(msg)
    return path
