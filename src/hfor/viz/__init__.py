"""Phase 4 spatial residual heatmap and hierarchical bounding-box visualization."""

from __future__ import annotations

from hfor.viz.overlay import (
    render_canonical_diagnostic_panel,
    render_object_overlay,
    render_scene_overlay,
    save_overlay_rgb,
    score_map_to_rgb_heatmap,
)
from hfor.viz.types import OverlayConfig

__all__ = [
    "OverlayConfig",
    "render_canonical_diagnostic_panel",
    "render_object_overlay",
    "render_scene_overlay",
    "save_overlay_rgb",
    "score_map_to_rgb_heatmap",
]
