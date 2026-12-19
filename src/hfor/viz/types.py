"""Configuration models for Phase 4 spatial residual heatmap and anomaly overlays."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class OverlayConfig(BaseModel):
    """Rendering options for spatial residual heatmaps and bounding-box overlays."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    colormap: Literal["turbo", "inferno", "jet", "hot"] = "turbo"
    heatmap_alpha: float = Field(default=0.48, ge=0.0, le=1.0, allow_inf_nan=False)
    score_threshold: float = Field(default=0.85, gt=0.0, le=10.0, allow_inf_nan=False)
    score_vmax: float = Field(default=2.5, gt=0.1, le=20.0, allow_inf_nan=False)
    draw_parent_contours: bool = True
    draw_child_boxes: bool = True
    draw_anomaly_labels: bool = True
    draw_legend: bool = True
    draw_colorbar: bool = True
    mask_to_parent: bool = True
    line_thickness: int = Field(default=2, ge=1, le=8)
