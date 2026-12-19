"""Offline tests for Phase 4 spatial residual heatmap and bounding-box overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from hfor.anomaly import Pass2AnomalyPipeline
from hfor.datasets import (
    AssemblyType,
    RenderConfig,
    generate_sample,
    load_image_file,
    make_default_anomaly_spec,
)
from hfor.jepa import JepaTrainConfig
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    OracleMaskDetector,
    TilingConfig,
)
from hfor.schema.graph import AnomalyType
from hfor.viz import (
    OverlayConfig,
    render_canonical_diagnostic_panel,
    render_object_overlay,
    render_scene_overlay,
    save_overlay_rgb,
    score_map_to_rgb_heatmap,
)


def test_score_map_to_rgb_heatmap_colormaps() -> None:
    grid = np.linspace(0.0, 2.5, num=64 * 64, dtype=np.float32).reshape(64, 64)
    cmaps: tuple[Literal["turbo", "inferno", "jet", "hot"], ...] = (
        "turbo",
        "inferno",
        "jet",
        "hot",
    )
    for cmap in cmaps:
        rgb = score_map_to_rgb_heatmap(grid, config=OverlayConfig(colormap=cmap))
        assert rgb.shape == (64, 64, 3)
        assert rgb.dtype == np.uint8
        assert not np.array_equal(rgb[0, 0], rgb[-1, -1])


def test_overlay_rendering_diagnostic_panel_and_rgb_save_roundtrip(tmp_path: Path) -> None:
    cfg = RenderConfig.nominal_textured(image_size=256).model_copy(
        update={"colorway_id": "safety_crimson", "randomize_colorway": False}
    )
    nom_samples = [
        generate_sample(AssemblyType.OCTAGONAL_SIGN, seed=50 + i, render_config=cfg)
        for i in range(4)
    ]
    loc_cfg = LocalizationPipelineConfig(
        backend=LocalizationBackend.ORACLE,
        canonicalize=CanonicalizeConfig(canvas_size=128),
        tiling=TilingConfig(scales=(32, 64)),
    )
    train_locs = [
        HierarchicalLocalizer(
            OracleMaskDetector.from_graph(s.record.expected_graph),
            config=loc_cfg,
        ).localize_single(s.image, source_image_id=s.record.sample_id)
        for s in nom_samples
    ]
    pipeline, _ = Pass2AnomalyPipeline.fit_from_localized(
        train_locs,
        jepa_train_config=JepaTrainConfig(epochs=20, seed=42, device="cpu"),
    )

    miss_sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=88,
        anomaly_spec=make_default_anomaly_spec(
            AssemblyType.OCTAGONAL_SIGN, AnomalyType.MISSING_CHILD
        ),
        render_config=cfg,
    )
    miss_loc = HierarchicalLocalizer(
        OracleMaskDetector.from_graph(miss_sample.record.expected_graph),
        config=loc_cfg,
    ).localize_single(miss_sample.image, source_image_id=miss_sample.record.sample_id)
    miss_res = pipeline.inspect_localized(miss_loc)

    overlay = render_object_overlay(
        miss_sample.image,
        miss_res,
        parent_mask=miss_loc.parent_mask,
    )
    assert overlay.shape == miss_sample.image.shape
    assert overlay.dtype == np.uint8
    assert not np.array_equal(overlay, miss_sample.image)

    scene_overlay = render_scene_overlay(
        miss_sample.image,
        [miss_res],
        parent_masks=[miss_loc.parent_mask],
    )
    assert scene_overlay.shape == miss_sample.image.shape

    panel = render_canonical_diagnostic_panel(miss_loc, miss_res)
    assert panel.shape == (128, 128 * 4, 3)
    assert panel.dtype == np.uint8

    out_png = save_overlay_rgb(overlay, tmp_path / "viz" / "overlay.png")
    assert out_png.is_file()
    reloaded = load_image_file(out_png, mode="rgb")
    assert np.array_equal(reloaded, overlay)
