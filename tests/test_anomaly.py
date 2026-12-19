"""Offline CPU/GPU integration tests for Phase 4 structural delta, fused scorer & pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hfor.anomaly import (
    NominalStructuralModel,
    Pass2AnomalyPipeline,
    collect_predicted_anomaly_bboxes,
    extract_residual_defect_bboxes,
)
from hfor.datasets import (
    AssemblyType,
    GeneratedSample,
    RenderConfig,
    generate_sample,
    get_archetype,
    list_archetypes,
    make_default_anomaly_spec,
)
from hfor.embeddings import EmbeddingBackend, EmbeddingConfig, MultiScalePatchConfig
from hfor.jepa import JepaTrainConfig
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    LocalizedObjectResult,
    NeuralFpnConfig,
    NeuralFpnDetector,
    NeuralFpnTrainConfig,
    OracleMaskDetector,
    TilingConfig,
    train_neural_localizer,
)
from hfor.schema.dataset import AnomalySpec
from hfor.schema.graph import AnomalySeverity, AnomalyType, BoundingBox, HierarchyGraph
from hfor.viz import render_object_overlay


def _bbox_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    ix0 = max(box_a.x_min, box_b.x_min)
    iy0 = max(box_a.y_min, box_b.y_min)
    ix1 = min(box_a.x_max, box_b.x_max)
    iy1 = min(box_a.y_max, box_b.y_max)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = box_a.area + box_b.area - inter
    return float(inter / max(union, 1e-6))


def _localize_oracle(
    assembly_type: AssemblyType,
    *,
    seed: int,
    colorway_id: str | None = None,
    anomaly_spec: AnomalySpec | None = None,
    canvas_size: int = 128,
    tile_scales: tuple[int, ...] = (32, 64),
) -> tuple[GeneratedSample, LocalizedObjectResult]:
    cfg = RenderConfig.nominal_textured(image_size=256)
    if colorway_id is not None:
        cfg = cfg.model_copy(update={"colorway_id": colorway_id, "randomize_colorway": False})
    sample = generate_sample(
        assembly_type,
        seed=seed,
        anomaly_spec=anomaly_spec,
        render_config=cfg,
    )
    oracle = OracleMaskDetector.from_graph(sample.record.expected_graph)
    localizer = HierarchicalLocalizer(
        oracle,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.ORACLE,
            canonicalize=CanonicalizeConfig(canvas_size=canvas_size),
            tiling=TilingConfig(scales=tile_scales),
        ),
    )
    loc = localizer.localize_single(sample.image, source_image_id=sample.record.sample_id)
    return sample, loc


def test_structural_model_all_pass1_anomalies_and_symmetry(tmp_path: Path) -> None:
    train_locs: list[LocalizedObjectResult] = []
    seed = 10
    for atype in list_archetypes():
        for _ in range(4):
            _, loc = _localize_oracle(atype, seed=seed)
            train_locs.append(loc)
            seed += 1

    model = NominalStructuralModel.fit(
        [loc.graph for loc in train_locs],
        canonical_crops=[loc.canonical_crop for loc in train_locs],
    )
    assert set(model.object_classes) == {
        "octagonal_sign",
        "circular_badge",
        "rectangular_plate",
    }

    # Unseen nominal assemblies across all 3 archetypes stay nominal
    for idx, atype in enumerate(list_archetypes()):
        _, nom_loc = _localize_oracle(atype, seed=500 + idx)
        nom_res = model.score_graph(
            nom_loc.graph,
            canonical_crop=nom_loc.canonical_crop,
            image_size=(nom_loc.graph.image_width, nom_loc.graph.image_height),
        )
        assert not nom_res.is_anomalous
        assert nom_res.max_structural_score < 1.0

    # MISSING_CHILD with expected image-space bounding box localization
    miss_spec = make_default_anomaly_spec(AssemblyType.OCTAGONAL_SIGN, AnomalyType.MISSING_CHILD)
    miss_sample, miss_loc = _localize_oracle(
        AssemblyType.OCTAGONAL_SIGN, seed=601, anomaly_spec=miss_spec
    )
    miss_res = model.score_graph(
        miss_loc.graph,
        canonical_crop=miss_loc.canonical_crop,
        image_size=(miss_loc.graph.image_width, miss_loc.graph.image_height),
    )
    assert miss_res.is_anomalous
    assert len(miss_res.missing_slots) == 1
    assert miss_res.missing_slots[0].slot_id == "top_mount_hole"
    assert (
        _bbox_iou(
            miss_res.missing_slots[0].expected_image_bbox,
            miss_sample.record.anomaly_regions[0],
        )
        >= 0.25
    )

    # EXTRA_CHILD, SPATIAL_DRIFT, SCALE_SHIFT
    for idx, anom_type in enumerate(
        (AnomalyType.EXTRA_CHILD, AnomalyType.SPATIAL_DRIFT, AnomalyType.SCALE_SHIFT)
    ):
        spec = make_default_anomaly_spec(AssemblyType.OCTAGONAL_SIGN, anom_type)
        _, a_loc = _localize_oracle(AssemblyType.OCTAGONAL_SIGN, seed=610 + idx, anomaly_spec=spec)
        a_res = model.score_graph(a_loc.graph, canonical_crop=a_loc.canonical_crop)
        assert a_res.is_anomalous
        emitted = {fl.anomaly_type for ns in a_res.node_scores.values() for fl in ns.flags}
        assert anom_type in emitted
        if anom_type == AnomalyType.SCALE_SHIFT:
            target_node = a_res.node_scores["lower_emblem"]
            assert target_node.shape_score < 1.0

    # ROTATION_SHIFT cleanly separates from SHAPE_DEFECT on 3-fold, 4-fold, and 5-fold emblems
    for idx, atype in enumerate(list_archetypes()):
        rot_spec = make_default_anomaly_spec(atype, AnomalyType.ROTATION_SHIFT)
        _, rot_loc = _localize_oracle(atype, seed=630 + idx, anomaly_spec=rot_spec)
        rot_res = model.score_graph(rot_loc.graph, canonical_crop=rot_loc.canonical_crop)
        assert rot_res.is_anomalous
        target_sid = rot_spec.target_slot_id
        assert rot_res.node_scores[target_sid].rotation_score >= 1.0
        assert rot_res.node_scores[target_sid].shape_score < 1.0

    # SHAPE_DEFECT (notch, burr, squash) triggers shape_score without rotation false-alarm
    for idx, dkind in enumerate(("notch", "burr", "squash")):
        shp_spec = make_default_anomaly_spec(
            AssemblyType.OCTAGONAL_SIGN,
            AnomalyType.SHAPE_DEFECT,
            parameters={"defect_kind": dkind},
        )
        _, shp_loc = _localize_oracle(
            AssemblyType.OCTAGONAL_SIGN, seed=650 + idx, anomaly_spec=shp_spec
        )
        shp_res = model.score_graph(shp_loc.graph, canonical_crop=shp_loc.canonical_crop)
        assert shp_res.is_anomalous
        assert shp_res.node_scores["center_bar"].shape_score >= 1.0
        assert shp_res.node_scores["center_bar"].rotation_score < 1.0

    # JSON save/load parity
    struct_path = tmp_path / "structural_model.json"
    model.save(struct_path)
    loaded = NominalStructuralModel.load(struct_path)
    re_res = loaded.score_graph(miss_loc.graph, canonical_crop=miss_loc.canonical_crop)
    assert re_res.max_structural_score == pytest.approx(miss_res.max_structural_score)


def test_fused_pipeline_attribution_formula_and_persistence(tmp_path: Path) -> None:
    train_locs: list[LocalizedObjectResult] = []
    val_locs: list[LocalizedObjectResult] = []
    seed = 42
    for atype in list_archetypes():
        arch = get_archetype(atype)
        for rep in range(9):
            cw_id = arch.colorways[rep % len(arch.colorways)].colorway_id
            _, loc = _localize_oracle(
                atype,
                seed=seed,
                colorway_id=cw_id,
                canvas_size=256,
                tile_scales=(64, 128),
            )
            train_locs.append(loc)
            seed += 1
        for rep in range(3):
            cw_id = arch.colorways[rep % len(arch.colorways)].colorway_id
            _, loc = _localize_oracle(
                atype,
                seed=seed,
                colorway_id=cw_id,
                canvas_size=256,
                tile_scales=(64, 128),
            )
            val_locs.append(loc)
            seed += 1

    emb_cfg = EmbeddingConfig(
        backend=EmbeddingBackend.MULTISCALE_PATCH,
        multiscale_patch=MultiScalePatchConfig(device="cpu", embedding_dim=192),
    )
    pipeline, metrics = Pass2AnomalyPipeline.fit_from_localized(
        train_locs,
        val_localized=val_locs,
        embedding_config=emb_cfg,
        jepa_train_config=JepaTrainConfig(epochs=80, seed=42, device="cpu"),
    )
    assert metrics.train_samples == len(train_locs)

    # Unseen nominal across archetypes
    for idx, atype in enumerate(list_archetypes()):
        arch = get_archetype(atype)
        _, nom_loc = _localize_oracle(
            atype,
            seed=900 + idx,
            colorway_id=arch.colorways[0].colorway_id,
            canvas_size=256,
            tile_scales=(64, 128),
        )
        nom_res = pipeline.inspect_localized(nom_loc)
        assert not nom_res.is_anomalous
        assert not nom_res.graph.is_anomalous

    # Verify blueprint weighted formula and HierarchyGraph v1.0.0 schema validity
    app_spec = make_default_anomaly_spec(
        AssemblyType.OCTAGONAL_SIGN,
        AnomalyType.APPEARANCE_DEFECT,
        parameters={"defect_kind": "stain"},
    )
    _, app_loc = _localize_oracle(
        AssemblyType.OCTAGONAL_SIGN,
        seed=950,
        colorway_id="safety_crimson",
        anomaly_spec=app_spec,
        canvas_size=256,
        tile_scales=(64, 128),
    )
    app_res = pipeline.inspect_localized(app_loc, include_predicted_ref=True)
    assert app_res.is_anomalous
    assert app_res.primary_anomaly_type == AnomalyType.APPEARANCE_DEFECT
    cfg = pipeline.fused_scorer.config
    cb = app_res.node_scores["center_bar"]
    expected_fused = (
        cfg.w_mem * cb.memory_bank_score
        + cfg.w_jepa * cb.jepa_residual_score
        + cfg.w_struct * cb.structural_delta_score
    )
    assert cb.fused_anomaly_score == pytest.approx(expected_fused, abs=1e-6)
    reloaded_graph = HierarchyGraph.model_validate_json(app_res.graph.model_dump_json())
    assert reloaded_graph == app_res.graph
    assert app_res.graph.get_node("center_bar").jepa_residual is not None
    assert app_res.graph.get_node("center_bar").embedding_ref is not None

    # JEPA_CONTEXT_MISMATCH detection & attribution
    for idx, mkind in enumerate(("colorway_mismatch", "material_mismatch", "motif_swap")):
        j_spec = make_default_anomaly_spec(
            AssemblyType.OCTAGONAL_SIGN,
            AnomalyType.JEPA_CONTEXT_MISMATCH,
            parameters={"mismatch_kind": mkind},
        )
        _, j_loc = _localize_oracle(
            AssemblyType.OCTAGONAL_SIGN,
            seed=960 + idx,
            colorway_id="safety_crimson",
            anomaly_spec=j_spec,
            canvas_size=256,
            tile_scales=(64, 128),
        )
        j_res = pipeline.inspect_localized(j_loc)
        assert j_res.is_anomalous
        summary_types = {fl.anomaly_type for fl in j_res.graph.anomaly_summary}
        if mkind == "colorway_mismatch":
            assert j_res.primary_anomaly_type == AnomalyType.JEPA_CONTEXT_MISMATCH
        elif mkind == "motif_swap":
            assert AnomalyType.JEPA_CONTEXT_MISMATCH in summary_types or (
                AnomalyType.SHAPE_DEFECT in summary_types
            )
        else:
            assert summary_types & {
                AnomalyType.JEPA_CONTEXT_MISMATCH,
                AnomalyType.APPEARANCE_DEFECT,
            }

    # Save / Load parity
    model_dir = tmp_path / "pipeline_bundle"
    pipeline.save(model_dir)
    reloaded_pipeline = Pass2AnomalyPipeline.load(model_dir, device="cpu")
    re_app_res = reloaded_pipeline.inspect_localized(app_loc, include_predicted_ref=True)
    assert re_app_res.max_fused_score == pytest.approx(app_res.max_fused_score, abs=1e-4)
    assert re_app_res.primary_anomaly_type == app_res.primary_anomaly_type


def test_pass2_pipeline_with_neural_fpn_detector() -> None:
    render_cfg = RenderConfig.nominal_textured(image_size=256).model_copy(
        update={"colorway_id": "brushed_steel", "randomize_colorway": False}
    )
    train_samples = [
        generate_sample(
            AssemblyType.RECTANGULAR_PLATE,
            seed=1200 + i,
            sample_id=f"fpn_nom_{i}",
            render_config=render_cfg,
        )
        for i in range(6)
    ]
    fpn_model, _ = train_neural_localizer(
        train_samples,
        config=NeuralFpnTrainConfig(
            epochs=16,
            batch_size=3,
            learning_rate=5e-3,
            input_size=128,
            base_channels=16,
            device="cpu",
        ),
    )
    detector = NeuralFpnDetector(
        model=fpn_model,
        config=NeuralFpnConfig(
            input_size=128,
            base_channels=16,
            min_parent_area=100.0,
            min_child_area=12.0,
            device="cpu",
        ),
    )
    localizer = HierarchicalLocalizer(
        detector,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.NEURAL_FPN,
            canonicalize=CanonicalizeConfig(canvas_size=256),
            tiling=TilingConfig(scales=(64, 128)),
        ),
    )

    train_locs = [
        localizer.localize_single(s.image, source_image_id=s.record.sample_id)
        for s in train_samples
    ]
    pipeline, _ = Pass2AnomalyPipeline.fit_from_localized(
        train_locs,
        jepa_train_config=JepaTrainConfig(epochs=30, seed=42, device="cpu"),
    )

    anom_sample = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=1299,
        anomaly_spec=AnomalySpec(
            anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
            target_slot_id="central_bay",
            severity=AnomalySeverity.MODERATE,
            parameters={"mismatch_kind": "colorway_mismatch"},
        ),
        render_config=render_cfg,
    )
    _, results = pipeline.inspect_scene(
        anom_sample.image,
        localizer,
        source_image_id=anom_sample.record.sample_id,
    )
    assert len(results) >= 1
    assert all(n.slot_id is None for n in results[0].graph.nodes)
    assert any(r.is_anomalous for r in results)


def test_extract_residual_defect_bboxes_and_overlay_tightness() -> None:
    sample, loc = _localize_oracle(
        AssemblyType.OCTAGONAL_SIGN,
        seed=404,
        colorway_id="safety_crimson",
        canvas_size=256,
        tile_scales=(64,),
    )
    gt_box = sample.record.expected_graph.get_node("center_bar").bbox
    c_box = loc.canonical_crop.transform.to_canonical_bbox(gt_box)
    cx = round(c_box.center.x)
    cy = round(c_box.center.y)

    score_map = np.zeros((256, 256), dtype=np.float32)
    score_map[max(0, cy - 5) : min(256, cy + 5), max(0, cx - 6) : min(256, cx + 6)] = 2.4
    boxes = extract_residual_defect_bboxes(
        score_map,
        loc.canonical_crop.transform,
        region_mask=loc.canonical_crop.canonical_child_masks["center_bar"],
        score_threshold=0.85,
        peak_fraction=0.55,
        min_area_px=8,
        max_boxes=3,
    )
    assert len(boxes) == 1
    pred = boxes[0]
    assert pred.area < gt_box.area
    assert gt_box.x_min <= pred.center.x <= gt_box.x_max
    assert gt_box.y_min <= pred.center.y <= gt_box.y_max

    # Full pipeline appearance defect produces tight localized_defect_bboxes & valid overlay
    train_locs = [
        _localize_oracle(
            AssemblyType.OCTAGONAL_SIGN,
            seed=410 + i,
            colorway_id="safety_crimson",
            canvas_size=256,
            tile_scales=(64, 128),
        )[1]
        for i in range(6)
    ]
    pipeline, _ = Pass2AnomalyPipeline.fit_from_localized(
        train_locs,
        jepa_train_config=JepaTrainConfig(epochs=20, seed=42, device="cpu"),
    )
    app_spec = make_default_anomaly_spec(
        AssemblyType.OCTAGONAL_SIGN,
        AnomalyType.APPEARANCE_DEFECT,
        parameters={"defect_kind": "stain"},
    )
    app_sample, app_loc = _localize_oracle(
        AssemblyType.OCTAGONAL_SIGN,
        seed=455,
        colorway_id="safety_crimson",
        anomaly_spec=app_spec,
        canvas_size=256,
        tile_scales=(64, 128),
    )
    fused_res = pipeline.inspect_localized(app_loc)
    assert fused_res.is_anomalous
    assert len(fused_res.localized_defect_bboxes) >= 1
    collected = collect_predicted_anomaly_bboxes(fused_res)
    assert any(b == fused_res.localized_defect_bboxes[0] for b in collected)
    overlay = render_object_overlay(app_sample.image, fused_res, parent_mask=app_loc.parent_mask)
    assert overlay.shape == app_sample.image.shape
    assert overlay.dtype == np.uint8
