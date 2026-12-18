"""Tests for Pass 2 synthetic RGB datasets, anomalies, multi-object scenes, loader, and CLI."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from hfor.cli import app
from hfor.datasets import (
    ALL_SYNTHETIC_ANOMALY_TYPES,
    DEFAULT_APPEARANCE_DEFECT_KINDS,
    DEFAULT_JEPA_MISMATCH_KINDS,
    PASS1_ANOMALY_TYPES,
    AssemblyType,
    BackgroundKind,
    DatasetSummary,
    ImageColorMode,
    MaterialAppearance,
    RenderConfig,
    ShapeDefectKind,
    SurfaceMaterialKind,
    apply_camera_degradation,
    apply_lighting_and_vignette,
    generate_dataset,
    generate_multi_object_scene,
    generate_sample,
    iter_dataset,
    list_archetypes,
    load_image_file,
    load_manifest,
    load_sample,
    make_default_anomaly_spec,
    render_background,
    render_node_masks,
    render_surface_texture,
    summarize_dataset,
)
from hfor.schema import SCHEMA_VERSION, AnomalySeverity, AnomalyType, BoundingBox, DatasetManifest

runner = CliRunner()


def _boxes_overlap(a: BoundingBox, b: BoundingBox) -> bool:
    x_overlap = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    y_overlap = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    return x_overlap > 0.0 and y_overlap > 0.0


def test_determinism_rgb_contract_and_all_presets() -> None:
    cfg = RenderConfig.nominal_textured(image_size=256)
    s1 = generate_sample(AssemblyType.CIRCULAR_BADGE, seed=11, split="golden", render_config=cfg)
    s2 = generate_sample(AssemblyType.CIRCULAR_BADGE, seed=11, split="golden", render_config=cfg)
    s3 = generate_sample(AssemblyType.CIRCULAR_BADGE, seed=12, split="golden", render_config=cfg)

    assert s1.image.shape == (256, 256, 3)
    assert s1.image.dtype == np.uint8
    assert np.array_equal(s1.image, s2.image)
    assert s1.record == s2.record
    assert s1.record.expected_graph.schema_version == SCHEMA_VERSION == "1.0.0"
    assert not np.array_equal(s1.image, s3.image)

    presets = (
        RenderConfig.clean(image_size=256),
        RenderConfig.nominal_textured(image_size=256),
        RenderConfig.cluttered_stress(image_size=256),
    )
    for atype in list_archetypes():
        for preset in presets:
            sample = generate_sample(atype, seed=5, split="nominal_val", render_config=preset)
            assert sample.image.shape == (256, 256, 3)
            assert sample.image.dtype == np.uint8
            assert sample.record.is_anomalous is False
            assert sample.record.expected_graph.max_depth == 2

    with pytest.raises(ValidationError):
        RenderConfig(scale_range=(1.0, 0.9))
    with pytest.raises(ValidationError):
        RenderConfig(background_pool=())


def test_all_backgrounds_materials_lighting_and_camera() -> None:
    backgrounds: tuple[BackgroundKind, ...] = (
        "clean_studio",
        "workbench_wood",
        "concrete_speckle",
        "grid_mat",
        "cluttered_shapes",
    )
    for bg_kind in backgrounds:
        bg_a = render_background(
            128, 128, background_kind=bg_kind, rng=np.random.default_rng(7), distractor_count=6
        )
        bg_b = render_background(
            128, 128, background_kind=bg_kind, rng=np.random.default_rng(7), distractor_count=6
        )
        assert bg_a.shape == (128, 128, 3)
        assert bg_a.dtype == np.uint8
        assert np.array_equal(bg_a, bg_b)

    materials: tuple[SurfaceMaterialKind, ...] = (
        "brushed_metal",
        "anodized_grain",
        "powder_coat",
        "matte_enamel",
        "machined_radial",
    )
    for mat in materials:
        appearance = MaterialAppearance(
            material=mat,
            base_rgb=(90, 120, 150),
            accent_rgb=(150, 175, 200),
            texture_strength=0.25,
            bevel_strength=0.12,
        )
        tex_a = render_surface_texture(
            128,
            128,
            appearance=appearance,
            center_xy=(64.0, 64.0),
            angle_deg=22.5,
            rng=np.random.default_rng(9),
        )
        tex_b = render_surface_texture(
            128,
            128,
            appearance=appearance,
            center_xy=(64.0, 64.0),
            angle_deg=22.5,
            rng=np.random.default_rng(9),
        )
        assert tex_a.shape == (128, 128, 3)
        assert tex_a.dtype == np.uint8
        assert np.array_equal(tex_a, tex_b)

    canvas = render_background(128, 128, background_kind="grid_mat", rng=np.random.default_rng(3))
    unlit = apply_lighting_and_vignette(
        canvas, light_angle_deg=45.0, lighting_strength=0.0, vignette_strength=0.0
    )
    assert np.array_equal(unlit, canvas)
    lit = apply_lighting_and_vignette(
        canvas, light_angle_deg=45.0, lighting_strength=0.5, vignette_strength=0.35
    )
    assert lit.shape == (128, 128, 3)
    assert lit.dtype == np.uint8
    assert not np.array_equal(lit, canvas)

    clean_cam = apply_camera_degradation(
        lit, blur_sigma=0.0, noise_std=0.0, rng=np.random.default_rng(4)
    )
    assert np.array_equal(clean_cam, lit)
    degraded = apply_camera_degradation(
        lit, blur_sigma=0.8, noise_std=3.5, rng=np.random.default_rng(4)
    )
    assert degraded.shape == (128, 128, 3)
    assert degraded.dtype == np.uint8
    assert not np.array_equal(degraded, lit)


def test_pass1_anomalies_and_low_contrast_stress() -> None:
    cfg = RenderConfig.nominal_textured(image_size=256)
    nominal = generate_sample(
        AssemblyType.OCTAGONAL_SIGN, seed=21, split="nominal_val", render_config=cfg
    )
    nominal_nodes = {n.node_id: n for n in nominal.record.expected_graph.nodes}

    for atype in PASS1_ANOMALY_TYPES:
        spec = make_default_anomaly_spec(AssemblyType.OCTAGONAL_SIGN, atype)
        anom = generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            seed=21,
            split="anomaly_test",
            anomaly_spec=spec,
            render_config=cfg,
        )
        assert anom.record.is_anomalous is True
        assert anom.record.expected_graph.is_anomalous is True
        assert any(f.anomaly_type == atype for f in anom.record.expected_graph.anomaly_summary)
        assert len(anom.record.anomaly_regions) >= 1

        anom_nodes = {n.node_id: n for n in anom.record.expected_graph.nodes}
        if atype == AnomalyType.MISSING_CHILD:
            assert len(anom_nodes) < len(nominal_nodes)
            assert spec.target_slot_id not in anom_nodes
        elif atype == AnomalyType.EXTRA_CHILD:
            assert len(anom_nodes) > len(nominal_nodes)
            assert spec.target_slot_id in anom_nodes
        elif atype == AnomalyType.SPATIAL_DRIFT:
            assert (
                anom_nodes[spec.target_slot_id].relative_geometry.offset
                != nominal_nodes[spec.target_slot_id].relative_geometry.offset
            )
        elif atype == AnomalyType.ROTATION_SHIFT:
            assert (
                anom_nodes[spec.target_slot_id].relative_geometry.orientation_delta_deg
                != nominal_nodes[spec.target_slot_id].relative_geometry.orientation_delta_deg
            )
        elif atype == AnomalyType.SCALE_SHIFT:
            assert (
                anom_nodes[spec.target_slot_id].relative_geometry.scale_ratio
                != nominal_nodes[spec.target_slot_id].relative_geometry.scale_ratio
            )

    shape_kinds: tuple[ShapeDefectKind, ...] = ("notch", "burr", "squash")
    for defect_kind in shape_kinds:
        spec = make_default_anomaly_spec(
            AssemblyType.OCTAGONAL_SIGN,
            AnomalyType.SHAPE_DEFECT,
            parameters={"defect_kind": defect_kind},
        )
        anom = generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            seed=21,
            split="anomaly_test",
            anomaly_spec=spec,
            render_config=cfg,
        )
        target_anom = anom.record.expected_graph.get_node(spec.target_slot_id)
        target_nom = nominal.record.expected_graph.get_node(spec.target_slot_id)
        assert target_anom.contour_points != target_nom.contour_points

    stress_cfg = RenderConfig.cluttered_stress(image_size=256)
    subtle_spec = make_default_anomaly_spec(
        AssemblyType.CIRCULAR_BADGE,
        AnomalyType.SHAPE_DEFECT,
        severity=AnomalySeverity.SUBTLE,
        parameters={"defect_kind": "notch"},
    )
    stress_sample = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=99,
        split="anomaly_test",
        anomaly_spec=subtle_spec,
        render_config=stress_cfg,
    )
    assert stress_sample.record.is_anomalous is True
    assert stress_sample.record.expected_graph.metadata["low_contrast_mode"] is True
    assert len(stress_sample.record.anomaly_regions) == 1

    with pytest.raises(ValueError):
        make_default_anomaly_spec(AssemblyType.OCTAGONAL_SIGN, AnomalyType.ABNORMAL_DEPTH)


def test_appearance_defect_geometry_and_exterior_invariance() -> None:
    cfg = RenderConfig.nominal_textured(image_size=256).model_copy(
        update={"blur_sigma": 0.0, "noise_std": 0.0, "anti_alias": False}
    )
    nominal = generate_sample(
        AssemblyType.CIRCULAR_BADGE, seed=33, split="nominal_val", render_config=cfg
    )
    masks = render_node_masks(nominal.record.expected_graph)

    for defect_kind in DEFAULT_APPEARANCE_DEFECT_KINDS:
        spec = make_default_anomaly_spec(
            AssemblyType.CIRCULAR_BADGE,
            AnomalyType.APPEARANCE_DEFECT,
            parameters={"defect_kind": defect_kind},
        )
        anom = generate_sample(
            AssemblyType.CIRCULAR_BADGE,
            seed=33,
            split="anomaly_test",
            anomaly_spec=spec,
            render_config=cfg,
        )
        assert anom.record.is_anomalous is True
        assert [f.anomaly_type for f in anom.record.expected_graph.anomaly_summary] == [
            AnomalyType.APPEARANCE_DEFECT
        ]
        assert len(anom.record.anomaly_regions) == 1

        nom_nodes = nominal.record.expected_graph.nodes
        anom_nodes = anom.record.expected_graph.nodes
        assert len(anom_nodes) == len(nom_nodes)
        for nom_node, anom_node in zip(nom_nodes, anom_nodes, strict=True):
            assert anom_node.contour_points == nom_node.contour_points
            assert anom_node.bbox == nom_node.bbox
            assert anom_node.pose == nom_node.pose
            assert anom_node.relative_geometry == nom_node.relative_geometry

        target_mask = masks[spec.target_slot_id]
        assert np.array_equal(anom.image[target_mask == 0], nominal.image[target_mask == 0])

        defect_bbox = anom.record.anomaly_regions[0]
        x0 = int(defect_bbox.x)
        y0 = int(defect_bbox.y)
        x1 = int(defect_bbox.x + defect_bbox.width)
        y1 = int(defect_bbox.y + defect_bbox.height)
        assert not np.array_equal(anom.image[y0:y1, x0:x1], nominal.image[y0:y1, x0:x1])

        target_bbox = anom.record.expected_graph.get_node(spec.target_slot_id).bbox
        assert defect_bbox.x >= target_bbox.x - 1.0
        assert defect_bbox.y >= target_bbox.y - 1.0
        assert defect_bbox.x + defect_bbox.width <= target_bbox.x + target_bbox.width + 1.0
        assert defect_bbox.y + defect_bbox.height <= target_bbox.y + target_bbox.height + 1.0


def test_jepa_context_mismatch_modes() -> None:
    cfg = RenderConfig.nominal_textured(image_size=256).model_copy(
        update={"blur_sigma": 0.0, "noise_std": 0.0, "anti_alias": False}
    )
    nominal = generate_sample(
        AssemblyType.RECTANGULAR_PLATE, seed=45, split="nominal_val", render_config=cfg
    )
    nom_masks = render_node_masks(nominal.record.expected_graph)
    root_mask = nom_masks[nominal.record.expected_graph.root_node_id]

    for mismatch_kind in DEFAULT_JEPA_MISMATCH_KINDS:
        spec = make_default_anomaly_spec(
            AssemblyType.RECTANGULAR_PLATE,
            AnomalyType.JEPA_CONTEXT_MISMATCH,
            parameters={"mismatch_kind": mismatch_kind},
        )
        anom = generate_sample(
            AssemblyType.RECTANGULAR_PLATE,
            seed=45,
            split="anomaly_test",
            anomaly_spec=spec,
            render_config=cfg,
        )
        assert anom.record.is_anomalous is True
        assert [f.anomaly_type for f in anom.record.expected_graph.anomaly_summary] == [
            AnomalyType.JEPA_CONTEXT_MISMATCH
        ]

        target_node = anom.record.expected_graph.get_node(spec.target_slot_id)
        assert target_node.bbox in anom.record.anomaly_regions

        anom_masks = render_node_masks(anom.record.expected_graph)
        target_mask = anom_masks[spec.target_slot_id]
        assert not np.array_equal(anom.image[target_mask > 0], nominal.image[target_mask > 0])
        assert np.array_equal(anom.image[root_mask == 0], nominal.image[root_mask == 0])

        if mismatch_kind == "motif_swap":
            nom_target = nominal.record.expected_graph.get_node(spec.target_slot_id)
            assert target_node.contour_points != nom_target.contour_points
            assert len(target_node.contour_points) >= 3
            assert target_node.parent_id is not None
            parent_node = anom.record.expected_graph.get_node(target_node.parent_id)
            parent_poly = np.array(
                [[pt.x, pt.y] for pt in parent_node.contour_points], dtype=np.float32
            )
            for pt in target_node.contour_points:
                assert cv2.pointPolygonTest(parent_poly, (pt.x, pt.y), False) >= 0.0


def test_multi_object_cluttered_scene() -> None:
    scene = generate_multi_object_scene(
        [
            (AssemblyType.OCTAGONAL_SIGN, None),
            (
                AssemblyType.CIRCULAR_BADGE,
                make_default_anomaly_spec(
                    AssemblyType.CIRCULAR_BADGE,
                    AnomalyType.APPEARANCE_DEFECT,
                    parameters={"defect_kind": "stain"},
                ),
            ),
            (
                AssemblyType.RECTANGULAR_PLATE,
                make_default_anomaly_spec(
                    AssemblyType.RECTANGULAR_PLATE,
                    AnomalyType.JEPA_CONTEXT_MISMATCH,
                    parameters={"mismatch_kind": "colorway_mismatch"},
                ),
            ),
        ],
        seed=108,
        scene_size=896,
        render_config=RenderConfig.nominal_textured(),
    )
    assert scene.image.shape == (896, 896, 3)
    assert scene.image.dtype == np.uint8
    assert len(scene.objects) == 3
    assert len(scene.placements) == 3
    assert [obj.is_anomalous for obj in scene.objects] == [False, True, True]
    assert scene.objects[0].anomaly_regions == ()
    assert len(scene.objects[1].anomaly_regions) == 1
    assert len(scene.objects[2].anomaly_regions) == 1

    root_boxes: list[BoundingBox] = []
    for obj in scene.objects:
        assert obj.expected_graph.image_width == 896
        assert obj.expected_graph.image_height == 896
        assert obj.expected_graph.max_depth == 2
        root_boxes.append(obj.expected_graph.get_node(obj.expected_graph.root_node_id).bbox)

    for i in range(len(root_boxes)):
        for j in range(i + 1, len(root_boxes)):
            assert not _boxes_overlap(root_boxes[i], root_boxes[j])


def test_disk_persistence_rgb_roundtrip_and_loader(tmp_path: Path) -> None:
    manifest, persisted = generate_dataset(
        output_dir=tmp_path,
        base_seed=77,
        golden_per_archetype=1,
        nominal_per_archetype=1,
        anomalies_per_type=1,
        golden_config=RenderConfig.clean(image_size=256),
        nominal_config=RenderConfig.nominal_textured(image_size=256),
        anomaly_config=RenderConfig.nominal_textured(image_size=256),
    )

    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "images").is_dir()
    assert (tmp_path / "records").is_dir()
    assert (tmp_path / "graphs").is_dir()
    assert manifest.golden_count == 3
    assert manifest.nominal_val_count == 3
    assert manifest.anomaly_count == 3 * (len(PASS1_ANOMALY_TYPES) + 3 + 3) == 36
    assert manifest.sample_count == 42
    assert len(ALL_SYNTHETIC_ANOMALY_TYPES) == 8

    first = persisted[0]
    assert first.record.image_relpath is not None
    loaded_rgb = load_image_file(tmp_path / first.record.image_relpath, mode="rgb")
    assert loaded_rgb.shape == (256, 256, 3)
    assert loaded_rgb.dtype == np.uint8
    assert np.array_equal(loaded_rgb, first.image)

    loaded_gray = load_image_file(tmp_path / first.record.image_relpath, mode="grayscale")
    assert loaded_gray.shape == (256, 256)
    assert loaded_gray.dtype == np.uint8

    loaded_sample = load_sample(tmp_path, first.record.sample_id, mode="rgb")
    assert loaded_sample.record == first.record
    assert np.array_equal(loaded_sample.image, first.image)

    assert len(list(iter_dataset(tmp_path, split="golden"))) == 3
    assert len(list(iter_dataset(tmp_path, assembly_type=AssemblyType.CIRCULAR_BADGE))) == 14
    assert len(list(iter_dataset(tmp_path, anomaly_type=AnomalyType.APPEARANCE_DEFECT))) == 9
    assert len(list(iter_dataset(tmp_path, is_anomalous=False))) == 6

    masks = render_node_masks(first.record.expected_graph)
    assert set(masks.keys()) == {n.node_id for n in first.record.expected_graph.nodes}
    for mask in masks.values():
        assert mask.shape == (256, 256)
        assert mask.dtype == np.uint8
        assert np.any(mask > 0)

    summary = summarize_dataset(tmp_path, verify_files=True)
    assert summary.sample_count == 42
    assert summary.verified_samples == 42
    assert summary.golden_count == 3
    assert summary.nominal_val_count == 3
    assert summary.anomaly_count == 36
    assert summary.image_shapes == ((256, 256, 3),)

    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "does_not_exist")
    with pytest.raises(KeyError):
        load_sample(tmp_path, "nonexistent_sample_id")
    with pytest.raises(FileNotFoundError):
        load_image_file(tmp_path / "images" / "missing.png")
    with pytest.raises(ValueError):
        load_image_file(
            tmp_path / first.record.image_relpath,
            mode=cast(ImageColorMode, "hsv"),
        )

    bad_png = tmp_path / "corrupt.png"
    bad_png.write_bytes(b"not-a-valid-png")
    with pytest.raises(ValueError):
        load_image_file(bad_png, mode="rgb")

    assert first.record.graph_relpath is not None
    assert persisted[1].record.graph_relpath is not None
    graph_file = tmp_path / first.record.graph_relpath
    other_graph_file = tmp_path / persisted[1].record.graph_relpath
    original_graph_text = graph_file.read_text(encoding="utf-8")
    graph_file.write_text(other_graph_file.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError):
        summarize_dataset(tmp_path, verify_files=True)
    graph_file.write_text(original_graph_text, encoding="utf-8")

    graph_file.unlink()
    with pytest.raises(FileNotFoundError):
        summarize_dataset(tmp_path, verify_files=True)


def test_cli_dataset_generate_and_inspect(tmp_path: Path) -> None:
    ds_dir = tmp_path / "cli_ds"
    gen_res = runner.invoke(
        app,
        [
            "dataset",
            "generate",
            "--output-dir",
            str(ds_dir),
            "--image-size",
            "256",
            "--golden",
            "1",
            "--nominal",
            "1",
            "--anomalies",
            "1",
            "--profile",
            "nominal_textured",
        ],
    )
    assert gen_res.exit_code == 0
    manifest = DatasetManifest.model_validate_json(gen_res.stdout)
    assert manifest.sample_count == 42

    inspect_res = runner.invoke(
        app,
        ["dataset", "inspect", "--dataset-dir", str(ds_dir), "--verify-files"],
    )
    assert inspect_res.exit_code == 0
    summary = DatasetSummary.model_validate_json(inspect_res.stdout)
    assert summary.verified_samples == 42
    assert summary.sample_count == 42

    bad_profile_res = runner.invoke(
        app,
        [
            "dataset",
            "generate",
            "--output-dir",
            str(tmp_path / "bad_ds"),
            "--profile",
            "unknown_profile",
        ],
    )
    assert bad_profile_res.exit_code != 0

    missing_res = runner.invoke(
        app,
        ["dataset", "inspect", "--dataset-dir", str(tmp_path / "missing_ds")],
    )
    assert missing_res.exit_code == 1
