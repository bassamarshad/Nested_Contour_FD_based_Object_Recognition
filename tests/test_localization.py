"""Offline CPU/GPU tests for Phase 2 neural localization, canonicalization, and tiling."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from typer.testing import CliRunner

from hfor.cli import app
from hfor.datasets import (
    AssemblyType,
    RenderConfig,
    generate_multi_object_scene,
    generate_sample,
    render_node_masks,
)
from hfor.localization import (
    BoxProposal,
    CanonicalizeConfig,
    DetectedRegion,
    GroundingDinoSam2Config,
    GroundingDinoSam2Detector,
    HierarchicalLocalizer,
    HierarchicalMaskNet,
    LocalizationBackend,
    LocalizationPipelineConfig,
    NeuralFpnConfig,
    NeuralFpnDetector,
    NeuralFpnTrainConfig,
    OracleMaskDetector,
    TilingConfig,
    YoloRawDetection,
    YoloSam2Config,
    YoloSam2Detector,
    build_localizer,
    canonicalize_parent,
    compute_canonical_transform,
    compute_mask_iou,
    deduplicate_regions_nms,
    estimate_canonical_pose,
    load_checkpoint,
    mask_to_contour_and_pose,
    project_canonical_heatmap_to_image,
    reconstruct_tile_coverage_map,
    save_checkpoint,
    train_neural_localizer,
)
from hfor.schema.graph import BoundingBox, HierarchyGraph, save_graph

runner = CliRunner()


def test_neural_dependencies_and_headless_opencv_import() -> None:
    import transformers
    import ultralytics

    assert len(transformers.__version__) > 0
    assert len(ultralytics.__version__) > 0

    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[8:24, 8:24, 0] = 200
    blurred = cv2.GaussianBlur(arr, (3, 3), 0.5)
    assert blurred.shape == (32, 32, 3)


def test_oracle_hierarchy_reconstruction_and_nms() -> None:
    sample = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=11,
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    gt_graph = sample.record.expected_graph
    oracle = OracleMaskDetector.from_graph(gt_graph)
    localizer = build_localizer(
        LocalizationBackend.ORACLE,
        detector=oracle,
        pipeline_config=LocalizationPipelineConfig(
            backend=LocalizationBackend.ORACLE,
            canonicalize=CanonicalizeConfig(canvas_size=256),
            tiling=TilingConfig(scales=(64, 128)),
        ),
    )

    result = localizer.localize_single(sample.image, source_image_id="rect_11")
    loc_graph = result.graph
    assert len(loc_graph.nodes) == len(gt_graph.nodes)
    assert loc_graph.max_depth == gt_graph.max_depth

    for node in gt_graph.nodes:
        matched = loc_graph.get_node(node.node_id)
        assert matched.depth == node.depth
        assert matched.parent_id == node.parent_id
        assert set(matched.child_ids) == set(node.child_ids)
        assert (
            abs(matched.relative_geometry.scale_ratio - node.relative_geometry.scale_ratio) < 0.04
        )
        assert abs(matched.relative_geometry.area_ratio - node.relative_geometry.area_ratio) < 0.04

    # Verify NMS deduplicates near-identical parent detections keeping higher confidence.
    regions = oracle.detect_regions(sample.image)
    parent_reg = next(r for r in regions if r.role == "parent")
    dup_low = DetectedRegion(
        region_id="dup_low",
        class_label=parent_reg.class_label,
        role="parent",
        confidence=0.40,
        bbox=parent_reg.bbox,
        mask=parent_reg.mask.copy(),
        contour_points=parent_reg.contour_points,
        pose=parent_reg.pose,
    )
    deduped = deduplicate_regions_nms([dup_low, *regions], iou_threshold=0.80)
    dedup_ids = {r.region_id for r in deduped}
    assert "dup_low" not in dedup_ids
    assert parent_reg.region_id in dedup_ids


def test_multi_object_scene_separation_with_oracle() -> None:
    scene = generate_multi_object_scene(
        [
            (AssemblyType.OCTAGONAL_SIGN, None),
            (AssemblyType.RECTANGULAR_PLATE, None),
        ],
        seed=27,
        scene_size=512,
        render_config=RenderConfig.nominal_textured(image_size=512),
    )
    expected_graphs = [rec.expected_graph for rec in scene.objects]
    all_regions: list[DetectedRegion] = []
    for obj_idx, gt_graph in enumerate(expected_graphs):
        masks = render_node_masks(gt_graph)
        for node in gt_graph.nodes:
            mask = masks[node.node_id]
            pts, bbox, pose, _ = mask_to_contour_and_pose(mask, min_area=4.0)
            all_regions.append(
                DetectedRegion(
                    region_id=f"obj{obj_idx}_{node.node_id}",
                    class_label=node.class_label,
                    role="parent" if node.parent_id is None else "child",
                    confidence=0.95,
                    bbox=bbox,
                    mask=mask,
                    contour_points=pts,
                    pose=pose,
                    slot_hint=f"obj{obj_idx}_{node.node_id}",
                )
            )

    localizer = HierarchicalLocalizer(
        OracleMaskDetector(regions=all_regions),
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.ORACLE,
            canonicalize=CanonicalizeConfig(canvas_size=256),
            tiling=TilingConfig(scales=(64,)),
        ),
    )
    loc_scene = localizer.localize_scene(scene.image, source_image_id="multi_27")
    assert len(loc_scene.objects) == len(expected_graphs)
    expected_counts = sorted(len(g.nodes) for g in expected_graphs)
    actual_counts = sorted(len(o.graph.nodes) for o in loc_scene.objects)
    assert actual_counts == expected_counts


def test_pose_canonicalization_invertibility_and_rotation_invariance() -> None:
    cfg_a = RenderConfig.clean(image_size=256).model_copy(
        update={"max_rotation_deg": 0.0, "max_shift_px": 0.0}
    )
    sample_a = generate_sample(AssemblyType.RECTANGULAR_PLATE, seed=5, render_config=cfg_a)
    graph_a = sample_a.record.expected_graph

    # Synthesize a rotated, shifted sample image via explicit affine warp to test pure invariance.
    center = (128.0, 128.0)
    rot_deg = 32.0
    warp_mat = cv2.getRotationMatrix2D(center, rot_deg, 0.92)
    warp_mat[0, 2] += 14.0
    warp_mat[1, 2] -= 10.0
    img_b = np.asarray(
        cv2.warpAffine(sample_a.image, warp_mat, (256, 256), flags=cv2.INTER_LINEAR),
        dtype=np.uint8,
    )

    masks_a = render_node_masks(graph_a)
    parent_mask_a = masks_a[graph_a.root_node_id]
    child_masks_a = {nid: m for nid, m in masks_a.items() if nid != graph_a.root_node_id}

    parent_mask_b = np.asarray(
        cv2.warpAffine(parent_mask_a, warp_mat, (256, 256), flags=cv2.INTER_NEAREST),
        dtype=np.uint8,
    )
    child_masks_b: dict[str, NDArray[np.uint8]] = {
        nid: np.asarray(
            cv2.warpAffine(m, warp_mat, (256, 256), flags=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )
        for nid, m in child_masks_a.items()
    }

    canon_cfg = CanonicalizeConfig(canvas_size=256, padding_ratio=0.15)
    pose_a = estimate_canonical_pose(parent_mask_a, child_masks=child_masks_a)
    pose_b = estimate_canonical_pose(parent_mask_b, child_masks=child_masks_b)

    crop_a = canonicalize_parent(
        sample_a.image,
        parent_mask_a,
        child_masks_a,
        pose_a,
        parent_node_id=graph_a.root_node_id,
        object_class=graph_a.object_class,
        config=canon_cfg,
    )
    crop_b = canonicalize_parent(
        img_b,
        parent_mask_b,
        child_masks_b,
        pose_b,
        parent_node_id=graph_a.root_node_id,
        object_class=graph_a.object_class,
        config=canon_cfg,
    )

    # Round-trip matrix error < 1e-6 px.
    rng = np.random.default_rng(7)
    rand_pts = rng.uniform(10.0, 240.0, size=(32, 2))
    rt_pts = crop_b.transform.to_image_points(crop_b.transform.to_canonical_points(rand_pts))
    assert float(np.max(np.abs(rt_pts - rand_pts))) < 1e-6

    # Verify rotated/shifted parent canonicalizes to nearly identical upright parent mask.
    aligned_iou = compute_mask_iou(crop_a.canonical_parent_mask, crop_b.canonical_parent_mask)
    assert aligned_iou > 0.90

    # Verify canonical heatmap peak projects back to the exact rotated image coordinate.
    target_img_pt = np.array([[156.0, 104.0]], dtype=np.float64)
    canon_pt = crop_b.transform.to_canonical_points(target_img_pt)[0]
    yy, xx = np.mgrid[0:256, 0:256]
    heatmap = np.exp(
        -((xx - float(canon_pt[0])) ** 2 + (yy - float(canon_pt[1])) ** 2) / (2.0 * 3.0**2)
    ).astype(np.float32)
    img_heatmap = project_canonical_heatmap_to_image(
        heatmap,
        crop_b.transform,
        image_width=256,
        image_height=256,
    )
    peak_y, peak_x = np.unravel_index(int(np.argmax(img_heatmap)), img_heatmap.shape)
    assert math.hypot(float(peak_x) - 156.0, float(peak_y) - 104.0) < 1.5

    # Check compute_canonical_transform helper independently.
    tf = compute_canonical_transform(pose_b, config=canon_cfg)
    assert tf.canvas_size == 256


def test_multiscale_patch_tiling_coverage_and_child_linkage() -> None:
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=19,
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    oracle = OracleMaskDetector.from_graph(sample.record.expected_graph)
    localizer = HierarchicalLocalizer(
        oracle,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.ORACLE,
            canonicalize=CanonicalizeConfig(canvas_size=256),
            tiling=TilingConfig(scales=(48, 96), stride_ratio=0.5, min_parent_coverage=0.25),
        ),
    )
    obj = localizer.localize_single(sample.image, source_image_id="oct_19")
    grid = obj.tile_grid
    assert len(grid.tiles) > 0
    assert len(grid.tiles_at_scale(0)) > 0
    assert len(grid.tiles_at_scale(1)) > 0

    for tile in grid.tiles:
        assert tile.spec.parent_mask_coverage >= 0.25
        assert tile.rgb.shape[:2] == (tile.spec.tile_size, tile.spec.tile_size)
        assert tile.mask.shape == (tile.spec.tile_size, tile.spec.tile_size)
        assert len(tile.spec.image_quad) == 4
        assert tile.spec.image_bbox.area > 0.0

    assert any(tile.spec.primary_child_id is not None for tile in grid.tiles)

    # Interior eroded parent mask should have 100% tile coverage.
    cov_map = reconstruct_tile_coverage_map(grid)
    eroded = cv2.erode(
        obj.canonical_crop.canonical_parent_mask,
        np.ones((15, 15), dtype=np.uint8),
    )
    assert int(np.count_nonzero(eroded > 0)) > 0
    assert bool(np.all(cov_map[eroded > 0] >= 1.0))


def test_neural_fpn_training_checkpoint_and_inference() -> None:
    render_cfg = RenderConfig.nominal_textured(image_size=256)
    train_samples = (
        [
            generate_sample(AssemblyType.OCTAGONAL_SIGN, seed=100 + i, render_config=render_cfg)
            for i in range(2)
        ]
        + [
            generate_sample(AssemblyType.CIRCULAR_BADGE, seed=200 + i, render_config=render_cfg)
            for i in range(2)
        ]
        + [
            generate_sample(AssemblyType.RECTANGULAR_PLATE, seed=300 + i, render_config=render_cfg)
            for i in range(2)
        ]
    )

    # Forward pass shape check on CPU (and CUDA when available).
    net = HierarchicalMaskNet(base_channels=16)
    dummy = torch.randn(1, 3, 128, 128)
    seg_out, cls_out = net(dummy)
    assert seg_out.shape == (1, 4, 128, 128)
    assert cls_out.shape == (1, 3)

    if torch.cuda.is_available():
        cuda_net = HierarchicalMaskNet(base_channels=16).to("cuda:0")
        seg_cuda, cls_cuda = cuda_net(dummy.to("cuda:0"))
        assert seg_cuda.device.type == "cuda"
        assert cls_cuda.shape == (1, 3)

    train_cfg = NeuralFpnTrainConfig(
        epochs=16,
        batch_size=2,
        learning_rate=5e-3,
        input_size=128,
        base_channels=16,
        seed=42,
        device="cpu",
    )
    trained_model, metrics = train_neural_localizer(train_samples, config=train_cfg)
    assert metrics.final_loss < metrics.initial_loss
    assert metrics.mean_parent_iou > 0.50

    tmp_dir = Path("/tmp/hfor_test_fpn_ckpt")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = tmp_dir / "fpn_test.pt"
    infer_cfg = NeuralFpnConfig(
        input_size=128,
        base_channels=16,
        device="cpu",
        parent_threshold=0.50,
        child_threshold=0.45,
        min_parent_area=100.0,
        min_child_area=12.0,
    )
    save_checkpoint(trained_model, ckpt_path, config=infer_cfg, metrics=metrics)
    reloaded_model, reloaded_cfg = load_checkpoint(ckpt_path, device="cpu")
    assert reloaded_cfg.input_size == 128

    with torch.inference_mode():
        orig_seg, _ = trained_model(dummy)
        reloaded_seg, _ = reloaded_model(dummy)
    assert torch.allclose(orig_seg, reloaded_seg, atol=1e-6)

    detector = NeuralFpnDetector(config=infer_cfg.model_copy(update={"weights_path": ckpt_path}))
    localizer = HierarchicalLocalizer(
        detector,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.NEURAL_FPN,
            canonicalize=CanonicalizeConfig(canvas_size=128),
            tiling=TilingConfig(scales=(32, 64)),
        ),
    )
    eval_ious: list[float] = []
    for idx, eval_sample in enumerate(train_samples):
        localized = localizer.localize_single(eval_sample.image, source_image_id=f"eval_fpn_{idx}")
        gt_parent_mask = render_node_masks(eval_sample.record.expected_graph)[
            eval_sample.record.expected_graph.root_node_id
        ]
        eval_ious.append(compute_mask_iou(localized.parent_mask, gt_parent_mask))
        assert len(localized.tile_grid.tiles) > 0
    assert sum(eval_ious) / len(eval_ious) > 0.70


def test_gdino_sam2_and_yolo_sam2_adapters_offline_stubs(tmp_path: Path) -> None:
    sample = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=33,
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    gt_graph = sample.record.expected_graph
    masks = render_node_masks(gt_graph)
    parent_node = gt_graph.get_node(gt_graph.root_node_id)
    child_nodes = [n for n in gt_graph.nodes if n.parent_id is not None]

    # 1. Stubbed 2-stage GroundingDinoSam2Detector.
    def _stub_box_detector(
        img: NDArray[np.uint8],
        prompts: Sequence[str],
    ) -> list[BoxProposal]:
        if "assembly" in prompts:
            return [
                BoxProposal(
                    bbox=parent_node.bbox,
                    label="circular_badge",
                    confidence=0.92,
                )
            ]
        # Stage 2 receives parent crop; synthesize centered box inside crop.
        ch, cw = img.shape[:2]
        return [
            BoxProposal(
                bbox=BoundingBox(
                    x=cw * 0.30,
                    y=ch * 0.30,
                    width=max(8.0, cw * 0.40),
                    height=max(8.0, ch * 0.40),
                ),
                label="emblem",
                confidence=0.88,
            )
        ]

    def _stub_mask_generator(
        img: NDArray[np.uint8],
        proposals: Sequence[BoxProposal],
    ) -> list[NDArray[np.uint8]]:
        h, w = img.shape[:2]
        if (h, w) == (256, 256) and len(proposals) == 1 and proposals[0].label == "circular_badge":
            return [masks[parent_node.node_id]]
        out: list[NDArray[np.uint8]] = []
        for prop in proposals:
            m = np.zeros((h, w), dtype=np.uint8)
            x0 = max(0, round(prop.bbox.x_min))
            y0 = max(0, round(prop.bbox.y_min))
            x1 = min(w, round(prop.bbox.x_max))
            y1 = min(h, round(prop.bbox.y_max))
            m[y0:y1, x0:x1] = 255
            out.append(m)
        return out

    gdino_detector = GroundingDinoSam2Detector(
        config=GroundingDinoSam2Config(device="cpu", model_dir=tmp_path),
        box_detector_fn=_stub_box_detector,
        mask_generator_fn=_stub_mask_generator,
    )
    gdino_localizer = HierarchicalLocalizer(
        gdino_detector,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.GDINO_SAM2,
            canonicalize=CanonicalizeConfig(canvas_size=128),
            tiling=TilingConfig(scales=(32,)),
        ),
    )
    gdino_res = gdino_localizer.localize_single(sample.image, source_image_id="gdino_33")
    assert gdino_res.graph.object_class == "circular_badge"
    assert len(gdino_res.graph.nodes) == 2

    # 2. Stubbed YoloSam2Detector (both direct mask and box-only + SAM 2 refinement).
    def _stub_yolo(img: NDArray[np.uint8]) -> list[YoloRawDetection]:
        _ = img
        dets = [
            YoloRawDetection(
                bbox=parent_node.bbox,
                label="circular_badge",
                confidence=0.96,
                mask=masks[parent_node.node_id],
            )
        ]
        if child_nodes:
            dets.append(
                YoloRawDetection(
                    bbox=child_nodes[0].bbox,
                    label="core_star",
                    confidence=0.90,
                    mask=None,
                )
            )
        return dets

    def _stub_sam2(
        img: NDArray[np.uint8],
        boxes: Sequence[BoundingBox],
    ) -> list[NDArray[np.uint8]]:
        _ = img
        _ = boxes
        return [masks[child_nodes[0].node_id]]

    yolo_detector = YoloSam2Detector(
        config=YoloSam2Config(device="cpu"),
        yolo_runner=_stub_yolo,
        sam2_runner=_stub_sam2,
    )
    yolo_localizer = HierarchicalLocalizer(
        yolo_detector,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.YOLO_SAM2,
            canonicalize=CanonicalizeConfig(canvas_size=128),
            tiling=TilingConfig(scales=(32,)),
        ),
    )
    yolo_res = yolo_localizer.localize_single(sample.image, source_image_id="yolo_33")
    assert len(yolo_res.graph.nodes) == 2

    # 3. Missing local weights under local_files_only=True raise FileNotFoundError offline.
    missing_yolo = YoloSam2Detector(
        config=YoloSam2Config(
            yolo_weights=tmp_path / "missing_yolo.pt",
            local_files_only=True,
            device="cpu",
        )
    )
    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        missing_yolo.detect_regions(sample.image)

    missing_gdino = GroundingDinoSam2Detector(
        config=GroundingDinoSam2Config(
            detector_model_id="nonexistent/local-gdino-tiny",
            model_dir=tmp_path,
            local_files_only=True,
            device="cpu",
        )
    )
    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        missing_gdino.detect_regions(sample.image)


def test_localize_cli_train_and_run_commands(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "models"
    train_res = runner.invoke(
        app,
        [
            "localize",
            "train-fpn",
            "--output-dir",
            str(ckpt_dir),
            "--epochs",
            "2",
            "--image-size",
            "128",
            "--base-channels",
            "16",
            "--samples-per-archetype",
            "1",
            "--device",
            "cpu",
        ],
    )
    assert train_res.exit_code == 0, train_res.stdout + train_res.stderr
    train_payload = json.loads(train_res.stdout)
    assert (ckpt_dir / "fpn_localizer.pt").is_file()
    assert train_payload["sample_count"] == 3

    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=55,
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    img_path = tmp_path / "sample.png"
    graph_path = tmp_path / "sample_graph.json"
    cv2.imwrite(str(img_path), cv2.cvtColor(sample.image, cv2.COLOR_RGB2BGR))
    save_graph(sample.record.expected_graph, graph_path)

    oracle_out = tmp_path / "oracle_out"
    oracle_res = runner.invoke(
        app,
        [
            "localize",
            "run",
            "--image",
            str(img_path),
            "--backend",
            "oracle",
            "--graph",
            str(graph_path),
            "--output-dir",
            str(oracle_out),
            "--canvas-size",
            "128",
            "--tile-scales",
            "32,64",
        ],
    )
    assert oracle_res.exit_code == 0, oracle_res.stdout + oracle_res.stderr
    oracle_payload = json.loads(oracle_res.stdout)
    assert oracle_payload["object_count"] == 1
    written_graph = HierarchyGraph.model_validate_json(
        (oracle_out / "sample_obj_0.json").read_text(encoding="utf-8")
    )
    assert written_graph.object_class == "octagonal_sign"
    assert (oracle_out / "sample_obj_0_canonical.png").is_file()
    assert (oracle_out / "sample_obj_0_tiles.json").is_file()

    # Error path when oracle lacks --graph.
    bad_res = runner.invoke(
        app,
        ["localize", "run", "--image", str(img_path), "--backend", "oracle"],
    )
    assert bad_res.exit_code == 1


def test_isotropic_child_pca_recovery_and_frame_sync() -> None:
    cfg = RenderConfig.clean(image_size=256).model_copy(
        update={"max_rotation_deg": 0.0, "max_shift_px": 0.0}
    )
    sample_a = generate_sample(AssemblyType.OCTAGONAL_SIGN, seed=8, render_config=cfg)
    masks_a = render_node_masks(sample_a.record.expected_graph)
    p_mask_a = masks_a[sample_a.record.expected_graph.root_node_id]
    c_masks_a = {
        nid: m for nid, m in masks_a.items() if nid != sample_a.record.expected_graph.root_node_id
    }

    warp = cv2.getRotationMatrix2D((128.0, 128.0), 37.0, 1.0)
    p_mask_b = np.asarray(
        cv2.warpAffine(p_mask_a, warp, (256, 256), flags=cv2.INTER_NEAREST), dtype=np.uint8
    )
    c_masks_b = {
        nid: np.asarray(
            cv2.warpAffine(m, warp, (256, 256), flags=cv2.INTER_NEAREST), dtype=np.uint8
        )
        for nid, m in c_masks_a.items()
    }
    pose_a = estimate_canonical_pose(
        p_mask_a, child_masks=c_masks_a, recover_isotropic_from_children=True
    )
    pose_b = estimate_canonical_pose(
        p_mask_b, child_masks=c_masks_b, recover_isotropic_from_children=True
    )
    img_b = np.asarray(
        cv2.warpAffine(sample_a.image, warp, (256, 256), flags=cv2.INTER_LINEAR), dtype=np.uint8
    )
    crop_a = canonicalize_parent(
        sample_a.image,
        p_mask_a,
        c_masks_a,
        pose_a,
        parent_node_id="p",
        object_class="octagonal_sign",
        config=CanonicalizeConfig(canvas_size=128),
    )
    crop_b = canonicalize_parent(
        img_b,
        p_mask_b,
        c_masks_b,
        pose_b,
        parent_node_id="p",
        object_class="octagonal_sign",
        config=CanonicalizeConfig(canvas_size=128),
    )
    assert compute_mask_iou(crop_a.canonical_parent_mask, crop_b.canonical_parent_mask) > 0.85

    # Verify NeuralFpnDetector two-pass refinement runs on multi-object scenes
    scene = generate_multi_object_scene(
        [(AssemblyType.OCTAGONAL_SIGN, None), (AssemblyType.RECTANGULAR_PLATE, None)],
        seed=44,
        scene_size=512,
        render_config=RenderConfig.nominal_textured(image_size=512),
    )
    train_samples = [
        generate_sample(
            atype,
            seed=100 + idx,
            render_config=RenderConfig.nominal_textured(image_size=256),
        )
        for idx, atype in enumerate(
            (
                AssemblyType.OCTAGONAL_SIGN,
                AssemblyType.RECTANGULAR_PLATE,
                AssemblyType.OCTAGONAL_SIGN,
                AssemblyType.RECTANGULAR_PLATE,
            )
        )
    ]
    fpn_model, _ = train_neural_localizer(
        train_samples,
        config=NeuralFpnTrainConfig(
            epochs=10, input_size=128, base_channels=16, device="cpu", seed=11
        ),
    )
    detector = NeuralFpnDetector(
        model=fpn_model,
        config=NeuralFpnConfig(
            input_size=128,
            base_channels=16,
            refine_parent_crops=True,
            min_parent_crop_area_ratio=0.45,
            device="cpu",
        ),
    )
    regions = detector.detect_regions(scene.image)
    assert isinstance(regions, list)


def test_gdino_sam2_transformers_4x_and_5x_signature_dispatch() -> None:
    from types import SimpleNamespace

    from hfor.localization.gdino_sam2 import _call_post_process_grounded, _call_post_process_masks

    class _ProcV4:
        def __init__(self) -> None:
            self.grounded_kwargs: dict[str, object] = {}
            self.mask_args: tuple[object, ...] = ()

        def post_process_grounded_object_detection(
            self,
            outputs: object,
            input_ids: object,
            box_threshold: float = 0.25,
            text_threshold: float = 0.25,
            target_sizes: list[tuple[int, int]] | None = None,
        ) -> list[dict[str, object]]:
            self.grounded_kwargs = {
                "box_threshold": box_threshold,
                "text_threshold": text_threshold,
                "target_sizes": target_sizes,
            }
            return []

        def post_process_masks(
            self,
            masks: object,
            original_sizes: object,
            reshaped_input_sizes: object,
        ) -> list[object]:
            self.mask_args = (masks, original_sizes, reshaped_input_sizes)
            return []

    class _ProcV5:
        def __init__(self) -> None:
            self.grounded_kwargs: dict[str, object] = {}
            self.mask_args: tuple[object, ...] = ()

        def post_process_grounded_object_detection(
            self,
            outputs: object,
            input_ids: object,
            threshold: float = 0.25,
            text_threshold: float = 0.25,
            target_sizes: list[tuple[int, int]] | None = None,
        ) -> list[dict[str, object]]:
            self.grounded_kwargs = {
                "threshold": threshold,
                "text_threshold": text_threshold,
                "target_sizes": target_sizes,
            }
            return []

        def post_process_masks(
            self,
            masks: object,
            original_sizes: object,
        ) -> list[object]:
            self.mask_args = (masks, original_sizes)
            return []

    p4 = _ProcV4()
    _call_post_process_grounded(
        p4,
        SimpleNamespace(),
        torch.zeros((1, 2), dtype=torch.long),
        box_threshold=0.33,
        text_threshold=0.22,
        target_sizes=[(128, 128)],
    )
    assert p4.grounded_kwargs["box_threshold"] == pytest.approx(0.33)
    assert p4.grounded_kwargs["text_threshold"] == pytest.approx(0.22)
    _call_post_process_masks(
        p4,
        torch.zeros((1, 1, 1, 16, 16)),
        {
            "original_sizes": torch.tensor([[128, 128]]),
            "reshaped_input_sizes": torch.tensor([[128, 128]]),
        },
    )
    assert len(p4.mask_args) == 3

    p5 = _ProcV5()
    _call_post_process_grounded(
        p5,
        SimpleNamespace(),
        torch.zeros((1, 2), dtype=torch.long),
        box_threshold=0.31,
        text_threshold=0.21,
        target_sizes=[(128, 128)],
    )
    assert p5.grounded_kwargs["threshold"] == pytest.approx(0.31)
    assert p5.grounded_kwargs["text_threshold"] == pytest.approx(0.21)
    _call_post_process_masks(
        p5,
        torch.zeros((1, 1, 1, 16, 16)),
        {"original_sizes": torch.tensor([[128, 128]])},
    )
    assert len(p5.mask_args) == 2


def test_yolo_sam2_polygon_and_resized_mask_extraction() -> None:
    from types import SimpleNamespace

    from hfor.localization.yolo_sam2 import YoloSam2Config, YoloSam2Detector

    img = np.zeros((100, 120, 3), dtype=np.uint8)
    poly = np.array([[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0]], dtype=np.float32)

    class _StubBoxes:
        def __init__(self) -> None:
            self.xyxy = torch.tensor([[20.0, 20.0, 80.0, 80.0]])
            self.conf = torch.tensor([0.92])
            self.cls = torch.tensor([0])

        def __len__(self) -> int:
            return 1

    class _StubYolo:
        def predict(self, **kwargs: object) -> list[object]:
            _ = kwargs
            return [
                SimpleNamespace(
                    names={0: "assembly"},
                    boxes=_StubBoxes(),
                    masks=SimpleNamespace(
                        data=torch.ones((1, 64, 64)),
                        xy=[poly],
                    ),
                )
            ]

    det = YoloSam2Detector(config=YoloSam2Config(local_files_only=False, device="cpu"))
    det._yolo_model = _StubYolo()
    regions = det.detect_regions(img)
    assert len(regions) == 1
    assert regions[0].mask.shape == (100, 120)
    assert regions[0].mask[50, 50] == 255
    assert regions[0].mask[5, 5] == 0
