"""Offline tests for Phase 6 industrial dataset adapters, masks, root-only pipeline, and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from hfor.anomaly import Pass2AnomalyPipeline
from hfor.benchmark import BenchmarkConfig, BenchmarkMode, run_benchmark
from hfor.cli import app
from hfor.datasets import (
    IndustrialIngestConfig,
    IndustrialMaskMode,
    ingest_custom_folder,
    ingest_mvtec_ad,
    ingest_visa,
    iter_dataset,
    load_sample_defect_mask,
    summarize_dataset,
)
from hfor.localization import (
    CanonicalizeConfig,
    DetectedRegion,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    OracleMaskDetector,
    TilingConfig,
    mask_to_contour_and_pose,
)
from hfor.schema.graph import HierarchyGraph

runner = CliRunner()


def _make_texture_img(seed: int, size: int = 128) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), (120, 125, 130), dtype=np.float32)
    noise = rng.normal(0.0, 5.0, size=(size, size, 3)).astype(np.float32)
    return np.asarray(np.clip(base + noise, 0.0, 255.0), dtype=np.uint8)


def _make_object_img(
    seed: int,
    size: int = 128,
    *,
    with_hole: bool = False,
    defect_xy: tuple[int, int, int, int] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (225, 225, 225), dtype=np.uint8)
    # Draw high-contrast centered object disk.
    cv2.circle(img, (size // 2, size // 2), size // 3, (60, 80, 110), thickness=-1)
    if with_hole:
        cv2.circle(img, (size // 2 - 12, size // 2 - 6), 10, (220, 220, 220), thickness=-1)
        cv2.circle(img, (size // 2 + 14, size // 2 + 8), 8, (220, 220, 220), thickness=-1)
    jitter = rng.normal(0.0, 2.0, size=img.shape)
    img = np.asarray(np.clip(img.astype(np.float32) + jitter, 0.0, 255.0), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    if defect_xy is not None:
        x0, y0, x1, y1 = defect_xy
        img[y0:y1, x0:x1] = (235, 30, 30)
        mask[y0:y1, x0:x1] = 255
    return img, mask


def _write_rgb(path: Path, rgb: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _write_mask(path: Path, mask: NDArray[np.uint8]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask)


def test_ingest_mvtec_ad_texture_and_foreground_modes(tmp_path: Path) -> None:
    src = tmp_path / "mvtec_src"
    # Category 1: root-only texture ("tile")
    for i in range(3):
        _write_rgb(src / "tile" / "train" / "good" / f"00{i}.png", _make_texture_img(10 + i))
    _write_rgb(src / "tile" / "test" / "good" / "000.png", _make_texture_img(20))
    bad_tile = _make_texture_img(30)
    bad_tile[48:72, 48:72] = (240, 25, 25)
    tile_mask = np.zeros((128, 128), dtype=np.uint8)
    tile_mask[48:72, 48:72] = 255
    _write_rgb(src / "tile" / "test" / "crack" / "000.png", bad_tile)
    _write_mask(src / "tile" / "ground_truth" / "crack" / "000_mask.png", tile_mask)

    # Category 2: foreground object with internal holes ("metal_nut")
    for i in range(2):
        obj_img, _ = _make_object_img(100 + i, with_hole=True)
        _write_rgb(src / "metal_nut" / "train" / "good" / f"00{i}.png", obj_img)
    val_img, _ = _make_object_img(110, with_hole=True)
    _write_rgb(src / "metal_nut" / "test" / "good" / "000.png", val_img)
    bad_obj, obj_mask = _make_object_img(120, with_hole=True, defect_xy=(58, 58, 76, 76))
    _write_rgb(src / "metal_nut" / "test" / "bent" / "000.png", bad_obj)
    _write_mask(src / "metal_nut" / "ground_truth" / "bent" / "000_mask.png", obj_mask)

    # FULL_FRAME ingestion for tile
    out_tile = tmp_path / "mvtec_tile_out"
    manifest_tile = ingest_mvtec_ad(
        src,
        out_tile,
        config=IndustrialIngestConfig(
            categories=("tile",),
            mask_mode=IndustrialMaskMode.FULL_FRAME,
            image_size=128,
        ),
    )
    assert manifest_tile.schema_version == "1.0.0"
    assert manifest_tile.golden_count == 3
    assert manifest_tile.nominal_val_count == 1
    assert manifest_tile.anomaly_count == 1
    summary = summarize_dataset(out_tile, verify_files=True)
    assert summary.mask_count == 1
    assert summary.verified_samples == 5

    anom_tile = next(iter_dataset(out_tile, is_anomalous=True))
    assert len(anom_tile.record.expected_graph.nodes) == 1
    assert anom_tile.record.expected_graph.metadata.get("gt_mask_relpath") is not None
    assert (
        anom_tile.record.injected_anomalies[0].parameters.get("industrial_defect_name") == "crack"
    )
    assert len(anom_tile.record.anomaly_regions) == 1
    loaded_mask = load_sample_defect_mask(out_tile, anom_tile.record)
    assert loaded_mask is not None
    assert np.array_equal(loaded_mask > 0, tile_mask > 0)

    # FOREGROUND_OTSU with internal parts extraction for metal_nut
    out_nut = tmp_path / "mvtec_nut_out"
    manifest_nut = ingest_mvtec_ad(
        src,
        out_nut,
        config=IndustrialIngestConfig(
            categories=("metal_nut",),
            mask_mode=IndustrialMaskMode.FOREGROUND_OTSU,
            extract_internal_parts=True,
            min_contour_area=32.0,
        ),
    )
    assert manifest_nut.sample_count == 4
    golden_nut = next(iter_dataset(out_nut, split="golden"))
    assert len(golden_nut.record.expected_graph.nodes) >= 2
    assert summarize_dataset(out_nut, verify_files=True).mask_count == 1


def test_ingest_visa_csv_and_folder_and_custom_folder(tmp_path: Path) -> None:
    # 1. VisA folder layout
    visa_folder = tmp_path / "visa_folder"
    for i in range(4):
        img, _ = _make_object_img(200 + i)
        _write_rgb(visa_folder / "candle" / "Data" / "Images" / "Normal" / f"{i:04d}.png", img)
    bad_img, bad_mask = _make_object_img(210, defect_xy=(54, 54, 74, 74))
    _write_rgb(visa_folder / "candle" / "Data" / "Images" / "Anomaly" / "0000.png", bad_img)
    _write_mask(visa_folder / "candle" / "Data" / "Masks" / "Anomaly" / "0000.png", bad_mask)

    out_vf = tmp_path / "visa_folder_out"
    m_vf = ingest_visa(
        visa_folder,
        out_vf,
        config=IndustrialIngestConfig(
            mask_mode=IndustrialMaskMode.FOREGROUND_OTSU,
            val_fraction=0.25,
            seed=7,
        ),
    )
    assert m_vf.golden_count == 3
    assert m_vf.nominal_val_count == 1
    assert m_vf.anomaly_count == 1
    assert summarize_dataset(out_vf, verify_files=True).mask_count == 1

    # 2. VisA CSV layout
    visa_csv = tmp_path / "visa_csv"
    _write_rgb(visa_csv / "pipe" / "train" / "n0.png", _make_texture_img(300))
    _write_rgb(visa_csv / "pipe" / "test" / "n1.png", _make_texture_img(301))
    bad_p, bad_pm = _make_object_img(302, defect_xy=(30, 30, 60, 60))
    _write_rgb(visa_csv / "pipe" / "test" / "a0.png", bad_p)
    _write_mask(visa_csv / "pipe" / "masks" / "a0.png", bad_pm)
    csv_path = visa_csv / "split_csv" / "1cls.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "split", "label", "image", "mask"])
        writer.writerow(["pipe", "train", "normal", "pipe/train/n0.png", ""])
        writer.writerow(["pipe", "test", "normal", "pipe/test/n1.png", ""])
        writer.writerow(["pipe", "test", "anomaly", "pipe/test/a0.png", "pipe/masks/a0.png"])

    out_vc = tmp_path / "visa_csv_out"
    m_vc = ingest_visa(visa_csv, out_vc)
    assert m_vc.golden_count == 1
    assert m_vc.nominal_val_count == 1
    assert m_vc.anomaly_count == 1
    assert summarize_dataset(out_vc, verify_files=True).mask_count == 1

    # 3. Custom folder (flat single-class + LOCALIZER mode)
    custom_flat = tmp_path / "custom_flat"
    img_g, _ = _make_object_img(400)
    _write_rgb(custom_flat / "good" / "g0.png", img_g)
    img_v, _ = _make_object_img(401)
    _write_rgb(custom_flat / "val" / "v0.png", img_v)
    img_a, mask_a = _make_object_img(402, defect_xy=(44, 44, 68, 68))
    _write_rgb(custom_flat / "defects" / "a0.png", img_a)
    _write_mask(custom_flat / "masks" / "a0_mask.png", mask_a)

    stub_mask = np.zeros((128, 128), dtype=np.uint8)
    stub_mask[20:108, 20:108] = 255
    pts, bbox, pose, _ = mask_to_contour_and_pose(stub_mask, min_area=16.0)
    stub_det = OracleMaskDetector(
        regions=[
            DetectedRegion(
                region_id="loc_root",
                class_label="widget",
                role="parent",
                confidence=0.99,
                bbox=bbox,
                mask=stub_mask,
                contour_points=pts,
                pose=pose,
            )
        ]
    )
    out_cf = tmp_path / "custom_flat_out"
    m_cf = ingest_custom_folder(
        custom_flat,
        out_cf,
        object_class="widget",
        config=IndustrialIngestConfig(mask_mode=IndustrialMaskMode.LOCALIZER),
        detector=stub_det,
    )
    assert m_cf.assembly_types == ("widget",)
    assert summarize_dataset(out_cf, verify_files=True).mask_count == 1


def test_root_only_pipeline_and_leak_free_dataset_benchmark(tmp_path: Path) -> None:
    src = tmp_path / "ind_mvtec"
    for i in range(4):
        _write_rgb(src / "tile" / "train" / "good" / f"g{i}.png", _make_texture_img(500 + i))
    for i in range(2):
        _write_rgb(src / "tile" / "test" / "good" / f"v{i}.png", _make_texture_img(520 + i))
    for i in range(2):
        bad = _make_texture_img(540 + i)
        bad[40:84, 40:84] = (240, 20, 20)
        m = np.zeros((128, 128), dtype=np.uint8)
        m[40:84, 40:84] = 255
        _write_rgb(src / "tile" / "test" / "stain" / f"a{i}.png", bad)
        _write_mask(src / "tile" / "ground_truth" / "stain" / f"a{i}_mask.png", m)

    ds_dir = tmp_path / "ind_ds"
    ingest_mvtec_ad(
        src,
        ds_dir,
        config=IndustrialIngestConfig(mask_mode=IndustrialMaskMode.FULL_FRAME, image_size=128),
    )

    # Fit, save, load, and inspect root-only pipeline
    loc_cfg = LocalizationPipelineConfig(
        backend=LocalizationBackend.ORACLE,
        canonicalize=CanonicalizeConfig(canvas_size=128),
        tiling=TilingConfig(scales=(32, 64)),
    )
    golden_locs = []
    for s in iter_dataset(ds_dir, split="golden"):
        det = OracleMaskDetector.from_graph(s.record.expected_graph)
        golden_locs.append(
            HierarchicalLocalizer(det, config=loc_cfg).localize_single(
                s.image, source_image_id=s.record.sample_id
            )
        )
    pipe, jepa_metrics = Pass2AnomalyPipeline.fit_from_localized(golden_locs)
    assert jepa_metrics.target_count == 0
    assert jepa_metrics.epochs == 0

    pipe_dir = tmp_path / "root_pipe"
    pipe.save(pipe_dir)
    reloaded_pipe = Pass2AnomalyPipeline.load(pipe_dir, device="cpu")
    anom_s = next(iter_dataset(ds_dir, is_anomalous=True))
    anom_loc = HierarchicalLocalizer(
        OracleMaskDetector.from_graph(anom_s.record.expected_graph), config=loc_cfg
    ).localize_single(anom_s.image, source_image_id=anom_s.record.sample_id)
    res = reloaded_pipe.inspect_localized(anom_loc)
    assert res.max_jepa_score == 0.0
    assert res.is_anomalous
    assert res.graph.schema_version == "1.0.0"

    # Leak-free dataset benchmark (4 golden excluded -> nominal_count == 2, not 6)
    ov_dir = tmp_path / "overlays"
    report = run_benchmark(
        BenchmarkConfig(
            mode=BenchmarkMode.DATASET,
            backend=LocalizationBackend.ORACLE,
            canvas_size=128,
            tile_scales=(32, 64),
            run_ablation=False,
            save_overlays_dir=ov_dir,
            device="cpu",
        ),
        data_dir=ds_dir,
    )
    assert report.dataset is not None
    assert report.dataset.nominal_count == 2
    assert report.dataset.anomalous_count == 2
    assert report.dataset.mask_sample_count == 2
    assert report.dataset.image_auroc is not None
    assert report.dataset.image_auroc >= 0.99
    assert report.dataset.pixel_auroc is not None
    assert report.dataset.pixel_auroc >= 0.80
    assert report.dataset.pixel_aupro is not None
    assert report.dataset.mask_dice is not None
    assert report.dataset.mask_iou is not None
    assert len(report.dataset.per_category) == 1
    assert report.dataset.per_category[0].category == "tile"
    assert any(ov_dir.glob("*_overlay.png"))
    assert any(ov_dir.glob("*_panel.png"))


def test_cli_industrial_ingest_commands(tmp_path: Path) -> None:
    src = tmp_path / "cli_mvtec"
    _write_rgb(src / "bottle" / "train" / "good" / "000.png", _make_texture_img(600, 64))
    _write_rgb(src / "bottle" / "test" / "good" / "000.png", _make_texture_img(601, 64))
    bad = _make_texture_img(602, 64)
    bad[20:40, 20:40] = (250, 10, 10)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:40, 20:40] = 255
    _write_rgb(src / "bottle" / "test" / "broken_large" / "000.png", bad)
    _write_mask(src / "bottle" / "ground_truth" / "broken_large" / "000_mask.png", mask)

    out_mvtec = tmp_path / "cli_mvtec_out"
    res = runner.invoke(
        app,
        [
            "dataset",
            "ingest-mvtec",
            "--source",
            str(src),
            "--output",
            str(out_mvtec),
            "--mask-mode",
            "full_frame",
        ],
    )
    assert res.exit_code == 0, res.stdout + res.stderr
    payload = json.loads(res.stdout)
    assert payload["sample_count"] == 3
    graph_file = next((out_mvtec / "graphs").glob("*.json"))
    g = HierarchyGraph.model_validate_json(graph_file.read_text(encoding="utf-8"))
    assert g.schema_version == "1.0.0"

    # CLI ingest-folder
    custom = tmp_path / "cli_custom"
    _write_rgb(custom / "part_a" / "train" / "g0.png", _make_texture_img(610, 64))
    _write_rgb(custom / "part_a" / "train" / "g1.png", _make_texture_img(611, 64))
    _write_rgb(custom / "part_a" / "anomaly" / "a0.png", bad)
    _write_mask(custom / "part_a" / "masks" / "a0_mask.png", mask)
    out_custom = tmp_path / "cli_custom_out"
    res_c = runner.invoke(
        app,
        [
            "dataset",
            "ingest-folder",
            "--source",
            str(custom),
            "--output",
            str(out_custom),
            "--mask-mode",
            "full_frame",
        ],
    )
    assert res_c.exit_code == 0, res_c.stdout + res_c.stderr

    # CLI ingest-visa
    visa = tmp_path / "cli_visa"
    _write_rgb(visa / "pcb" / "Data" / "Images" / "Normal" / "0.png", _make_texture_img(620, 64))
    _write_rgb(visa / "pcb" / "Data" / "Images" / "Normal" / "1.png", _make_texture_img(621, 64))
    _write_rgb(visa / "pcb" / "Data" / "Images" / "Anomaly" / "0.png", bad)
    _write_mask(visa / "pcb" / "Data" / "Masks" / "Anomaly" / "0.png", mask)
    out_visa = tmp_path / "cli_visa_out"
    res_v = runner.invoke(
        app,
        [
            "dataset",
            "ingest-visa",
            "--source",
            str(visa),
            "--output",
            str(out_visa),
        ],
    )
    assert res_v.exit_code == 0, res_v.stdout + res_v.stderr

    # Verify read-only summary rejects corrupted/missing mask files cleanly
    missing_mask = next((out_mvtec / "masks").glob("*.png"))
    missing_mask.unlink()
    with pytest.raises(FileNotFoundError):
        summarize_dataset(out_mvtec, verify_files=True)
