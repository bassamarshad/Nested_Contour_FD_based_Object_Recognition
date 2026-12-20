"""Real-world industrial dataset ingestion adapters (MVTec-AD, VisA, custom folders)."""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.datasets.loader import load_image_file
from hfor.localization.base import (
    HierarchicalLocalizer,
    LocalizationPipelineConfig,
    RegionDetector,
)
from hfor.localization.hierarchy import (
    ResolvedTree,
    ResolvedTreeNode,
    build_hierarchy_graph,
    mask_to_contour_and_pose,
)
from hfor.localization.types import DetectedRegion, LocalizationBackend
from hfor.schema.dataset import (
    AnomalySpec,
    DatasetManifest,
    DatasetSplit,
    SampleIndexEntry,
    SampleRecord,
)
from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    HierarchyGraph,
    MetadataScalar,
    save_graph,
)

INDUSTRIAL_GENERATOR_VERSION: Final[str] = "industrial-1.0.0"
_IMAGE_EXTENSIONS: Final[tuple[str, ...]] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")

_STRUCTURAL_DEFECT_KEYWORDS: Final[tuple[tuple[str, AnomalyType], ...]] = (
    ("missing", AnomalyType.MISSING_CHILD),
    ("absent", AnomalyType.MISSING_CHILD),
    ("extra", AnomalyType.EXTRA_CHILD),
    ("misplac", AnomalyType.SPATIAL_DRIFT),
    ("shift", AnomalyType.SPATIAL_DRIFT),
    ("rotat", AnomalyType.ROTATION_SHIFT),
    ("twist", AnomalyType.ROTATION_SHIFT),
    ("scale", AnomalyType.SCALE_SHIFT),
    ("size", AnomalyType.SCALE_SHIFT),
    ("broken", AnomalyType.SHAPE_DEFECT),
    ("bent", AnomalyType.SHAPE_DEFECT),
    ("crack", AnomalyType.SHAPE_DEFECT),
    ("hole", AnomalyType.SHAPE_DEFECT),
    ("cut", AnomalyType.SHAPE_DEFECT),
    ("deform", AnomalyType.SHAPE_DEFECT),
    ("flip", AnomalyType.SHAPE_DEFECT),
    ("chip", AnomalyType.SHAPE_DEFECT),
    ("dent", AnomalyType.SHAPE_DEFECT),
    ("poke", AnomalyType.SHAPE_DEFECT),
    ("tear", AnomalyType.SHAPE_DEFECT),
)


class IndustrialMaskMode(StrEnum):
    """Hierarchy extraction strategy used when ingesting real-world industrial imagery."""

    FULL_FRAME = "full_frame"
    FOREGROUND_OTSU = "foreground_otsu"
    LOCALIZER = "localizer"


class IndustrialIngestConfig(BaseModel):
    """Configuration for MVTec-AD, VisA, and custom inspection folder ingestion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mask_mode: IndustrialMaskMode = IndustrialMaskMode.FULL_FRAME
    categories: tuple[str, ...] | None = None
    image_size: int | None = Field(default=None, ge=32, le=2048)
    max_golden_per_category: int | None = Field(default=None, ge=1)
    max_nominal_val_per_category: int | None = Field(default=None, ge=1)
    max_anomalies_per_category: int | None = Field(default=None, ge=1)
    extract_internal_parts: bool = False
    val_fraction: float = Field(default=0.20, ge=0.0, lt=0.80, allow_inf_nan=False)
    seed: int = 42
    min_contour_area: float = Field(default=24.0, ge=4.0, allow_inf_nan=False)
    min_defect_area: int = Field(default=4, ge=1)
    max_internal_parts: int = Field(default=24, ge=1, le=256)
    dataset_name: str | None = None


@dataclass(frozen=True)
class _RawIndustrialItem:
    category: str
    split: DatasetSplit
    is_anomalous: bool
    defect_name: str | None
    image_path: Path
    mask_path: Path | None
    source_name: str
    stem_hint: str


def _sanitize_token(value: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", value.strip()).strip("_.")
    return cleaned if cleaned else "item"


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    files = [
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name)


def _cap_items(
    items: Sequence[_RawIndustrialItem],
    limit: int | None,
) -> list[_RawIndustrialItem]:
    if limit is None or len(items) <= limit:
        return list(items)
    return list(items[:limit])


def _resolve_mask_candidate(mask_dir: Path, image_stem: str) -> Path | None:
    if not mask_dir.is_dir():
        return None
    for candidate_name in (
        f"{image_stem}_mask.png",
        f"{image_stem}.png",
        f"{image_stem}_mask.bmp",
        f"{image_stem}.bmp",
        f"{image_stem}_mask.tif",
        f"{image_stem}.tif",
    ):
        cand = mask_dir / candidate_name
        if cand.is_file():
            return cand
    return None


def _map_defect_to_anomaly_type(defect_name: str | None) -> AnomalyType:
    if not defect_name:
        return AnomalyType.APPEARANCE_DEFECT
    lowered = defect_name.lower()
    for keyword, atype in _STRUCTURAL_DEFECT_KEYWORDS:
        if keyword in lowered:
            return atype
    return AnomalyType.APPEARANCE_DEFECT


def _resize_image_and_mask(
    image_rgb: NDArray[np.uint8],
    mask: NDArray[np.uint8] | None,
    image_size: int | None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8] | None]:
    if image_size is None:
        return image_rgb, mask
    h, w = image_rgb.shape[:2]
    if h == image_size and w == image_size:
        return image_rgb, mask
    resized_rgb = cv2.resize(
        image_rgb,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA if max(h, w) > image_size else cv2.INTER_LINEAR,
    )
    resized_mask: NDArray[np.uint8] | None = None
    if mask is not None:
        raw_mask = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
        resized_mask = np.asarray((raw_mask > 0).astype(np.uint8) * 255, dtype=np.uint8)
    return np.asarray(resized_rgb, dtype=np.uint8), resized_mask


def _extract_defect_bboxes(
    mask: NDArray[np.uint8],
    *,
    min_defect_area: int,
) -> tuple[BoundingBox, ...]:
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return ()
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes: list[BoundingBox] = []
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_defect_area:
            continue
        x = float(stats[label_idx, cv2.CC_STAT_LEFT])
        y = float(stats[label_idx, cv2.CC_STAT_TOP])
        w = max(1.0, float(stats[label_idx, cv2.CC_STAT_WIDTH]))
        h = max(1.0, float(stats[label_idx, cv2.CC_STAT_HEIGHT]))
        boxes.append(BoundingBox(x=x, y=y, width=w, height=h))

    if boxes:
        boxes.sort(key=lambda b: (-b.area, b.y, b.x))
        return tuple(boxes)

    ys, xs = np.nonzero(binary)
    x0 = float(xs.min())
    y0 = float(ys.min())
    w = max(1.0, float(xs.max() - xs.min() + 1))
    h = max(1.0, float(ys.max() - ys.min() + 1))
    return (BoundingBox(x=x0, y=y0, width=w, height=h),)


def _build_full_frame_mask(height: int, width: int) -> NDArray[np.uint8]:
    mask = np.zeros((height, width), dtype=np.uint8)
    x0 = 1 if width > 4 else 0
    y0 = 1 if height > 4 else 0
    x1 = width - 1 if width > 4 else width
    y1 = height - 1 if height > 4 else height
    mask[y0:y1, x0:x1] = 255
    return mask


def _extract_foreground_otsu_mask(
    image_rgb: NDArray[np.uint8],
    *,
    min_contour_area: float,
) -> NDArray[np.uint8]:
    height, width = image_rgb.shape[:2]
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = max(1, min(6, min(height, width) // 16))
    border_pixels = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg_median[None, None, :], axis=2)
    max_dist = float(dist.max())
    if max_dist < 1e-4:
        return _build_full_frame_mask(height, width)

    dist_u8 = np.clip((dist / max_dist) * 255.0, 0.0, 255.0).astype(np.uint8)
    _, binary = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _build_full_frame_mask(height, width)
    largest = max(contours, key=cv2.contourArea)
    if float(cv2.contourArea(largest)) < min_contour_area:
        return _build_full_frame_mask(height, width)

    root_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(root_mask, [largest], -1, 255.0, thickness=cv2.FILLED)
    # If Otsu selected nearly the entire frame border, ensure a 1-px inset.
    if np.count_nonzero(root_mask) >= int(0.99 * height * width):
        return _build_full_frame_mask(height, width)
    return root_mask


def _extract_internal_part_masks(
    image_rgb: NDArray[np.uint8],
    root_mask: NDArray[np.uint8],
    *,
    min_contour_area: float,
    max_internal_parts: int,
) -> list[NDArray[np.uint8]]:
    height, width = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    root_bool = root_mask > 0
    root_area = float(np.count_nonzero(root_bool))
    if root_area < max(min_contour_area * 4.0, 64.0):
        return []

    fg_pixels = gray[root_bool]
    if fg_pixels.size == 0 or float(np.std(fg_pixels)) < 3.0:
        return []

    # Detect holes or high-contrast sub-components strictly inside the eroded root mask.
    interior = cv2.erode(root_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if not np.any(interior):
        return []
    median_val = float(np.median(fg_pixels))
    deviation = np.abs(gray.astype(np.float32) - median_val)
    max_dev = float(deviation[interior > 0].max())
    if max_dev < 8.0:
        return []

    dev_u8 = np.zeros((height, width), dtype=np.uint8)
    dev_u8[interior > 0] = np.clip((deviation[interior > 0] / max_dev) * 255.0, 0.0, 255.0).astype(
        np.uint8
    )
    _, sub_bin = cv2.threshold(dev_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sub_bin = cv2.bitwise_and(sub_bin, interior)
    sub_bin = cv2.morphologyEx(
        sub_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    contours, hierarchy = cv2.findContours(sub_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return []

    candidates: list[tuple[float, NDArray[np.uint8]]] = []
    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        # Accept top-level internal blobs (and direct hole rings) that are strictly smaller.
        area = float(cv2.contourArea(cnt))
        if area < min_contour_area or area > 0.75 * root_area:
            continue
        if int(hier[idx][3]) != -1 and area > 0.50 * root_area:
            continue
        part_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(part_mask, [cnt], -1, 255.0, thickness=cv2.FILLED)
        candidates.append((area, part_mask))

    candidates.sort(key=lambda item: -item[0])
    return [mask for _, mask in candidates[:max_internal_parts]]


def _build_graph_from_mask_mode(
    image_rgb: NDArray[np.uint8],
    *,
    category: str,
    sample_id: str,
    config: IndustrialIngestConfig,
    detector: RegionDetector | None,
    extra_metadata: dict[str, MetadataScalar],
) -> HierarchyGraph:
    height, width = image_rgb.shape[:2]

    if config.mask_mode == IndustrialMaskMode.LOCALIZER and detector is not None:
        localizer = HierarchicalLocalizer(
            detector,
            config=LocalizationPipelineConfig(backend=detector.backend),
        )
        scene = localizer.localize_scene(image_rgb, source_image_id=sample_id)
        if scene.objects:
            best = max(scene.objects, key=lambda o: o.confidence)
            merged_meta = dict(best.graph.metadata)
            merged_meta.update(extra_metadata)
            return best.graph.model_copy(
                update={
                    "graph_id": f"{sample_id}_graph",
                    "object_class": category,
                    "metadata": merged_meta,
                }
            )

    if config.mask_mode == IndustrialMaskMode.FULL_FRAME:
        root_mask = _build_full_frame_mask(height, width)
    else:
        root_mask = _extract_foreground_otsu_mask(
            image_rgb,
            min_contour_area=config.min_contour_area,
        )

    contour_pts, bbox, pose, area = mask_to_contour_and_pose(
        root_mask,
        min_area=min(config.min_contour_area, float(max(4, (height * width) // 4))),
    )
    root_region = DetectedRegion(
        region_id="node_root",
        class_label=category,
        role="parent",
        confidence=1.0,
        bbox=bbox,
        mask=root_mask,
        contour_points=contour_pts,
        pose=pose,
        slot_hint="node_root",
    )
    tree_nodes: list[ResolvedTreeNode] = [
        ResolvedTreeNode(region=root_region, area=area, parent_index=None, depth=0)
    ]

    if config.mask_mode == IndustrialMaskMode.FOREGROUND_OTSU and config.extract_internal_parts:
        part_masks = _extract_internal_part_masks(
            image_rgb,
            root_mask,
            min_contour_area=config.min_contour_area,
            max_internal_parts=config.max_internal_parts,
        )
        for p_idx, part_mask in enumerate(part_masks):
            try:
                p_pts, p_bbox, p_pose, p_area = mask_to_contour_and_pose(
                    part_mask,
                    min_area=config.min_contour_area,
                )
            except ValueError:
                continue
            child_region = DetectedRegion(
                region_id=f"part_{p_idx}",
                class_label=f"{category}_part",
                role="child",
                confidence=1.0,
                bbox=p_bbox,
                mask=part_mask,
                contour_points=p_pts,
                pose=p_pose,
                slot_hint=f"part_{p_idx}",
            )
            tree_nodes.append(
                ResolvedTreeNode(region=child_region, area=p_area, parent_index=0, depth=1)
            )

    graph, _ = build_hierarchy_graph(
        ResolvedTree(nodes=tuple(tree_nodes)),
        graph_id=f"{sample_id}_graph",
        source_image_id=sample_id,
        image_width=width,
        image_height=height,
        backend=LocalizationBackend.ORACLE,
        extra_metadata=extra_metadata,
    )
    return graph


def _persist_industrial_items(
    items: Sequence[_RawIndustrialItem],
    *,
    output_dir: Path,
    dataset_name: str,
    config: IndustrialIngestConfig,
    detector: RegionDetector | None,
) -> DatasetManifest:
    if not items:
        msg = f"No industrial images found to ingest into '{output_dir}'."
        raise ValueError(msg)

    images_dir = output_dir / "images"
    records_dir = output_dir / "records"
    graphs_dir = output_dir / "graphs"
    masks_dir = output_dir / "masks"
    for d in (images_dir, records_dir, graphs_dir, masks_dir):
        d.mkdir(parents=True, exist_ok=True)

    index_entries: list[SampleIndexEntry] = []
    used_ids: set[str] = set()
    categories_seen: set[str] = set()
    golden_count = 0
    nominal_val_count = 0
    anomaly_count = 0

    for idx, item in enumerate(items):
        image_rgb = load_image_file(item.image_path, mode="rgb")
        gt_mask: NDArray[np.uint8] | None = None
        if item.mask_path is not None and item.mask_path.is_file():
            raw_mask = load_image_file(item.mask_path, mode="grayscale")
            if raw_mask.shape != image_rgb.shape[:2]:
                raw_mask = np.asarray(
                    cv2.resize(
                        raw_mask,
                        (image_rgb.shape[1], image_rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ),
                    dtype=np.uint8,
                )
            gt_mask = np.asarray((raw_mask > 0).astype(np.uint8) * 255, dtype=np.uint8)

        image_rgb, gt_mask = _resize_image_and_mask(image_rgb, gt_mask, config.image_size)

        defect_tok = _sanitize_token(item.defect_name) if item.defect_name else "good"
        base_id = (
            f"{_sanitize_token(item.category)}_{item.split}_{defect_tok}_"
            f"{_sanitize_token(item.stem_hint)}"
        )
        sample_id = base_id
        suffix = 1
        while sample_id in used_ids:
            sample_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(sample_id)

        extra_meta: dict[str, MetadataScalar] = {
            "industrial_source": item.source_name,
            "industrial_category": item.category,
            "industrial_mask_mode": config.mask_mode.value,
        }
        if item.defect_name:
            extra_meta["industrial_defect_name"] = item.defect_name

        has_non_empty_mask = gt_mask is not None and bool(np.any(gt_mask > 0))
        mask_relpath: str | None = None
        defect_bboxes: tuple[BoundingBox, ...] = ()
        if gt_mask is not None and (item.is_anomalous or has_non_empty_mask):
            mask_relpath = f"masks/{sample_id}.png"
            mask_out = output_dir / mask_relpath
            cv2.imwrite(str(mask_out), gt_mask)
            extra_meta["gt_mask_relpath"] = mask_relpath
            defect_bboxes = _extract_defect_bboxes(
                gt_mask,
                min_defect_area=config.min_defect_area,
            )

        graph = _build_graph_from_mask_mode(
            image_rgb,
            category=item.category,
            sample_id=sample_id,
            config=config,
            detector=detector,
            extra_metadata=extra_meta,
        )

        injected_anomalies: tuple[AnomalySpec, ...] = ()
        if item.is_anomalous:
            mapped_type = _map_defect_to_anomaly_type(item.defect_name)
            params: dict[str, MetadataScalar] = {
                "industrial_defect_name": item.defect_name or "anomaly",
                "industrial_source": item.source_name,
            }
            if mask_relpath is not None:
                params["gt_mask_relpath"] = mask_relpath
            injected_anomalies = (
                AnomalySpec(
                    anomaly_type=mapped_type,
                    target_slot_id=graph.root_node_id,
                    severity=AnomalySeverity.MODERATE,
                    parameters=params,
                ),
            )
            summary_flag = AnomalyFlag(
                anomaly_type=mapped_type,
                severity=AnomalySeverity.MODERATE,
                reason=f"Industrial defect label: '{item.defect_name or 'anomaly'}'.",
                target_slot_id=graph.root_node_id,
            )
            graph = graph.model_copy(
                update={
                    "is_anomalous": True,
                    "anomaly_summary": (summary_flag,),
                }
            )

        image_relpath = f"images/{sample_id}.png"
        record_relpath = f"records/{sample_id}.json"
        graph_relpath = f"graphs/{sample_id}.json"

        cv2.imwrite(str(output_dir / image_relpath), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        save_graph(graph, output_dir / graph_relpath)

        record = SampleRecord(
            sample_id=sample_id,
            split=item.split,
            assembly_type=item.category,
            seed=config.seed + idx,
            expected_graph=graph,
            is_anomalous=item.is_anomalous,
            injected_anomalies=injected_anomalies,
            anomaly_regions=defect_bboxes,
        )
        (output_dir / record_relpath).write_text(
            record.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

        categories_seen.add(item.category)
        if item.split == "golden":
            golden_count += 1
        elif item.split == "nominal_val":
            nominal_val_count += 1
        else:
            anomaly_count += 1

        index_entries.append(
            SampleIndexEntry(
                sample_id=sample_id,
                split=item.split,
                assembly_type=item.category,
                seed=record.seed,
                is_anomalous=item.is_anomalous,
                anomaly_types=tuple(spec.anomaly_type for spec in injected_anomalies),
                image_relpath=image_relpath,
                record_relpath=record_relpath,
                graph_relpath=graph_relpath,
            )
        )

    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        dataset_name=dataset_name,
        generator_version=INDUSTRIAL_GENERATOR_VERSION,
        base_seed=config.seed,
        assembly_types=tuple(sorted(categories_seen)),
        sample_count=len(index_entries),
        golden_count=golden_count,
        nominal_val_count=nominal_val_count,
        anomaly_count=anomaly_count,
        samples=tuple(index_entries),
    )
    (output_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _filter_categories(
    available: Sequence[str],
    requested: tuple[str, ...] | None,
) -> list[str]:
    if requested is None or not requested:
        return sorted(available)
    wanted = set(requested)
    return [c for c in sorted(available) if c in wanted]


def _split_nominal_deterministically(
    paths: Sequence[Path],
    *,
    val_fraction: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    if len(paths) <= 1 or val_fraction <= 0.0:
        return list(paths), []
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paths))
    n_val = max(1, min(len(paths) - 1, round(len(paths) * val_fraction)))
    val_indices = sorted(int(i) for i in order[:n_val])
    golden_indices = sorted(int(i) for i in order[n_val:])
    return [paths[i] for i in golden_indices], [paths[i] for i in val_indices]


def ingest_mvtec_ad(
    source_dir: Path,
    output_dir: Path,
    *,
    config: IndustrialIngestConfig | None = None,
    detector: RegionDetector | None = None,
) -> DatasetManifest:
    """Ingest an MVTec-AD directory tree into a validated ``HierarchyGraph`` v1.0.0 dataset."""
    cfg = config if config is not None else IndustrialIngestConfig()
    if not source_dir.is_dir():
        msg = f"MVTec-AD source directory not found: '{source_dir}'."
        raise FileNotFoundError(msg)

    # Support either <root>/<category>/train/good or passing a single <category> directory.
    if (source_dir / "train").is_dir() and (source_dir / "test").is_dir():
        cat_dirs = [source_dir]
    else:
        cat_dirs = [
            d
            for d in sorted(source_dir.iterdir(), key=lambda p: p.name)
            if d.is_dir() and (d / "train").is_dir() and (d / "test").is_dir()
        ]
    cat_map = {d.name: d for d in cat_dirs}
    selected = _filter_categories(list(cat_map.keys()), cfg.categories)
    if not selected:
        msg = f"No matching MVTec-AD categories found under '{source_dir}'."
        raise ValueError(msg)

    items: list[_RawIndustrialItem] = []
    for cat in selected:
        cat_dir = cat_map[cat]
        golden_imgs = _list_images(cat_dir / "train" / "good")
        golden_items = [
            _RawIndustrialItem(
                category=cat,
                split="golden",
                is_anomalous=False,
                defect_name=None,
                image_path=img,
                mask_path=None,
                source_name="mvtec_ad",
                stem_hint=img.stem,
            )
            for img in golden_imgs
        ]
        items.extend(_cap_items(golden_items, cfg.max_golden_per_category))

        val_imgs = _list_images(cat_dir / "test" / "good")
        val_items = [
            _RawIndustrialItem(
                category=cat,
                split="nominal_val",
                is_anomalous=False,
                defect_name=None,
                image_path=img,
                mask_path=None,
                source_name="mvtec_ad",
                stem_hint=img.stem,
            )
            for img in val_imgs
        ]
        items.extend(_cap_items(val_items, cfg.max_nominal_val_per_category))

        anom_items: list[_RawIndustrialItem] = []
        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        for defect_dir in sorted(test_dir.iterdir(), key=lambda p: p.name):
            if not defect_dir.is_dir() or defect_dir.name == "good":
                continue
            defect_name = defect_dir.name
            mask_dir = gt_dir / defect_name
            for img in _list_images(defect_dir):
                anom_items.append(
                    _RawIndustrialItem(
                        category=cat,
                        split="anomaly_test",
                        is_anomalous=True,
                        defect_name=defect_name,
                        image_path=img,
                        mask_path=_resolve_mask_candidate(mask_dir, img.stem),
                        source_name="mvtec_ad",
                        stem_hint=img.stem,
                    )
                )
        items.extend(_cap_items(anom_items, cfg.max_anomalies_per_category))

    dataset_name = cfg.dataset_name or f"mvtec_ad_{'_'.join(selected[:3])}"
    return _persist_industrial_items(
        items,
        output_dir=output_dir,
        dataset_name=dataset_name,
        config=cfg,
        detector=detector,
    )


def _ingest_visa_from_csv(
    source_dir: Path,
    csv_path: Path,
    cfg: IndustrialIngestConfig,
) -> tuple[list[_RawIndustrialItem], list[str]]:
    by_cat_split: dict[tuple[str, DatasetSplit], list[_RawIndustrialItem]] = {}
    categories_found: set[str] = set()
    wanted = set(cfg.categories) if cfg.categories else None

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cat = (row.get("object") or "").strip()
            if not cat or (wanted is not None and cat not in wanted):
                continue
            raw_split = (row.get("split") or "").strip().lower()
            raw_label = (row.get("label") or "").strip().lower()
            img_rel = (row.get("image") or "").strip()
            mask_rel = (row.get("mask") or "").strip()
            if not img_rel:
                continue
            img_path = source_dir / img_rel
            if not img_path.is_file():
                continue

            is_anom = raw_label not in ("normal", "good", "nominal", "0", "")
            if is_anom:
                split: DatasetSplit = "anomaly_test"
                defect_name: str | None = raw_label
            elif raw_split == "train":
                split = "golden"
                defect_name = None
            else:
                split = "nominal_val"
                defect_name = None

            mask_path: Path | None = None
            if mask_rel:
                cand = source_dir / mask_rel
                if cand.is_file():
                    mask_path = cand

            categories_found.add(cat)
            by_cat_split.setdefault((cat, split), []).append(
                _RawIndustrialItem(
                    category=cat,
                    split=split,
                    is_anomalous=is_anom,
                    defect_name=defect_name,
                    image_path=img_path,
                    mask_path=mask_path,
                    source_name="visa",
                    stem_hint=img_path.stem,
                )
            )

    items: list[_RawIndustrialItem] = []
    selected = sorted(categories_found)
    for cat in selected:
        items.extend(_cap_items(by_cat_split.get((cat, "golden"), ()), cfg.max_golden_per_category))
        items.extend(
            _cap_items(by_cat_split.get((cat, "nominal_val"), ()), cfg.max_nominal_val_per_category)
        )
        items.extend(
            _cap_items(by_cat_split.get((cat, "anomaly_test"), ()), cfg.max_anomalies_per_category)
        )
    return items, selected


def _ingest_visa_from_folders(
    source_dir: Path,
    cfg: IndustrialIngestConfig,
) -> tuple[list[_RawIndustrialItem], list[str]]:
    if (source_dir / "Data" / "Images").is_dir():
        cat_dirs = [source_dir]
    else:
        cat_dirs = [
            d
            for d in sorted(source_dir.iterdir(), key=lambda p: p.name)
            if d.is_dir() and (d / "Data" / "Images").is_dir()
        ]
    cat_map = {d.name: d for d in cat_dirs}
    selected = _filter_categories(list(cat_map.keys()), cfg.categories)

    items: list[_RawIndustrialItem] = []
    for cat_idx, cat in enumerate(selected):
        cat_dir = cat_map[cat]
        norm_imgs = _list_images(cat_dir / "Data" / "Images" / "Normal")
        golden_paths, val_paths = _split_nominal_deterministically(
            norm_imgs,
            val_fraction=cfg.val_fraction,
            seed=cfg.seed + cat_idx,
        )
        golden_items = [
            _RawIndustrialItem(
                category=cat,
                split="golden",
                is_anomalous=False,
                defect_name=None,
                image_path=img,
                mask_path=None,
                source_name="visa",
                stem_hint=img.stem,
            )
            for img in golden_paths
        ]
        val_items = [
            _RawIndustrialItem(
                category=cat,
                split="nominal_val",
                is_anomalous=False,
                defect_name=None,
                image_path=img,
                mask_path=None,
                source_name="visa",
                stem_hint=img.stem,
            )
            for img in val_paths
        ]
        anom_dir = cat_dir / "Data" / "Images" / "Anomaly"
        mask_dir = cat_dir / "Data" / "Masks" / "Anomaly"
        anom_items = [
            _RawIndustrialItem(
                category=cat,
                split="anomaly_test",
                is_anomalous=True,
                defect_name="anomaly",
                image_path=img,
                mask_path=_resolve_mask_candidate(mask_dir, img.stem),
                source_name="visa",
                stem_hint=img.stem,
            )
            for img in _list_images(anom_dir)
        ]

        items.extend(_cap_items(golden_items, cfg.max_golden_per_category))
        items.extend(_cap_items(val_items, cfg.max_nominal_val_per_category))
        items.extend(_cap_items(anom_items, cfg.max_anomalies_per_category))
    return items, selected


def ingest_visa(
    source_dir: Path,
    output_dir: Path,
    *,
    config: IndustrialIngestConfig | None = None,
    detector: RegionDetector | None = None,
) -> DatasetManifest:
    """Ingest a VisA dataset (``split_csv/1cls.csv`` or ``Data/Images`` folder layout)."""
    cfg = config if config is not None else IndustrialIngestConfig()
    if not source_dir.is_dir():
        msg = f"VisA source directory not found: '{source_dir}'."
        raise FileNotFoundError(msg)

    csv_path = source_dir / "split_csv" / "1cls.csv"
    if csv_path.is_file():
        items, selected = _ingest_visa_from_csv(source_dir, csv_path, cfg)
    else:
        items, selected = _ingest_visa_from_folders(source_dir, cfg)

    if not items or not selected:
        msg = f"No matching VisA samples found under '{source_dir}'."
        raise ValueError(msg)

    dataset_name = cfg.dataset_name or f"visa_{'_'.join(selected[:3])}"
    return _persist_industrial_items(
        items,
        output_dir=output_dir,
        dataset_name=dataset_name,
        config=cfg,
        detector=detector,
    )


def _find_first_subdir(parent: Path, names: Sequence[str]) -> Path | None:
    for name in names:
        cand = parent / name
        if cand.is_dir():
            return cand
    return None


def _is_custom_class_dir(directory: Path) -> bool:
    return any(
        _find_first_subdir(directory, group) is not None
        for group in (
            ("train", "nominal", "good"),
            ("val", "test_good"),
            ("test_anomaly", "anomaly", "defects"),
        )
    )


def ingest_custom_folder(
    source_dir: Path,
    output_dir: Path,
    *,
    object_class: str | None = None,
    config: IndustrialIngestConfig | None = None,
    detector: RegionDetector | None = None,
) -> DatasetManifest:
    """Ingest a custom industrial inspection folder (flat single-class or multi-class)."""
    cfg = config if config is not None else IndustrialIngestConfig()
    if not source_dir.is_dir():
        msg = f"Custom folder source directory not found: '{source_dir}'."
        raise FileNotFoundError(msg)

    class_dirs: list[tuple[str, Path]]
    if _is_custom_class_dir(source_dir):
        cat_name = object_class or source_dir.name or "custom_part"
        class_dirs = [(cat_name, source_dir)]
    else:
        discovered = [
            (d.name, d)
            for d in sorted(source_dir.iterdir(), key=lambda p: p.name)
            if d.is_dir() and _is_custom_class_dir(d)
        ]
        selected_names = set(_filter_categories([name for name, _ in discovered], cfg.categories))
        class_dirs = [(name, path) for name, path in discovered if name in selected_names]

    if not class_dirs:
        msg = (
            f"No valid inspection subfolders found under '{source_dir}'. "
            "Expected train|nominal|good, val|test_good, and/or test_anomaly|anomaly|defects."
        )
        raise ValueError(msg)

    items: list[_RawIndustrialItem] = []
    for cat_idx, (cat_name, cat_dir) in enumerate(class_dirs):
        train_dir = _find_first_subdir(cat_dir, ("train", "nominal", "good"))
        val_dir = _find_first_subdir(cat_dir, ("val", "test_good"))
        anom_dir = _find_first_subdir(cat_dir, ("test_anomaly", "anomaly", "defects"))
        masks_dir = _find_first_subdir(cat_dir, ("masks", "ground_truth"))

        train_imgs = _list_images(train_dir) if train_dir is not None else []
        val_imgs = _list_images(val_dir) if val_dir is not None else []
        if not val_imgs and len(train_imgs) >= 2 and cfg.val_fraction > 0.0:
            golden_paths, val_paths = _split_nominal_deterministically(
                train_imgs,
                val_fraction=cfg.val_fraction,
                seed=cfg.seed + cat_idx,
            )
        else:
            golden_paths = train_imgs
            val_paths = val_imgs

        golden_items = [
            _RawIndustrialItem(
                category=cat_name,
                split="golden",
                is_anomalous=False,
                defect_name=None,
                image_path=img,
                mask_path=None,
                source_name="custom_folder",
                stem_hint=img.stem,
            )
            for img in golden_paths
        ]
        val_items = [
            _RawIndustrialItem(
                category=cat_name,
                split="nominal_val",
                is_anomalous=False,
                defect_name=None,
                image_path=img,
                mask_path=None,
                source_name="custom_folder",
                stem_hint=img.stem,
            )
            for img in val_paths
        ]

        anom_items: list[_RawIndustrialItem] = []
        if anom_dir is not None:
            for img in _list_images(anom_dir):
                mask_path = (
                    _resolve_mask_candidate(masks_dir, img.stem) if masks_dir is not None else None
                )
                anom_items.append(
                    _RawIndustrialItem(
                        category=cat_name,
                        split="anomaly_test",
                        is_anomalous=True,
                        defect_name="defect",
                        image_path=img,
                        mask_path=mask_path,
                        source_name="custom_folder",
                        stem_hint=img.stem,
                    )
                )
            for sub in sorted(anom_dir.iterdir(), key=lambda p: p.name):
                if not sub.is_dir():
                    continue
                sub_mask_dir = masks_dir / sub.name if masks_dir is not None else None
                for img in _list_images(sub):
                    mask_path = (
                        _resolve_mask_candidate(sub_mask_dir, img.stem)
                        if sub_mask_dir is not None and sub_mask_dir.is_dir()
                        else (
                            _resolve_mask_candidate(masks_dir, img.stem)
                            if masks_dir is not None
                            else None
                        )
                    )
                    anom_items.append(
                        _RawIndustrialItem(
                            category=cat_name,
                            split="anomaly_test",
                            is_anomalous=True,
                            defect_name=sub.name,
                            image_path=img,
                            mask_path=mask_path,
                            source_name="custom_folder",
                            stem_hint=img.stem,
                        )
                    )

        items.extend(_cap_items(golden_items, cfg.max_golden_per_category))
        items.extend(_cap_items(val_items, cfg.max_nominal_val_per_category))
        items.extend(_cap_items(anom_items, cfg.max_anomalies_per_category))

    dataset_name = cfg.dataset_name or f"custom_{_sanitize_token(source_dir.name)}"
    return _persist_industrial_items(
        items,
        output_dir=output_dir,
        dataset_name=dataset_name,
        config=cfg,
        detector=detector,
    )
