"""Read-only dataset loader, mask reconstructor, and integrity summary utilities."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.datasets.archetypes import AssemblyType
from hfor.datasets.generator import GeneratedSample
from hfor.schema.dataset import DatasetManifest, DatasetSplit, SampleIndexEntry, SampleRecord
from hfor.schema.graph import AnomalyType, HierarchyGraph, load_graph

ImageColorMode: TypeAlias = Literal["rgb", "grayscale"]


class DatasetSummary(BaseModel):
    """Read-only integrity and split distribution summary for a dataset directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_name: str
    schema_version: str
    generator_version: str
    base_seed: int
    sample_count: int = Field(ge=0)
    golden_count: int = Field(ge=0)
    nominal_val_count: int = Field(ge=0)
    anomaly_count: int = Field(ge=0)
    assembly_counts: dict[str, int]
    anomaly_type_counts: dict[str, int]
    verified_samples: int = Field(ge=0)
    image_shapes: tuple[tuple[int, ...], ...]
    mask_count: int = Field(default=0, ge=0)


def _validate_color_mode(mode: ImageColorMode) -> None:
    if mode not in ("rgb", "grayscale"):
        msg = f"Unsupported image color mode: {mode!r}. Expected 'rgb' or 'grayscale'."
        raise ValueError(msg)


def _load_sample_record(record_path: Path) -> SampleRecord:
    if not record_path.is_file():
        msg = f"Sample record file not found: '{record_path}'."
        raise FileNotFoundError(msg)
    return SampleRecord.model_validate_json(record_path.read_text(encoding="utf-8"))


def load_image_file(
    image_path: Path,
    *,
    mode: ImageColorMode = "rgb",
) -> NDArray[np.uint8]:
    """Load an image from disk as an ``(H, W, 3)`` RGB or ``(H, W)`` grayscale uint8 array."""
    _validate_color_mode(mode)
    if not image_path.is_file():
        msg = f"Image file not found: '{image_path}'."
        raise FileNotFoundError(msg)

    if mode == "rgb":
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            msg = f"Failed to decode RGB image file: '{image_path}'."
            raise ValueError(msg)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.asarray(rgb, dtype=np.uint8)

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        msg = f"Failed to decode grayscale image file: '{image_path}'."
        raise ValueError(msg)
    return np.asarray(gray, dtype=np.uint8)


def load_manifest(dataset_dir: Path) -> DatasetManifest:
    """Load and validate ``manifest.json`` from ``dataset_dir``."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        msg = f"Dataset manifest not found: '{manifest_path}'."
        raise FileNotFoundError(msg)
    return DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def _load_entry_sample(
    dataset_dir: Path,
    entry: SampleIndexEntry,
    *,
    mode: ImageColorMode,
) -> GeneratedSample:
    record = _load_sample_record(dataset_dir / entry.record_relpath)
    image = load_image_file(dataset_dir / entry.image_relpath, mode=mode)
    return GeneratedSample(image=image, record=record)


def load_sample(
    dataset_dir: Path,
    sample_id: str,
    *,
    mode: ImageColorMode = "rgb",
) -> GeneratedSample:
    """Load a single ``GeneratedSample`` by ``sample_id`` from ``dataset_dir``."""
    _validate_color_mode(mode)
    manifest = load_manifest(dataset_dir)
    for entry in manifest.samples:
        if entry.sample_id == sample_id:
            return _load_entry_sample(dataset_dir, entry, mode=mode)
    msg = f"Sample '{sample_id}' not found in manifest at '{dataset_dir}'."
    raise KeyError(msg)


def iter_dataset(
    dataset_dir: Path,
    *,
    split: DatasetSplit | None = None,
    assembly_type: AssemblyType | str | None = None,
    anomaly_type: AnomalyType | str | None = None,
    is_anomalous: bool | None = None,
    mode: ImageColorMode = "rgb",
) -> Iterator[GeneratedSample]:
    """Lazily iterate over dataset samples matching all optional metadata filters."""
    _validate_color_mode(mode)
    manifest = load_manifest(dataset_dir)
    target_assembly = (
        assembly_type.value if isinstance(assembly_type, AssemblyType) else assembly_type
    )
    target_anomaly = anomaly_type.value if isinstance(anomaly_type, AnomalyType) else anomaly_type

    def _matches(entry: SampleIndexEntry) -> bool:
        if split is not None and entry.split != split:
            return False
        if target_assembly is not None and entry.assembly_type != target_assembly:
            return False
        if is_anomalous is not None and entry.is_anomalous != is_anomalous:
            return False
        return target_anomaly is None or any(
            atype.value == target_anomaly for atype in entry.anomaly_types
        )

    def _iterate() -> Iterator[GeneratedSample]:
        for entry in manifest.samples:
            if _matches(entry):
                yield _load_entry_sample(dataset_dir, entry, mode=mode)

    return _iterate()


def render_node_masks(graph: HierarchyGraph) -> dict[str, NDArray[np.uint8]]:
    """Reconstruct binary ``(H, W)`` uint8 masks (0 or 255) for each node in ``graph``."""
    masks: dict[str, NDArray[np.uint8]] = {}
    for node in graph.nodes:
        mask = np.zeros((graph.image_height, graph.image_width), dtype=np.uint8)
        pts = np.array([[pt.x, pt.y] for pt in node.contour_points], dtype=np.float64)
        pts_i32 = np.rint(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts_i32], 255.0, lineType=cv2.LINE_8)
        masks[node.node_id] = mask
    return masks


def load_sample_defect_mask(
    dataset_dir: Path,
    record: SampleRecord,
) -> NDArray[np.uint8] | None:
    """Load and validate an optional binary pixel defect mask referenced by ``record``.

    Industrial adapters store optional ``(H, W)`` uint8 ``0``/``255`` defect masks under
    ``masks/<sample_id>.png`` and link them via ``expected_graph.metadata["gt_mask_relpath"]``
    to preserve 100% wire compatibility with frozen ``HierarchyGraph`` v1.0.0.
    """
    rel = record.expected_graph.metadata.get("gt_mask_relpath")
    if rel is None or not isinstance(rel, str) or not rel.strip():
        return None
    mask_path = dataset_dir / rel
    raw = load_image_file(mask_path, mode="grayscale")
    expected_hw = (record.expected_graph.image_height, record.expected_graph.image_width)
    if raw.shape != expected_hw:
        msg = (
            f"Defect mask shape {raw.shape} for sample '{record.sample_id}' at '{mask_path}' "
            f"does not match expected_graph dimensions {expected_hw}."
        )
        raise ValueError(msg)
    return (raw > 0).astype(np.uint8) * 255


def summarize_dataset(
    dataset_dir: Path,
    *,
    verify_files: bool = True,
) -> DatasetSummary:
    """Compute a read-only summary and optional file-level integrity check of a dataset."""
    manifest = load_manifest(dataset_dir)

    raw_assembly_counts: dict[str, int] = {}
    raw_anomaly_counts: dict[str, int] = {}
    for entry in manifest.samples:
        raw_assembly_counts[entry.assembly_type] = (
            raw_assembly_counts.get(entry.assembly_type, 0) + 1
        )
        for atype in entry.anomaly_types:
            raw_anomaly_counts[atype.value] = raw_anomaly_counts.get(atype.value, 0) + 1

    verified_samples = 0
    mask_count = 0
    unique_shapes: set[tuple[int, ...]] = set()
    if verify_files:
        for entry in manifest.samples:
            record_path = dataset_dir / entry.record_relpath
            record = _load_sample_record(record_path)

            graph_path = dataset_dir / entry.graph_relpath
            if not graph_path.is_file():
                msg = f"Graph file not found: '{graph_path}'."
                raise FileNotFoundError(msg)
            graph = load_graph(graph_path)
            if graph != record.expected_graph:
                msg = (
                    f"Graph mismatch for sample '{entry.sample_id}' between "
                    f"'{record_path}' and '{graph_path}'."
                )
                raise ValueError(msg)

            image = load_image_file(dataset_dir / entry.image_relpath, mode="rgb")
            expected_hw = (record.expected_graph.image_height, record.expected_graph.image_width)
            if image.shape[:2] != expected_hw:
                msg = (
                    f"Image shape {image.shape} for sample '{entry.sample_id}' does not match "
                    f"expected_graph dimensions {expected_hw}."
                )
                raise ValueError(msg)

            defect_mask = load_sample_defect_mask(dataset_dir, record)
            if defect_mask is not None:
                mask_count += 1

            unique_shapes.add(tuple(int(dim) for dim in image.shape))
            verified_samples += 1

    return DatasetSummary(
        dataset_name=manifest.dataset_name,
        schema_version=manifest.schema_version,
        generator_version=manifest.generator_version,
        base_seed=manifest.base_seed,
        sample_count=manifest.sample_count,
        golden_count=manifest.golden_count,
        nominal_val_count=manifest.nominal_val_count,
        anomaly_count=manifest.anomaly_count,
        assembly_counts={k: raw_assembly_counts[k] for k in sorted(raw_assembly_counts)},
        anomaly_type_counts={k: raw_anomaly_counts[k] for k in sorted(raw_anomaly_counts)},
        verified_samples=verified_samples,
        image_shapes=tuple(sorted(unique_shapes)),
        mask_count=mask_count,
    )
