"""Disk loaders for synthetic and mounted dataset fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.datasets.archetypes import AssemblyType
from hfor.datasets.generator import GeneratedSample
from hfor.schema.dataset import DatasetManifest, DatasetSplit, SampleRecord


def load_image_file(image_path: Path) -> NDArray[np.uint8]:
    """Load an image file in grayscale uint8 format."""
    if not image_path.is_file():
        msg = f"Image file not found: '{image_path}'."
        raise FileNotFoundError(msg)
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        msg = f"Failed to decode image file: '{image_path}'."
        raise ValueError(msg)
    return np.asarray(image, dtype=np.uint8)


def load_manifest(dataset_dir: Path) -> DatasetManifest:
    """Load and validate ``manifest.json`` from ``dataset_dir``."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        msg = f"Dataset manifest not found: '{manifest_path}'."
        raise FileNotFoundError(msg)
    return DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def load_sample(dataset_dir: Path, sample_id: str) -> GeneratedSample:
    """Load a single ``GeneratedSample`` (image + ``SampleRecord``) by ``sample_id``."""
    manifest = load_manifest(dataset_dir)
    entry = next((item for item in manifest.samples if item.sample_id == sample_id), None)
    if entry is None:
        msg = f"Sample '{sample_id}' not found in manifest at '{dataset_dir}'."
        raise KeyError(msg)
    record_path = dataset_dir / entry.record_relpath
    record = SampleRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
    image = load_image_file(dataset_dir / entry.image_relpath)
    return GeneratedSample(image=image, record=record)


def iter_dataset(
    dataset_dir: Path,
    *,
    split: DatasetSplit | None = None,
    assembly_type: AssemblyType | str | None = None,
) -> Iterator[GeneratedSample]:
    """Iterate over samples in ``dataset_dir`` with optional split/archetype filters."""
    manifest = load_manifest(dataset_dir)
    target_assembly = AssemblyType(assembly_type).value if assembly_type is not None else None
    for entry in manifest.samples:
        if split is not None and entry.split != split:
            continue
        if target_assembly is not None and entry.assembly_type != target_assembly:
            continue
        record_path = dataset_dir / entry.record_relpath
        record = SampleRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
        image = load_image_file(dataset_dir / entry.image_relpath)
        yield GeneratedSample(image=image, record=record)
