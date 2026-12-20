"""Offline CPU tests for SHA-256 pipeline bundle integrity verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hfor.anomaly import (
    BundleIntegrityError,
    Pass2AnomalyPipeline,
    compute_bundle_checksums,
    verify_pipeline_bundle,
)
from hfor.datasets import AssemblyType, RenderConfig, generate_sample
from hfor.embeddings import EmbeddingConfig
from hfor.jepa import JepaTrainConfig
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    LocalizationPipelineConfig,
    OracleMaskDetector,
    TilingConfig,
)


def _save_tiny_pipeline(bundle_dir: Path) -> Pass2AnomalyPipeline:
    loc_cfg = LocalizationPipelineConfig(
        canonicalize=CanonicalizeConfig(canvas_size=128),
        tiling=TilingConfig(scales=(32, 64)),
    )
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=55,
        sample_id="bundle_s0",
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    det = OracleMaskDetector.from_graph(sample.record.expected_graph)
    loc = HierarchicalLocalizer(det, config=loc_cfg).localize_single(
        sample.image, source_image_id=sample.record.sample_id
    )
    pipe, _ = Pass2AnomalyPipeline.fit_from_localized(
        [loc],
        embedding_config=EmbeddingConfig(),
        jepa_train_config=JepaTrainConfig(epochs=5, device="cpu"),
    )
    pipe.save(bundle_dir)
    return pipe


def test_bundle_save_writes_and_verifies_sha256_checksums(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "pipeline"
    pipe = _save_tiny_pipeline(bundle_dir)
    assert pipe.bundle_id is not None and pipe.bundle_id.startswith("hfor-bundle-")
    assert pipe.checksums_verified is True

    verified, checksums = verify_pipeline_bundle(bundle_dir, require_checksums=True)
    assert verified is True
    assert "structural_model.json" in checksums
    assert checksums == compute_bundle_checksums(bundle_dir)

    reloaded = Pass2AnomalyPipeline.load(bundle_dir, device="cpu", verify_checksums=True)
    assert reloaded.bundle_id == pipe.bundle_id
    assert reloaded.checksums_verified is True


def test_bundle_detects_tampering_and_missing_artifact(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "pipeline_tamper"
    _save_tiny_pipeline(bundle_dir)

    target = bundle_dir / "structural_model.json"
    orig = target.read_text(encoding="utf-8")
    target.write_text(orig + " ", encoding="utf-8")

    with pytest.raises(BundleIntegrityError, match="SHA-256 checksum mismatch"):
        verify_pipeline_bundle(bundle_dir, require_checksums=True)
    with pytest.raises(BundleIntegrityError, match="SHA-256 checksum mismatch"):
        Pass2AnomalyPipeline.load(bundle_dir, device="cpu", verify_checksums=True)

    target.unlink()
    with pytest.raises(BundleIntegrityError, match="Bundle artifact missing"):
        verify_pipeline_bundle(bundle_dir, require_checksums=True)


def test_bundle_legacy_manifest_without_checksums(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "pipeline_legacy"
    _save_tiny_pipeline(bundle_dir)

    manifest_path = bundle_dir / "pipeline_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["file_checksums"] = {}
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    verified, checksums = verify_pipeline_bundle(bundle_dir, require_checksums=False)
    assert verified is False
    assert checksums == {}

    with pytest.raises(BundleIntegrityError, match="does not contain file_checksums"):
        verify_pipeline_bundle(bundle_dir, require_checksums=True)

    reloaded = Pass2AnomalyPipeline.load(bundle_dir, device="cpu", verify_checksums=True)
    assert reloaded.checksums_verified is False
