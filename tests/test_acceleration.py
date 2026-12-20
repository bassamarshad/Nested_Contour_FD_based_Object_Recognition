"""Offline CPU tests for unified batching, ONNX export/runtime parity, and accel profiler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hfor.acceleration import (
    OnnxDenseVisualEncoder,
    export_dinov2_onnx,
    export_jepa_onnx,
    export_neural_fpn_onnx,
    format_acceleration_markdown,
    run_acceleration_benchmark,
)
from hfor.datasets import AssemblyType, RenderConfig, generate_sample
from hfor.embeddings import (
    Dinov2Config,
    EmbeddingBackend,
    EmbeddingConfig,
    HierarchicalEmbeddingExtractor,
    TimmDinov2Encoder,
)
from hfor.jepa import HierarchicalJepaPredictor, JepaConfig, JepaPredictorArch
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    HierarchicalMaskNet,
    LocalizationPipelineConfig,
    LocalizedObjectResult,
    OracleMaskDetector,
    TilingConfig,
)


def _sample_localized() -> LocalizedObjectResult:
    sample = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=21,
        sample_id="accel_obj",
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    det = OracleMaskDetector.from_graph(sample.record.expected_graph)
    loc_cfg = LocalizationPipelineConfig(
        canonicalize=CanonicalizeConfig(canvas_size=128),
        tiling=TilingConfig(scales=(32, 64)),
    )
    return HierarchicalLocalizer(det, config=loc_cfg).localize_single(
        sample.image, source_image_id=sample.record.sample_id
    )


def test_unified_batch_encoding_matches_sequential_parity() -> None:
    loc = _sample_localized()
    seq_ext = HierarchicalEmbeddingExtractor(
        config=EmbeddingConfig(
            backend=EmbeddingBackend.MULTISCALE_PATCH,
            unified_batch_encoding=False,
        )
    )
    uni_ext = HierarchicalEmbeddingExtractor(
        config=EmbeddingConfig(
            backend=EmbeddingBackend.MULTISCALE_PATCH,
            unified_batch_encoding=True,
        )
    )

    seq_bundle = seq_ext.extract_object(loc)
    uni_bundle = uni_ext.extract_object(loc)

    assert np.allclose(
        seq_bundle.parent_embedding.vector,
        uni_bundle.parent_embedding.vector,
        atol=1e-5,
    )
    assert len(seq_bundle.tile_embeddings) == len(uni_bundle.tile_embeddings)
    for t_seq, t_uni in zip(seq_bundle.tile_embeddings, uni_bundle.tile_embeddings, strict=True):
        assert np.allclose(t_seq.vector, t_uni.vector, atol=1e-5)
    for nid in seq_bundle.node_embeddings:
        assert np.allclose(
            seq_bundle.node_embeddings[nid].vector,
            uni_bundle.node_embeddings[nid].vector,
            atol=1e-5,
        )


def test_export_neural_fpn_and_jepa_onnx_parity(tmp_path: Path) -> None:
    fpn = HierarchicalMaskNet(base_channels=8)
    fpn_path, fpn_manifest = export_neural_fpn_onnx(
        fpn, tmp_path / "fpn", input_size=64, verify_parity=True
    )
    assert fpn_path.is_file()
    assert fpn_manifest.max_abs_diff is not None and fpn_manifest.max_abs_diff < 1e-4

    jepa = HierarchicalJepaPredictor(
        JepaConfig(
            arch=JepaPredictorArch.TRANSFORMER,
            embedding_dim=64,
            hidden_dim=64,
            num_heads=4,
            ffn_dim=128,
            num_layers=1,
        ),
        num_archetypes=3,
    )
    jepa_path, jepa_manifest = export_jepa_onnx(jepa, tmp_path / "jepa", verify_parity=True)
    assert jepa_path.is_file()
    assert jepa_manifest.max_abs_diff is not None and jepa_manifest.max_abs_diff < 1e-4
    assert jepa_manifest.min_cosine_sim is not None and jepa_manifest.min_cosine_sim > 0.9999


def test_export_dinov2_onnx_multilayer_and_encoder_parity(tmp_path: Path) -> None:
    enc = TimmDinov2Encoder(
        Dinov2Config(
            model_name="vit_small_patch14_dinov2.lvd142m",
            input_size=112,
            feature_layers=(-2, -1),
            pretrained=False,
            device="cpu",
            init_seed=7,
        )
    )
    onnx_dir = tmp_path / "dinov2_onnx"
    onnx_path, manifest = export_dinov2_onnx(enc, onnx_dir, verify_parity=True)
    assert onnx_path.is_file()
    assert manifest.max_abs_diff is not None and manifest.max_abs_diff < 1e-3
    assert manifest.min_cosine_sim is not None and manifest.min_cosine_sim > 0.9999

    ort_enc = OnnxDenseVisualEncoder(onnx_dir, batch_size=2)
    rng = np.random.default_rng(42)
    imgs = [rng.integers(0, 256, size=(112, 112, 3), dtype=np.uint8) for _ in range(2)]
    pt_out = enc.encode_batch(imgs)
    ort_out = ort_enc.encode_batch(imgs)

    assert pt_out.global_tokens.shape == ort_out.global_tokens.shape
    assert pt_out.patch_grids.shape == ort_out.patch_grids.shape
    cos = np.sum(pt_out.global_tokens * ort_out.global_tokens, axis=-1)
    assert float(np.min(cos)) > 0.9999


def test_run_acceleration_benchmark_cpu_smoke(tmp_path: Path) -> None:
    report = run_acceleration_benchmark(
        input_size=112,
        feature_layers=(-2, -1),
        pretrained=False,
        device="cpu",
        warmup_iters=1,
        measure_iters=2,
        include_compile=False,
        include_onnx=True,
        onnx_dir=tmp_path / "onnx_prof",
        canvas_size=128,
        tile_scales=(32, 64),
    )
    labels = [r.label for r in report.rows]
    assert "pytorch_eager_3call_fp32" in labels
    assert "pytorch_unified_fp32" in labels
    assert "onnx_runtime_cpu_unified" in labels
    md = format_acceleration_markdown(report)
    assert "Pass 2 Inference Acceleration Benchmark" in md
    assert pytest.approx(1.0, abs=1e-3) == (report.rows[1].min_cosine_sim or 0.0)
