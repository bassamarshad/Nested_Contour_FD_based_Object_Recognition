"""Offline CPU/GPU tests for Phase 3 dense visual encoders and hierarchical extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from hfor.datasets import AssemblyType, GeneratedSample, RenderConfig, generate_sample
from hfor.embeddings import (
    Dinov2Config,
    EmbeddingBackend,
    EmbeddingConfig,
    HierarchicalEmbeddingExtractor,
    MultiScalePatchConfig,
    MultiScalePatchEncoder,
    NodeExtractionMode,
    TimmDinov2Encoder,
    attach_embeddings_to_graph,
    build_encoder,
)
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    LocalizedObjectResult,
    OracleMaskDetector,
    TilingConfig,
)
from hfor.schema.dataset import AnomalySpec
from hfor.schema.graph import AnomalySeverity, AnomalyType, HierarchyGraph


def _localize_sample(
    assembly_type: AssemblyType,
    *,
    seed: int,
    anomaly_type: AnomalyType | None = None,
    appearance_defect_kind: str | None = None,
    colorway_id: str | None = "safety_crimson",
) -> tuple[GeneratedSample, LocalizedObjectResult]:
    render_cfg = RenderConfig(
        image_size=256,
        background_kind="workbench_wood",
        colorway_id=colorway_id,
        randomize_colorway=False,
        distractor_count=6,
        lighting_strength=0.15,
        vignette_strength=0.10,
    )
    anomaly_spec: AnomalySpec | None = None
    if anomaly_type == AnomalyType.APPEARANCE_DEFECT:
        anomaly_spec = AnomalySpec(
            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
            target_slot_id="center_bar",
            severity=AnomalySeverity.MODERATE,
            parameters={"defect_kind": appearance_defect_kind or "stain"},
        )
    sample = generate_sample(
        assembly_type,
        seed=seed,
        anomaly_spec=anomaly_spec,
        render_config=render_cfg,
    )
    oracle = OracleMaskDetector.from_graph(sample.record.expected_graph)
    localizer = HierarchicalLocalizer(
        oracle,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.ORACLE,
            canonicalize=CanonicalizeConfig(canvas_size=256),
            tiling=TilingConfig(scales=(64, 128)),
        ),
    )
    localized = localizer.localize_single(sample.image, source_image_id=sample.record.sample_id)
    return sample, localized


def test_dinov2_encoder_shapes_determinism_and_reg4() -> None:
    cfg = Dinov2Config(
        model_name="vit_small_patch14_dinov2.lvd142m",
        input_size=224,
        pretrained=False,
        device="cpu",
        init_seed=17,
    )
    encoder = TimmDinov2Encoder(cfg)
    assert encoder.embedding_dim == 384
    assert encoder.patch_size == 14
    assert encoder.num_prefix_tokens == 1

    rng = np.random.default_rng(123)
    batch = [
        rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8),
        rng.integers(0, 255, size=(192, 240, 3), dtype=np.uint8),
    ]
    out1 = encoder.encode_batch(batch)
    out2 = encoder.encode_batch(batch)

    assert out1.global_tokens.shape == (2, 384)
    assert out1.patch_grids.shape == (2, 16, 16, 384)
    assert np.allclose(np.linalg.norm(out1.global_tokens, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(out1.patch_grids, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(out1.global_tokens, out2.global_tokens, atol=1e-6)
    assert np.allclose(out1.patch_grids, out2.patch_grids, atol=1e-6)

    # Dynamic resolution & reg4 register-token slicing
    reg4_cfg = Dinov2Config(
        model_name="vit_small_patch14_reg4_dinov2.lvd142m",
        input_size=196,
        pretrained=False,
        device="cpu",
        init_seed=17,
    )
    reg4_encoder = TimmDinov2Encoder(reg4_cfg)
    assert reg4_encoder.num_prefix_tokens == 5
    reg4_out = reg4_encoder.encode_batch(batch[:1])
    assert reg4_out.patch_grids.shape == (1, 14, 14, 384)

    with pytest.raises(ValidationError):
        Dinov2Config(input_size=225)


def test_dinov2_offline_checkpoint_guard_and_local_reload(tmp_path: Path) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        TimmDinov2Encoder(
            Dinov2Config(
                model_name="vit_small_patch14_dinov2.lvd142m",
                pretrained=True,
                local_files_only=True,
                model_dir=empty_models,
                device="cpu",
            )
        )

    src_encoder = TimmDinov2Encoder(
        Dinov2Config(
            model_name="vit_small_patch14_dinov2.lvd142m",
            input_size=224,
            pretrained=False,
            device="cpu",
            init_seed=99,
        )
    )
    ckpt_path = tmp_path / "dinov2_local.pt"
    torch.save({"state_dict": src_encoder.model.state_dict()}, ckpt_path)

    reloaded = TimmDinov2Encoder(
        Dinov2Config(
            model_name="vit_small_patch14_dinov2.lvd142m",
            input_size=224,
            pretrained=True,
            checkpoint_path=ckpt_path,
            local_files_only=True,
            device="cpu",
        )
    )
    img = np.full((224, 224, 3), 120, dtype=np.uint8)
    out_a = src_encoder.encode_batch([img])
    out_b = reloaded.encode_batch([img])
    assert np.allclose(out_a.global_tokens, out_b.global_tokens, atol=1e-6)
    assert np.allclose(out_a.patch_grids, out_b.patch_grids, atol=1e-6)


def test_multiscale_patch_encoder_defect_sensitivity() -> None:
    encoder = MultiScalePatchEncoder(MultiScalePatchConfig(device="cpu", embedding_dim=192))
    assert encoder.backend == EmbeddingBackend.MULTISCALE_PATCH
    assert encoder.embedding_dim == 192

    _, nom_loc = _localize_sample(AssemblyType.OCTAGONAL_SIGN, seed=10)
    nom_crop = nom_loc.canonical_crop.canonical_rgb
    out_nom = encoder.encode_batch([nom_crop])
    assert out_nom.global_tokens.shape == (1, 192)
    assert out_nom.patch_grids.shape == (1, 32, 32, 192)
    assert np.allclose(np.linalg.norm(out_nom.global_tokens, axis=-1), 1.0, atol=1e-5)

    for defect_kind in ("stain", "micro_scratch", "discoloration"):
        _, def_loc = _localize_sample(
            AssemblyType.OCTAGONAL_SIGN,
            seed=10,
            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
            appearance_defect_kind=defect_kind,
        )
        def_crop = def_loc.canonical_crop.canonical_rgb
        out_def = encoder.encode_batch([def_crop])
        patch_diff = float(
            np.max(np.linalg.norm(out_def.patch_grids - out_nom.patch_grids, axis=-1))
        )
        assert patch_diff > 0.05


def test_hierarchical_extractor_modes_and_graph_roundtrip() -> None:
    sample, localized = _localize_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=5,
        colorway_id=None,
    )
    gt_graph = sample.record.expected_graph

    for mode in (
        NodeExtractionMode.DENSE_MASK_POOL,
        NodeExtractionMode.FOCUSED_CROP,
        NodeExtractionMode.HYBRID,
    ):
        cfg = EmbeddingConfig(
            backend=EmbeddingBackend.MULTISCALE_PATCH,
            multiscale_patch=MultiScalePatchConfig(device="cpu", embedding_dim=128),
            node_extraction_mode=mode,
            inline_vectors=False,
        )
        extractor = HierarchicalEmbeddingExtractor(build_encoder(cfg), config=cfg)
        bundle = extractor.extract_object(localized)

        assert bundle.dim == 128
        assert len(bundle.node_embeddings) == len(gt_graph.nodes)
        assert len(bundle.tile_embeddings) == len(localized.tile_grid.tiles)
        assert bundle.parent_embedding.vector.shape == (128,)
        assert np.isfinite(bundle.dense_feature_map).all()

        graph_no_vec = attach_embeddings_to_graph(
            localized.graph,
            bundle,
            inline_vectors=False,
        )
        reloaded_no_vec = HierarchyGraph.model_validate_json(graph_no_vec.model_dump_json())
        for node in reloaded_no_vec.nodes:
            assert node.embedding_ref is not None
            assert node.embedding_ref.dim == 128
            assert node.embedding_ref.vector is None
            assert node.embedding_ref.index_key is not None

        graph_with_vec = attach_embeddings_to_graph(
            localized.graph,
            bundle,
            inline_vectors=True,
        )
        reloaded_with_vec = HierarchyGraph.model_validate_json(graph_with_vec.model_dump_json())
        for node in reloaded_with_vec.nodes:
            assert node.embedding_ref is not None
            assert node.embedding_ref.vector is not None
            assert len(node.embedding_ref.vector) == 128


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_dinov2_cuda_amp_parity() -> None:
    cpu_enc = TimmDinov2Encoder(
        Dinov2Config(
            model_name="vit_small_patch14_dinov2.lvd142m",
            input_size=224,
            pretrained=False,
            device="cpu",
            init_seed=21,
        )
    )
    gpu_enc = TimmDinov2Encoder(
        Dinov2Config(
            model_name="vit_small_patch14_dinov2.lvd142m",
            input_size=224,
            pretrained=False,
            device="cuda:0",
            use_fp16_on_cuda=True,
            init_seed=21,
        )
    )
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    out_cpu = cpu_enc.encode_batch([img])
    out_gpu = gpu_enc.encode_batch([img])
    assert np.isfinite(out_gpu.global_tokens).all()
    assert np.isfinite(out_gpu.patch_grids).all()
    cos_sim = float(np.sum(out_cpu.global_tokens[0] * out_gpu.global_tokens[0]))
    assert cos_sim > 0.99


def test_dinov2_feature_layers_and_node_patch_metadata() -> None:
    cfg = Dinov2Config(
        model_name="vit_small_patch14_dinov2.lvd142m",
        input_size=196,
        pretrained=False,
        device="cpu",
        feature_layers=(-4, -1),
        init_seed=19,
    )
    encoder = TimmDinov2Encoder(cfg)
    assert encoder.layer == "layers_-4_-1"

    rng = np.random.default_rng(31)
    img = rng.integers(0, 255, size=(196, 196, 3), dtype=np.uint8)
    out = encoder.encode_batch([img])
    assert out.global_tokens.shape == (1, 384)
    assert out.patch_grids.shape == (1, 14, 14, 384)
    assert np.allclose(np.linalg.norm(out.global_tokens, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(out.patch_grids, axis=-1), 1.0, atol=1e-5)

    with pytest.raises(ValidationError):
        Dinov2Config(feature_layers=())

    # Sub-patch node-local positions & canonical bboxes
    _, localized = _localize_sample(AssemblyType.OCTAGONAL_SIGN, seed=14)
    emb_cfg = EmbeddingConfig(
        backend=EmbeddingBackend.MULTISCALE_PATCH,
        multiscale_patch=MultiScalePatchConfig(device="cpu", embedding_dim=128),
        node_extraction_mode=NodeExtractionMode.HYBRID,
        max_node_patches=384,
    )
    extractor = HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)
    bundle = extractor.extract_object(localized)
    for node_emb in bundle.node_embeddings.values():
        assert node_emb.patch_vectors is not None
        assert node_emb.patch_positions is not None
        assert node_emb.patch_canonical_bboxes is not None
        k = node_emb.patch_vectors.shape[0]
        assert node_emb.patch_positions.shape == (k, 2)
        assert node_emb.patch_canonical_bboxes.shape == (k, 4)
        assert float(np.min(node_emb.patch_positions)) >= -1.001
        assert float(np.max(node_emb.patch_positions)) <= 1.001
        assert float(np.min(node_emb.patch_canonical_bboxes)) >= -0.01
        assert float(np.max(node_emb.patch_canonical_bboxes)) <= 256.01


def test_multiscale_patch_stress_low_contrast_sensitivity() -> None:
    encoder = MultiScalePatchEncoder(MultiScalePatchConfig(device="cpu", embedding_dim=192))
    stress_cfg = RenderConfig.cluttered_stress(image_size=256).model_copy(
        update={"colorway_id": "safety_crimson", "randomize_colorway": False}
    )
    nom_sample = generate_sample(AssemblyType.OCTAGONAL_SIGN, seed=22, render_config=stress_cfg)
    nom_loc = HierarchicalLocalizer(
        OracleMaskDetector.from_graph(nom_sample.record.expected_graph),
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.ORACLE,
            canonicalize=CanonicalizeConfig(canvas_size=256),
            tiling=TilingConfig(scales=(64,)),
        ),
    ).localize_single(nom_sample.image, source_image_id="stress_nom")
    out_nom = encoder.encode_batch([nom_loc.canonical_crop.canonical_rgb])

    for kind in ("stain", "micro_scratch", "discoloration"):
        spec = AnomalySpec(
            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
            target_slot_id="center_bar",
            severity=AnomalySeverity.MODERATE,
            parameters={"defect_kind": kind},
        )
        def_sample = generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            seed=22,
            anomaly_spec=spec,
            render_config=stress_cfg,
        )
        def_loc = HierarchicalLocalizer(
            OracleMaskDetector.from_graph(def_sample.record.expected_graph),
            config=LocalizationPipelineConfig(
                backend=LocalizationBackend.ORACLE,
                canonicalize=CanonicalizeConfig(canvas_size=256),
                tiling=TilingConfig(scales=(64,)),
            ),
        ).localize_single(def_sample.image, source_image_id=f"stress_{kind}")
        out_def = encoder.encode_batch([def_loc.canonical_crop.canonical_rgb])
        peak_diff = float(
            np.max(np.linalg.norm(out_def.patch_grids - out_nom.patch_grids, axis=-1))
        )
        assert peak_diff > 0.04
