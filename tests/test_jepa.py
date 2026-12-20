"""Offline CPU/GPU unit and integration tests for Phase 4 PyTorch JEPA predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from hfor.datasets import (
    AssemblyType,
    RenderConfig,
    generate_sample,
    get_archetype,
    make_default_anomaly_spec,
)
from hfor.embeddings import (
    EmbeddingBackend,
    EmbeddingConfig,
    HierarchicalEmbeddingExtractor,
    MultiScalePatchConfig,
    ObjectEmbeddingBundle,
    build_encoder,
)
from hfor.jepa import (
    HierarchicalJepaPredictor,
    JepaConfig,
    JepaPredictorArch,
    JepaPredictorRunner,
    JepaTrainConfig,
    compute_jepa_loss,
    train_jepa_predictor,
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
from hfor.schema.graph import AnomalyType, HierarchyGraph


def _make_extractor(dim: int = 192) -> tuple[EmbeddingConfig, HierarchicalEmbeddingExtractor]:
    emb_cfg = EmbeddingConfig(
        backend=EmbeddingBackend.MULTISCALE_PATCH,
        multiscale_patch=MultiScalePatchConfig(device="cpu", embedding_dim=dim),
    )
    return emb_cfg, HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)


def _localize_sample(
    assembly_type: AssemblyType,
    *,
    seed: int,
    colorway_id: str | None = None,
    anomaly_type: AnomalyType | None = None,
    mismatch_kind: str | None = None,
) -> LocalizedObjectResult:
    cfg = RenderConfig.nominal_textured(image_size=256)
    if colorway_id is not None:
        cfg = cfg.model_copy(update={"colorway_id": colorway_id, "randomize_colorway": False})

    spec = None
    if anomaly_type == AnomalyType.JEPA_CONTEXT_MISMATCH:
        spec = make_default_anomaly_spec(
            assembly_type,
            AnomalyType.JEPA_CONTEXT_MISMATCH,
            parameters={"mismatch_kind": mismatch_kind or "colorway_mismatch"},
        )

    sample = generate_sample(
        assembly_type,
        seed=seed,
        anomaly_spec=spec,
        render_config=cfg,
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
    return localizer.localize_single(sample.image, source_image_id=sample.record.sample_id)


def test_jepa_config_validates_attention_head_divisibility() -> None:
    with pytest.raises(ValidationError):
        JepaConfig(hidden_dim=100, num_heads=3)


def test_jepa_predictor_architectures_and_loss_anti_collapse() -> None:
    torch.manual_seed(7)
    for arch in (JepaPredictorArch.TRANSFORMER, JepaPredictorArch.MLP):
        cfg = JepaConfig(
            arch=arch,
            embedding_dim=64,
            hidden_dim=64,
            num_heads=4,
            num_layers=2,
            ffn_dim=128,
            device="cpu",
        )
        model = HierarchicalJepaPredictor(cfg, num_archetypes=3)
        parent = torch.randn(4, 64)
        ctx = torch.randn(4, 5, 64)
        ctx_geom = torch.randn(4, 5, 3)
        ctx_mask = torch.zeros(4, 5, dtype=torch.bool)
        ctx_mask[:, -1] = True
        tgt_geom = torch.randn(4, 3)
        arch_idx = torch.tensor([0, 1, 2, 0], dtype=torch.long)

        pred = model(parent, ctx, ctx_geom, ctx_mask, tgt_geom, arch_idx)
        assert pred.shape == (4, 64)
        norms = torch.linalg.vector_norm(pred, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

        target = torch.nn.functional.normalize(torch.randn(4, 64), dim=-1)
        t_cfg = JepaTrainConfig(device="cpu")
        loss_spread = compute_jepa_loss(pred, target, config=t_cfg)
        assert torch.isfinite(loss_spread) and float(loss_spread.item()) >= 0.0

        collapsed = target[:1].repeat(4, 1)
        loss_collapsed = compute_jepa_loss(collapsed, target, config=t_cfg)
        loss_diverse = compute_jepa_loss(target, target, config=t_cfg)
        assert float(loss_collapsed.item()) > float(loss_diverse.item())


def test_jepa_training_context_mismatch_separation_and_persistence(tmp_path: Path) -> None:
    emb_cfg, extractor = _make_extractor(dim=192)
    train_bundles: list[ObjectEmbeddingBundle] = []
    val_bundles: list[ObjectEmbeddingBundle] = []

    archetypes = (AssemblyType.OCTAGONAL_SIGN, AssemblyType.CIRCULAR_BADGE)
    seed_cursor = 100
    for atype in archetypes:
        arch = get_archetype(atype)
        for rep in range(9):
            cw_id = arch.colorways[rep % len(arch.colorways)].colorway_id
            loc = _localize_sample(atype, seed=seed_cursor, colorway_id=cw_id)
            train_bundles.append(extractor.extract_object(loc))
            seed_cursor += 1
        for rep in range(3):
            cw_id = arch.colorways[rep % len(arch.colorways)].colorway_id
            loc = _localize_sample(atype, seed=seed_cursor, colorway_id=cw_id)
            val_bundles.append(extractor.extract_object(loc))
            seed_cursor += 1

    runner, metrics = train_jepa_predictor(
        train_bundles,
        val_bundles=val_bundles,
        jepa_config=JepaConfig(embedding_dim=192, device="cpu"),
        train_config=JepaTrainConfig(epochs=100, seed=42, device="cpu"),
        embedding_config=emb_cfg,
    )
    assert metrics.train_samples == len(train_bundles)
    assert metrics.val_samples == len(val_bundles)
    assert metrics.final_train_loss < 0.8

    # Unseen nominal samples remain below threshold
    oct_nom_scores: list[float] = []
    for idx, atype in enumerate(archetypes):
        arch = get_archetype(atype)
        for c_idx, cw in enumerate(arch.colorways):
            nom_loc = _localize_sample(
                atype,
                seed=2000 + idx * 10 + c_idx,
                colorway_id=cw.colorway_id,
            )
            nom_bundle = extractor.extract_object(nom_loc)
            nom_res = runner.score_bundle(
                nom_bundle,
                canonical_crop=nom_loc.canonical_crop,
                image_size=(nom_loc.graph.image_width, nom_loc.graph.image_height),
                include_predicted_ref=True,
            )
            if atype == AssemblyType.OCTAGONAL_SIGN and cw.colorway_id == "safety_crimson":
                oct_nom_scores.append(nom_res.node_scores["upper_emblem"].jepa_residual_score)
            assert nom_res.max_jepa_score < 1.0
            assert not nom_res.is_anomalous
            assert nom_res.canonical_jepa_map is not None
            assert nom_res.canonical_jepa_map.shape == (256, 256)
            assert nom_res.image_jepa_map is not None
            assert nom_res.image_jepa_map.shape == (256, 256)

    # JEPA_CONTEXT_MISMATCH modes elevate and spike cleanly above 1.0
    for m_idx, kind in enumerate(("colorway_mismatch", "material_mismatch", "motif_swap")):
        anom_loc = _localize_sample(
            AssemblyType.OCTAGONAL_SIGN,
            seed=3000 + m_idx,
            colorway_id="safety_crimson",
            anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
            mismatch_kind=kind,
        )
        anom_bundle = extractor.extract_object(anom_loc)
        anom_res = runner.score_bundle(
            anom_bundle,
            canonical_crop=anom_loc.canonical_crop,
            image_size=(anom_loc.graph.image_width, anom_loc.graph.image_height),
            include_predicted_ref=True,
        )
        ue_score = anom_res.node_scores["upper_emblem"].jepa_residual_score
        assert ue_score > oct_nom_scores[0]
        if kind == "colorway_mismatch":
            assert anom_res.is_anomalous, f"Expected JEPA anomaly for {kind}"
            assert ue_score >= 1.0

        updated_graph = runner.attach_residuals_to_graph(anom_loc.graph, anom_res)
        reloaded_graph = HierarchyGraph.model_validate_json(updated_graph.model_dump_json())
        assert reloaded_graph == updated_graph
        emblem_node = updated_graph.get_node("upper_emblem")
        assert emblem_node.jepa_residual is not None
        assert emblem_node.jepa_residual.predicted_embedding_ref is not None
        assert emblem_node.statistical_scores is not None
        assert emblem_node.statistical_scores.jepa_residual_score == pytest.approx(ue_score)

    # Save / load weights_only=True parity
    save_dir = tmp_path / "jepa_model"
    runner.save(save_dir)
    loaded = JepaPredictorRunner.load(save_dir, device="cpu")
    test_loc = _localize_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=3050,
        colorway_id="safety_crimson",
        anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
        mismatch_kind="colorway_mismatch",
    )
    _, score_a = runner.score_object(test_loc, extractor)
    _, score_b = loaded.score_object(test_loc, extractor)
    assert score_a.max_jepa_score == pytest.approx(score_b.max_jepa_score, rel=1e-5, abs=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU parity test")
def test_jepa_cuda_training_and_scoring_parity(tmp_path: Path) -> None:
    emb_cfg, extractor = _make_extractor(dim=192)
    arch = get_archetype(AssemblyType.OCTAGONAL_SIGN)
    train_bundles = [
        extractor.extract_object(
            _localize_sample(
                AssemblyType.OCTAGONAL_SIGN,
                seed=400 + i,
                colorway_id=arch.colorways[i % len(arch.colorways)].colorway_id,
            )
        )
        for i in range(9)
    ]
    val_bundles = [
        extractor.extract_object(
            _localize_sample(
                AssemblyType.OCTAGONAL_SIGN,
                seed=450 + i,
                colorway_id=arch.colorways[i % len(arch.colorways)].colorway_id,
            )
        )
        for i in range(3)
    ]
    runner_gpu, metrics_gpu = train_jepa_predictor(
        train_bundles,
        val_bundles=val_bundles,
        jepa_config=JepaConfig(embedding_dim=192, hidden_dim=128, ffn_dim=256, device="cuda:0"),
        train_config=JepaTrainConfig(epochs=80, seed=42, device="cuda:0"),
        embedding_config=emb_cfg,
    )
    assert "cuda" in metrics_gpu.device
    assert metrics_gpu.peak_vram_mb is not None and metrics_gpu.peak_vram_mb > 0.0

    nom_loc = _localize_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=490,
        colorway_id="safety_crimson",
    )
    _, nom_gpu = runner_gpu.score_object(nom_loc, extractor)
    assert not nom_gpu.is_anomalous

    mismatch_loc = _localize_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=499,
        colorway_id="safety_crimson",
        anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
        mismatch_kind="colorway_mismatch",
    )
    _, res_gpu = runner_gpu.score_object(mismatch_loc, extractor)
    assert np.isfinite(res_gpu.max_jepa_score)
    assert res_gpu.max_jepa_score > nom_gpu.max_jepa_score
    assert res_gpu.is_anomalous

    save_dir = tmp_path / "jepa_cuda_model"
    runner_gpu.save(save_dir)
    runner_cpu = JepaPredictorRunner.load(save_dir, device="cpu")
    _, res_cpu = runner_cpu.score_object(mismatch_loc, extractor)
    assert res_gpu.max_jepa_score == pytest.approx(res_cpu.max_jepa_score, rel=1e-4, abs=1e-4)


def test_jepa_allow_empty_targets_noop_roundtrip(tmp_path: Path) -> None:
    from hfor.localization.hierarchy import (
        ResolvedTree,
        ResolvedTreeNode,
        build_hierarchy_graph,
        mask_to_contour_and_pose,
    )
    from hfor.localization.types import DetectedRegion, LocalizationBackend

    emb_cfg, extractor = _make_extractor(dim=192)
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=701,
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[8:248, 8:248] = 255
    pts, bbox, pose, area = mask_to_contour_and_pose(mask, min_area=16.0)
    root_region = DetectedRegion(
        region_id="root",
        class_label="tile",
        role="parent",
        confidence=1.0,
        bbox=bbox,
        mask=mask,
        contour_points=pts,
        pose=pose,
        slot_hint="node_root",
    )
    root_graph, _ = build_hierarchy_graph(
        ResolvedTree(
            nodes=(ResolvedTreeNode(region=root_region, area=area, parent_index=None, depth=0),)
        ),
        graph_id="root_only_graph",
        source_image_id="root_only_img",
        image_width=256,
        image_height=256,
        backend=LocalizationBackend.ORACLE,
    )
    loc = HierarchicalLocalizer(
        OracleMaskDetector.from_graph(root_graph),
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.ORACLE,
            canonicalize=CanonicalizeConfig(canvas_size=128),
            tiling=TilingConfig(scales=(32, 64)),
        ),
    ).localize_single(sample.image, source_image_id="root_only_img")
    bundle = extractor.extract_object(loc)

    # Default allow_empty_targets=False still raises ValueError
    with pytest.raises(ValueError, match="zero non-root child nodes"):
        train_jepa_predictor(
            [bundle],
            train_config=JepaTrainConfig(epochs=5, device="cpu"),
            embedding_config=emb_cfg,
        )

    # allow_empty_targets=True returns a persistable no-op runner
    noop_runner, metrics = train_jepa_predictor(
        [bundle],
        train_config=JepaTrainConfig(epochs=5, allow_empty_targets=True, device="cpu"),
        embedding_config=emb_cfg,
    )
    assert metrics.epochs == 0
    assert metrics.target_count == 0
    assert noop_runner.manifest.calibrations == {}

    save_dir = tmp_path / "noop_jepa"
    noop_runner.save(save_dir)
    loaded = JepaPredictorRunner.load(save_dir, device="cpu")
    score_res = loaded.score_bundle(bundle)
    assert score_res.max_jepa_score == 0.0
    assert not score_res.is_anomalous
