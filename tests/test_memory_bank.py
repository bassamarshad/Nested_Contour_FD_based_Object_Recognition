"""Offline CPU/GPU tests for Phase 3 FAISS nominal memory bank & S_mem scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from hfor.cli import app
from hfor.datasets import (
    AssemblyType,
    GeneratedSample,
    RenderConfig,
    generate_dataset,
    generate_sample,
)
from hfor.embeddings import (
    EmbeddingBackend,
    EmbeddingConfig,
    HierarchicalEmbeddingExtractor,
    MultiScalePatchConfig,
    NodeEmbedding,
    build_encoder,
)
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    LocalizedObjectResult,
    NeuralFpnConfig,
    NeuralFpnDetector,
    NeuralFpnTrainConfig,
    OracleMaskDetector,
    TilingConfig,
    save_checkpoint,
    train_neural_localizer,
)
from hfor.memory_bank import (
    DistanceMetric,
    FaissNominalMemoryBank,
    FaissVectorIndex,
    MemoryBankConfig,
    SlotPrototypeMeta,
    match_nodes_to_slots,
    select_coreset_indices,
)
from hfor.schema.dataset import AnomalySpec
from hfor.schema.graph import (
    AnomalySeverity,
    AnomalyType,
    EmbeddingRef,
    HierarchyGraph,
    Point2D,
    StatisticalScores,
)

runner = CliRunner()


def _make_extractor(dim: int = 192) -> tuple[EmbeddingConfig, HierarchicalEmbeddingExtractor]:
    emb_cfg = EmbeddingConfig(
        backend=EmbeddingBackend.MULTISCALE_PATCH,
        multiscale_patch=MultiScalePatchConfig(device="cpu", embedding_dim=dim),
    )
    return emb_cfg, HierarchicalEmbeddingExtractor(build_encoder(emb_cfg), config=emb_cfg)


def _localize_oracle(
    assembly_type: AssemblyType,
    *,
    seed: int,
    anomaly_type: AnomalyType | None = None,
    appearance_defect_kind: str | None = None,
    jepa_mismatch_kind: str | None = None,
    render_config: RenderConfig | None = None,
) -> tuple[GeneratedSample, LocalizedObjectResult]:
    cfg = render_config or RenderConfig.nominal_textured(image_size=256)
    anomaly_spec: AnomalySpec | None = None
    if anomaly_type == AnomalyType.APPEARANCE_DEFECT:
        anomaly_spec = AnomalySpec(
            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
            target_slot_id="center_bar",
            severity=AnomalySeverity.MODERATE,
            parameters={"defect_kind": appearance_defect_kind or "stain"},
        )
    elif anomaly_type == AnomalyType.JEPA_CONTEXT_MISMATCH:
        anomaly_spec = AnomalySpec(
            anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
            target_slot_id="upper_emblem",
            severity=AnomalySeverity.MODERATE,
            parameters={"mismatch_kind": jepa_mismatch_kind or "colorway_mismatch"},
        )
    sample = generate_sample(
        assembly_type,
        seed=seed,
        anomaly_spec=anomaly_spec,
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
    localized = localizer.localize_single(sample.image, source_image_id=sample.record.sample_id)
    return sample, localized


def test_coreset_selection_determinism_and_cluster_coverage() -> None:
    rng = np.random.default_rng(7)
    clusters = [
        rng.normal(loc=(0.0, 0.0, 0.0, 0.0), scale=0.05, size=(20, 4)),
        rng.normal(loc=(5.0, 0.0, 0.0, 0.0), scale=0.05, size=(20, 4)),
        rng.normal(loc=(0.0, 5.0, 0.0, 0.0), scale=0.05, size=(20, 4)),
    ]
    vecs = np.vstack(clusters).astype(np.float32)
    idx_a = select_coreset_indices(vecs, ratio=0.15, seed=42)
    idx_b = select_coreset_indices(vecs, ratio=0.15, seed=42)
    assert np.array_equal(idx_a, idx_b)
    assert len(idx_a) == 9
    # Every distant cluster must be represented
    assert np.any(idx_a < 20)
    assert np.any((idx_a >= 20) & (idx_a < 40))
    assert np.any(idx_a >= 40)

    capped = select_coreset_indices(vecs, ratio=1.0, max_vectors=5, seed=42)
    assert len(capped) == 5


def test_geometric_slot_matcher_with_and_without_slot_ids() -> None:
    slot_metas = {
        "root": SlotPrototypeMeta(
            slot_id="root",
            depth=0,
            class_label="sign_body",
            mean_relative_center=Point2D(x=0.0, y=0.0),
            sample_count=3,
        ),
        "upper_emblem": SlotPrototypeMeta(
            slot_id="upper_emblem",
            depth=2,
            class_label="triangle_emblem",
            mean_relative_center=Point2D(x=0.0, y=-0.30),
            sample_count=3,
        ),
        "lower_emblem": SlotPrototypeMeta(
            slot_id="lower_emblem",
            depth=2,
            class_label="diamond_emblem",
            mean_relative_center=Point2D(x=0.0, y=0.30),
            sample_count=3,
        ),
    }

    def _make_node(
        node_id: str,
        slot_id: str | None,
        label: str,
        depth: int,
        x: float,
        y: float,
    ) -> NodeEmbedding:
        vec = np.ones(8, dtype=np.float32)
        return NodeEmbedding(
            node_id=node_id,
            slot_id=slot_id,
            class_label=label,
            depth=depth,
            relative_center=Point2D(x=x, y=y),
            vector=vec,
            embedding_ref=EmbeddingRef(model_name="test", dim=8),
        )

    # Neural-like nodes with slot_id=None plus an out-of-tolerance extra node
    nodes = [
        _make_node("n0", None, "sign_body", 0, 0.0, 0.0),
        _make_node("n1", None, "triangle_emblem", 2, 0.02, -0.28),
        _make_node("n2", None, "diamond_emblem", 2, -0.01, 0.31),
        _make_node("n_extra", None, "extra_emblem", 2, 0.85, 0.85),
    ]
    matched = match_nodes_to_slots(nodes, slot_metas, geometry_tolerance=0.45)
    assert matched["n0"] == "root"
    assert matched["n1"] == "upper_emblem"
    assert matched["n2"] == "lower_emblem"
    assert matched["n_extra"] is None

    # Explicit slot_id matching
    explicit_nodes = [_make_node("x1", "lower_emblem", "diamond_emblem", 2, 0.0, -0.3)]
    explicit = match_nodes_to_slots(explicit_nodes, slot_metas)
    assert explicit["x1"] == "lower_emblem"


def test_faiss_vector_index_l2_cosine_loo_and_persistence(tmp_path: Path) -> None:
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    pos = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], dtype=np.float32)
    keys = ("k0", "k1", "k2")
    sids = ("s0", "s1", "s2")

    for metric in (DistanceMetric.L2, DistanceMetric.COSINE):
        idx = FaissVectorIndex(
            dim=4,
            metric=metric,
            spatial_pos_weight=0.5,
            vectors=vecs,
            positions=pos,
            keys=keys,
            sample_ids=sids,
        )
        # LOO excluding s0 must return k1/k2 rather than k0
        dists, matched_keys = idx.search(
            vecs[:1],
            k=1,
            query_positions=pos[:1],
            exclude_sample_ids=["s0"],
        )
        assert dists.shape == (1,)
        assert dists[0] > 0.5
        assert matched_keys[0][0] != "k0"

        # Spatial radius filtering prefers nearby position
        idx_dir = tmp_path / f"idx_{metric.value}"
        idx.save(idx_dir, "test")
        reloaded = FaissVectorIndex.load(idx_dir, "test")
        dists_r, keys_r = reloaded.search(
            vecs[:1],
            k=1,
            query_positions=pos[:1],
            spatial_radius=0.2,
        )
        assert dists_r[0] < 1e-5
        assert keys_r[0] == ("k0",)


def test_memory_bank_nominal_vs_appearance_and_jepa_anomalies(tmp_path: Path) -> None:
    emb_cfg, extractor = _make_extractor(dim=192)

    # Fit on nominal textured samples covering all 3 colorways per archetype
    colorways_by_type = {
        AssemblyType.OCTAGONAL_SIGN: ("safety_crimson", "industrial_cobalt", "hazard_amber"),
        AssemblyType.CIRCULAR_BADGE: ("cobalt_silver", "emerald_cream", "slate_gold"),
    }
    train_bundles = []
    for archetype, cws in colorways_by_type.items():
        for seed in range(9):
            cw_cfg = RenderConfig(
                image_size=256,
                background_kind="workbench_wood",
                colorway_id=cws[seed % len(cws)],
                randomize_colorway=False,
                distractor_count=8,
                lighting_strength=0.25,
                vignette_strength=0.18,
                blur_sigma=0.30,
                noise_std=2.0,
                max_shift_px=10.0,
                max_rotation_deg=15.0,
                scale_range=(0.92, 1.06),
            )
            _, loc = _localize_oracle(archetype, seed=seed, render_config=cw_cfg)
            train_bundles.append(extractor.extract_object(loc))

    bank = FaissNominalMemoryBank.fit(
        train_bundles,
        embedding_config=emb_cfg,
        config=MemoryBankConfig(metric=DistanceMetric.L2, k_neighbors=1, spatial_pos_weight=0.4),
        canvas_size=256,
        tile_scales=(64, 128),
    )
    assert set(bank.object_classes) == {"octagonal_sign", "circular_badge"}

    # Evaluate held-out nominal samples vs APPEARANCE_DEFECT and JEPA_CONTEXT_MISMATCH
    nominal_scores: list[float] = []
    nominal_bar_scores: list[float] = []
    for idx, eval_seed in enumerate((101, 102, 103)):
        eval_cfg = RenderConfig(
            image_size=256,
            background_kind="workbench_wood",
            colorway_id=colorways_by_type[AssemblyType.OCTAGONAL_SIGN][idx],
            randomize_colorway=False,
            distractor_count=8,
            lighting_strength=0.25,
            vignette_strength=0.18,
            blur_sigma=0.30,
            noise_std=2.0,
            max_shift_px=10.0,
            max_rotation_deg=15.0,
            scale_range=(0.92, 1.06),
        )
        sample_nom, loc_nom = _localize_oracle(
            AssemblyType.OCTAGONAL_SIGN, seed=eval_seed, render_config=eval_cfg
        )
        _, res_nom = bank.score_object(loc_nom, extractor)
        nominal_scores.append(res_nom.max_node_score)
        bar_nom = next(
            n for n in sample_nom.record.expected_graph.nodes if n.slot_id == "center_bar"
        )
        nominal_bar_scores.append(res_nom.node_scores[bar_nom.node_id].memory_bank_score)
        assert res_nom.canonical_score_map is not None
        assert res_nom.image_score_map is not None
        assert res_nom.canonical_score_map.shape == (256, 256)
        assert res_nom.image_score_map.shape == (256, 256)

    defect_scores: list[float] = []
    for defect_kind in ("stain", "micro_scratch", "discoloration"):
        def_cfg = RenderConfig(
            image_size=256,
            background_kind="workbench_wood",
            colorway_id="safety_crimson",
            randomize_colorway=False,
            distractor_count=8,
            lighting_strength=0.25,
            vignette_strength=0.18,
            blur_sigma=0.30,
            noise_std=2.0,
            max_shift_px=10.0,
            max_rotation_deg=15.0,
            scale_range=(0.92, 1.06),
        )
        sample_def, loc_def = _localize_oracle(
            AssemblyType.OCTAGONAL_SIGN,
            seed=101,
            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
            appearance_defect_kind=defect_kind,
            render_config=def_cfg,
        )
        bundle_def, res_def = bank.score_object(loc_def, extractor)
        defect_scores.append(res_def.max_node_score)

        # Verify target defective node (center_bar) elevates over its matching nominal baseline
        gt_graph = sample_def.record.expected_graph
        target_node = next(n for n in gt_graph.nodes if n.slot_id == "center_bar")
        assert res_def.node_scores[target_node.node_id].memory_bank_score > nominal_bar_scores[0]
        if defect_kind in ("stain", "discoloration"):
            assert res_def.node_scores[target_node.node_id].is_anomalous

        # Verify canonical heatmap peaks near center_bar inside parent mask
        s_map = res_def.canonical_score_map
        assert s_map is not None
        bar_mask = loc_def.canonical_crop.canonical_child_masks[target_node.node_id] > 0
        assert float(np.max(s_map[bar_mask])) > float(np.mean(s_map))

        # Verify graph attachment preserves existing StatisticalScores fields
        pre_scored = gt_graph.model_copy(
            update={
                "nodes": tuple(
                    n.model_copy(
                        update={
                            "statistical_scores": StatisticalScores(structural_delta_score=0.12)
                        }
                    )
                    if n.node_id == target_node.node_id
                    else n
                    for n in gt_graph.nodes
                )
            }
        )
        attached = bank.attach_scores_to_graph(pre_scored, res_def, bundle=bundle_def)
        reloaded_graph = HierarchyGraph.model_validate_json(attached.model_dump_json())
        attached_target = reloaded_graph.get_node(target_node.node_id)
        assert attached_target.statistical_scores is not None
        assert attached_target.statistical_scores.structural_delta_score == 0.12
        assert attached_target.statistical_scores.memory_bank_score is not None
        assert attached_target.embedding_ref is not None

    assert min(defect_scores) > nominal_bar_scores[0]

    # JEPA context mismatch (motif_swap / colorway_mismatch) also elevates target node S_mem
    for mismatch_kind in ("colorway_mismatch", "motif_swap"):
        ctx_cfg = RenderConfig(
            image_size=256,
            background_kind="workbench_wood",
            colorway_id="safety_crimson",
            randomize_colorway=False,
            distractor_count=8,
            lighting_strength=0.25,
            vignette_strength=0.18,
            blur_sigma=0.30,
            noise_std=2.0,
            max_shift_px=10.0,
            max_rotation_deg=15.0,
            scale_range=(0.92, 1.06),
        )
        sample_ctx, loc_ctx = _localize_oracle(
            AssemblyType.OCTAGONAL_SIGN,
            seed=101,
            anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
            jepa_mismatch_kind=mismatch_kind,
            render_config=ctx_cfg,
        )
        _, res_ctx = bank.score_object(loc_ctx, extractor)
        emblem_node = next(
            n for n in sample_ctx.record.expected_graph.nodes if n.slot_id == "upper_emblem"
        )
        assert res_ctx.node_scores[emblem_node.node_id].memory_bank_score > 0.5
        assert res_ctx.max_node_score > min(nominal_scores)

    # Save and reload parity
    bank_dir = tmp_path / "saved_bank"
    bank.save(bank_dir)
    loaded_bank = FaissNominalMemoryBank.load(bank_dir)
    _, loc_check = _localize_oracle(AssemblyType.CIRCULAR_BADGE, seed=105)
    _, score_a = bank.score_object(loc_check, extractor)
    _, score_b = loaded_bank.score_object(loc_check, extractor)
    assert abs(score_a.max_node_score - score_b.max_node_score) < 1e-5
    assert abs(score_a.max_tile_score - score_b.max_tile_score) < 1e-5


def test_neural_fpn_integration_without_slot_ids() -> None:
    render_cfg = RenderConfig.nominal_textured(image_size=256)
    samples = [
        generate_sample(AssemblyType.RECTANGULAR_PLATE, seed=s, render_config=render_cfg)
        for s in range(4)
    ]
    model, _ = train_neural_localizer(
        samples,
        config=NeuralFpnTrainConfig(
            epochs=16,
            batch_size=2,
            learning_rate=5e-3,
            input_size=128,
            base_channels=16,
            device="cpu",
        ),
    )
    detector = NeuralFpnDetector(
        model=model,
        config=NeuralFpnConfig(
            input_size=128,
            base_channels=16,
            min_parent_area=100.0,
            min_child_area=12.0,
            device="cpu",
        ),
    )
    localizer = HierarchicalLocalizer(
        detector,
        config=LocalizationPipelineConfig(
            backend=LocalizationBackend.NEURAL_FPN,
            canonicalize=CanonicalizeConfig(canvas_size=256),
            tiling=TilingConfig(scales=(64, 128)),
        ),
    )
    emb_cfg, extractor = _make_extractor(dim=128)
    bundles = [
        extractor.extract_object(
            localizer.localize_single(sample.image, source_image_id=sample.record.sample_id)
        )
        for sample in samples
    ]
    # All neural nodes have slot_id=None; bank must cluster & score cleanly
    assert all(n.slot_id is None for n in bundles[0].node_embeddings.values())
    bank = FaissNominalMemoryBank.fit(
        bundles,
        embedding_config=emb_cfg,
        config=MemoryBankConfig(k_neighbors=2),
        canvas_size=256,
        tile_scales=(64, 128),
    )
    eval_sample = generate_sample(AssemblyType.RECTANGULAR_PLATE, seed=99, render_config=render_cfg)
    eval_loc = localizer.localize_single(eval_sample.image, source_image_id="eval_99")
    _, eval_score = bank.score_object(eval_loc, extractor)
    assert np.isfinite(eval_score.max_node_score)
    assert eval_score.canonical_score_map is not None


def test_cli_bank_build_and_score_commands(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate_dataset(
        output_dir=ds_dir,
        base_seed=21,
        golden_per_archetype=1,
        nominal_per_archetype=1,
        anomalies_per_type=0,
        include_pass1_anomalies=False,
        include_pass2_anomalies=False,
        golden_config=RenderConfig.nominal_textured(image_size=256),
        nominal_config=RenderConfig.nominal_textured(image_size=256),
    )

    # Train quick neural FPN checkpoint for end-to-end CLI bank build + score
    fpn_samples = [
        generate_sample(
            atype,
            seed=30 + i,
            render_config=RenderConfig.nominal_textured(image_size=256),
        )
        for i, atype in enumerate(
            (
                AssemblyType.OCTAGONAL_SIGN,
                AssemblyType.CIRCULAR_BADGE,
                AssemblyType.RECTANGULAR_PLATE,
            )
        )
    ]
    model, _ = train_neural_localizer(
        fpn_samples,
        config=NeuralFpnTrainConfig(
            epochs=14,
            batch_size=3,
            learning_rate=5e-3,
            input_size=128,
            base_channels=16,
            device="cpu",
        ),
    )
    fpn_ckpt = tmp_path / "fpn.pt"
    save_checkpoint(
        model,
        fpn_ckpt,
        config=NeuralFpnConfig(
            input_size=128,
            base_channels=16,
            min_parent_area=100.0,
            min_child_area=12.0,
            device="cpu",
        ),
    )

    bank_dir = tmp_path / "bank"
    build_res = runner.invoke(
        app,
        [
            "bank",
            "build",
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(bank_dir),
            "--backend",
            "neural_fpn",
            "--fpn-weights",
            str(fpn_ckpt),
            "--canvas-size",
            "128",
            "--tile-scales",
            "32,64",
            "--device",
            "cpu",
        ],
    )
    assert build_res.exit_code == 0, build_res.output
    build_payload = json.loads(build_res.stdout)
    assert build_payload["bundle_count"] == 6
    assert (bank_dir / "bank_manifest.json").is_file()

    # Score using oracle backend as well to verify --graph flow
    oracle_bank_dir = tmp_path / "oracle_bank"
    oracle_build = runner.invoke(
        app,
        [
            "bank",
            "build",
            "--dataset-dir",
            str(ds_dir),
            "--output-dir",
            str(oracle_bank_dir),
            "--backend",
            "oracle",
            "--canvas-size",
            "128",
            "--tile-scales",
            "32,64",
            "--device",
            "cpu",
        ],
    )
    assert oracle_build.exit_code == 0, oracle_build.output

    first_img = sorted((ds_dir / "images").glob("*.png"))[0]
    first_graph = ds_dir / "graphs" / f"{first_img.stem}.json"
    out_dir = tmp_path / "score_out"
    score_res = runner.invoke(
        app,
        [
            "bank",
            "score",
            "--bank-dir",
            str(oracle_bank_dir),
            "--image",
            str(first_img),
            "--backend",
            "oracle",
            "--graph",
            str(first_graph),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ],
    )
    assert score_res.exit_code == 0, score_res.output
    score_payload = json.loads(score_res.stdout)
    assert score_payload["object_count"] == 1
    assert (out_dir / "score_summary.json").is_file()

    # Missing graph for oracle must exit non-zero cleanly
    err_res = runner.invoke(
        app,
        [
            "bank",
            "score",
            "--bank-dir",
            str(oracle_bank_dir),
            "--image",
            str(first_img),
            "--backend",
            "oracle",
        ],
    )
    assert err_res.exit_code != 0


def test_spatial_slot_patch_bank_roundtrip_and_peak_localization(tmp_path: Path) -> None:
    emb_cfg, extractor = _make_extractor(dim=192)
    render_cfg = RenderConfig.nominal_textured(image_size=256).model_copy(
        update={"colorway_id": "safety_crimson", "randomize_colorway": False}
    )
    train_bundles = []
    for seed in range(6):
        _, loc = _localize_oracle(
            AssemblyType.OCTAGONAL_SIGN, seed=300 + seed, render_config=render_cfg
        )
        train_bundles.append(extractor.extract_object(loc))

    bank_cfg = MemoryBankConfig(
        metric=DistanceMetric.L2,
        k_neighbors=1,
        slot_patch_top_k=2,
        slot_patch_spatial_weight=0.45,
        slot_patch_spatial_radius=0.45,
        use_mad_slot_patch_calibration=True,
    )
    bank = FaissNominalMemoryBank.fit(
        train_bundles,
        embedding_config=emb_cfg,
        config=bank_cfg,
        canvas_size=256,
        tile_scales=(64, 128),
    )
    bank_dir = tmp_path / "spatial_bank"
    bank.save(bank_dir)
    reloaded = FaissNominalMemoryBank.load(bank_dir)

    def_sample, def_loc = _localize_oracle(
        AssemblyType.OCTAGONAL_SIGN,
        seed=350,
        anomaly_type=AnomalyType.APPEARANCE_DEFECT,
        appearance_defect_kind="stain",
        render_config=render_cfg,
    )
    _, score_a = bank.score_object(def_loc, extractor)
    _, score_b = reloaded.score_object(def_loc, extractor)
    assert score_a.max_node_score == pytest.approx(score_b.max_node_score, abs=1e-4)
    assert score_a.canonical_score_map is not None
    assert score_a.image_score_map is not None
    # Verify spatial image score map peak falls inside or near the injected stain bbox
    py, px = np.unravel_index(
        int(np.argmax(score_a.image_score_map)), score_a.image_score_map.shape
    )
    gt_box = def_sample.record.anomaly_regions[0]
    margin = 18.0
    assert gt_box.x_min - margin <= float(px) <= gt_box.x_max + margin
    assert gt_box.y_min - margin <= float(py) <= gt_box.y_max + margin
