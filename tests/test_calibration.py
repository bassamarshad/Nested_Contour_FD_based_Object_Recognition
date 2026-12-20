"""Offline CPU tests for adaptive per-category operating-point calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hfor.anomaly import (
    CategoryOperatingThreshold,
    FusedAnomalyScorer,
    FusedScorerConfig,
    NodeFusedScore,
    ObjectFusedAnomalyResult,
    OperatingCalibrationConfig,
    Pass2AnomalyPipeline,
    calibrate_operating_thresholds,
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


def _dummy_fused_result(
    object_class: str,
    max_memory: float,
    max_fused: float,
    child_mem: float | None = None,
) -> ObjectFusedAnomalyResult:
    sample = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=1,
        sample_id=f"cal_{object_class}",
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    graph = sample.record.expected_graph.model_copy(update={"object_class": object_class})
    node_scores: dict[str, NodeFusedScore] = {
        graph.root_node_id: NodeFusedScore(
            node_id=graph.root_node_id,
            memory_bank_score=max_memory,
            jepa_residual_score=0.0,
            structural_delta_score=0.0,
            fused_anomaly_score=max_fused,
            is_anomalous=False,
        )
    }
    if child_mem is not None and len(graph.nodes) > 1:
        child_id = graph.nodes[1].node_id
        node_scores[child_id] = NodeFusedScore(
            node_id=child_id,
            memory_bank_score=child_mem,
            jepa_residual_score=0.0,
            structural_delta_score=0.0,
            fused_anomaly_score=child_mem * 0.4,
            is_anomalous=False,
        )
    return ObjectFusedAnomalyResult(
        graph=graph,
        node_scores=node_scores,
        missing_slots=(),
        max_fused_score=max_fused,
        max_memory_score=max_memory,
        max_jepa_score=0.0,
        max_structural_score=0.0,
        is_anomalous=False,
        primary_anomaly_type=None,
    )


def test_calibrate_operating_thresholds_clamps_and_groups_by_category() -> None:
    results = [
        _dummy_fused_result("metal_nut", 0.55, 0.22),
        _dummy_fused_result("metal_nut", 0.60, 0.24),
        _dummy_fused_result("metal_nut", 0.65, 0.26),
        _dummy_fused_result("metal_nut", 0.70, 0.28),
        _dummy_fused_result("bottle", 1.80, 0.72, child_mem=1.40),
        _dummy_fused_result("bottle", 1.90, 0.76, child_mem=1.50),
        _dummy_fused_result("tiny", 0.50, 0.20),
    ]
    base = FusedScorerConfig()
    calibrated = calibrate_operating_thresholds(
        results,
        base_config=base,
        cal_config=OperatingCalibrationConfig(target_fpr=0.05, margin=1.08, min_samples=2),
    )

    assert "metal_nut" in calibrated
    assert "bottle" in calibrated
    assert "tiny" not in calibrated  # below min_samples=2

    nut_thr = calibrated["metal_nut"]
    assert 0.45 <= nut_thr.mem_trigger < base.mem_trigger
    assert nut_thr.calibration_sample_count == 4
    assert np.isclose(nut_thr.nominal_max, 0.70)
    assert nut_thr.slot_mem_trigger == base.slot_mem_trigger

    bottle_thr = calibrated["bottle"]
    assert bottle_thr.mem_trigger == base.mem_trigger  # clamped to default upper
    assert bottle_thr.slot_mem_trigger == base.slot_mem_trigger


def test_fused_scorer_config_resolve_thresholds_per_category() -> None:
    cfg = FusedScorerConfig(
        mem_trigger=1.25,
        slot_mem_trigger=1.08,
        fused_threshold=1.0,
        per_category_thresholds={
            "metal_nut": CategoryOperatingThreshold(
                mem_trigger=0.72,
                slot_mem_trigger=0.80,
                fused_threshold=0.65,
                target_fpr=0.05,
                calibration_sample_count=5,
                nominal_p99=0.66,
                nominal_max=0.67,
            )
        },
    )
    assert cfg.resolve_thresholds("metal_nut") == (0.65, 0.72, 0.80)
    assert cfg.resolve_thresholds("unknown") == (1.0, 1.25, 1.08)


def test_pipeline_calibrate_from_localized_persists_thresholds(tmp_path: Path) -> None:
    loc_cfg = LocalizationPipelineConfig(
        canonicalize=CanonicalizeConfig(canvas_size=128),
        tiling=TilingConfig(scales=(32, 64)),
    )
    train_locs = []
    val_locs = []
    for i in range(4):
        sample = generate_sample(
            AssemblyType.CIRCULAR_BADGE,
            seed=100 + i,
            sample_id=f"tr_{i}",
            render_config=RenderConfig.nominal_textured(image_size=256),
        )
        det = OracleMaskDetector.from_graph(sample.record.expected_graph)
        loc = HierarchicalLocalizer(det, config=loc_cfg).localize_single(
            sample.image, source_image_id=sample.record.sample_id
        )
        if i < 2:
            train_locs.append(loc)
        else:
            val_locs.append(loc)

    pipe, _ = Pass2AnomalyPipeline.fit_from_localized(
        train_locs,
        val_localized=val_locs,
        embedding_config=EmbeddingConfig(),
        jepa_train_config=JepaTrainConfig(epochs=5, device="cpu"),
        calibrate_thresholds=True,
    )
    assert "circular_badge" in pipe.fused_scorer.config.per_category_thresholds

    bundle_dir = tmp_path / "cal_pipeline"
    pipe.save(bundle_dir)
    reloaded = Pass2AnomalyPipeline.load(bundle_dir, device="cpu")
    assert (
        reloaded.fused_scorer.config.per_category_thresholds["circular_badge"]
        == pipe.fused_scorer.config.per_category_thresholds["circular_badge"]
    )
    # Smoke-check scorer resolution via FusedAnomalyScorer
    scorer = FusedAnomalyScorer(config=reloaded.fused_scorer.config)
    assert scorer.config.resolve_thresholds("circular_badge")[1] <= 1.25


def test_split_golden_for_calibration_is_disjoint_and_safe() -> None:
    from hfor.benchmark.runner import _split_golden_for_calibration

    loc_cfg = LocalizationPipelineConfig(
        canonicalize=CanonicalizeConfig(canvas_size=128),
        tiling=TilingConfig(scales=(32, 64)),
    )
    items = []
    for i in range(8):
        sample = generate_sample(
            AssemblyType.CIRCULAR_BADGE,
            seed=200 + i,
            sample_id=f"g_{i}",
            render_config=RenderConfig.nominal_textured(image_size=256),
        )
        det = OracleMaskDetector.from_graph(sample.record.expected_graph)
        items.append(
            HierarchicalLocalizer(det, config=loc_cfg).localize_single(
                sample.image, source_image_id=sample.record.sample_id
            )
        )

    fit_part, cal_part = _split_golden_for_calibration(items, min_per_category=6)
    assert len(fit_part) == 6
    assert len(cal_part) == 2
    assert {x.graph.source_image_id for x in fit_part}.isdisjoint(
        {x.graph.source_image_id for x in cal_part}
    )

    # Small golden split (< min_per_category) falls back cleanly without carving holdout
    fit_small, cal_small = _split_golden_for_calibration(items[:3], min_per_category=6)
    assert len(fit_small) == 3
    assert len(cal_small) == 0
