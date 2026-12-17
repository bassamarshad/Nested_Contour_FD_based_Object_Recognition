"""Tests for shape feature extraction, statistical scorers, and NominalReferenceBank."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hfor.datasets import AssemblyType, RenderConfig, generate_dataset, generate_sample
from hfor.extraction import extract_hierarchy_graph
from hfor.models import (
    NominalReferenceBank,
    ShapeFeatureConfig,
    SlotStatisticalScorer,
    extract_shape_feature_vector,
    feature_sigma_floor,
    fit_reference_bank_from_dataset,
    fit_reference_bank_from_graphs,
    load_reference_bank,
    save_reference_bank,
)


def test_extract_shape_feature_vector_dimensions_and_errors() -> None:
    """Verify default 42-D smooth vector, optional 49-D Hu mode, and empty-descriptor error."""
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=1,
        split="golden",
        render_config=RenderConfig.clean(),
    )
    extracted = extract_hierarchy_graph(sample.image, source_image_id="oct_1")
    root = extracted.get_node(extracted.root_node_id)

    vec_default = extract_shape_feature_vector(root)
    assert vec_default.shape == (42,)
    assert np.all(np.isfinite(vec_default))

    vec_hu = extract_shape_feature_vector(root, ShapeFeatureConfig(include_hu_moments=True))
    assert vec_hu.shape == (49,)
    assert np.all(np.isfinite(vec_hu))

    floors = feature_sigma_floor(49, ShapeFeatureConfig(include_hu_moments=True))
    assert floors.shape == (49,)
    assert np.allclose(floors[-7:], 1.0)

    empty_root = sample.record.expected_graph.get_node(sample.record.expected_graph.root_node_id)
    # expected_graph has empty descriptor_vector -> auto-computed cleanly.
    auto_vec = extract_shape_feature_vector(empty_root)
    assert auto_vec.shape == (42,)

    with pytest.raises(ValueError, match="selected zero features"):
        extract_shape_feature_vector(
            root,
            ShapeFeatureConfig(
                include_efd=False,
                include_persoon_fu=False,
                include_geometric_scalars=False,
                include_hu_moments=False,
            ),
        )


def test_slot_statistical_scorer_regimes_and_json_roundtrip() -> None:
    """Verify Mahalanobis, IForest, and OCSVM across normal, n=2, and zero-variance clouds."""
    rng = np.random.default_rng(7)
    dim = 12
    normal_cloud = rng.normal(0.0, 0.05, size=(16, dim))
    outlier = np.full(dim, 1.5, dtype=np.float64)
    inlier = np.zeros(dim, dtype=np.float64)

    scorer = SlotStatisticalScorer.fit(normal_cloud)
    in_res = scorer.score(inlier)
    out_res = scorer.score(outlier)

    assert out_res.mahalanobis_distance > in_res.mahalanobis_distance
    assert out_res.mahalanobis_ratio >= 1.0
    assert out_res.isolation_forest_score > in_res.isolation_forest_score
    assert out_res.ocsvm_score > in_res.ocsvm_score
    assert out_res.iforest_anomalous is True
    assert out_res.ocsvm_anomalous is True

    # Deterministic JSON parameter roundtrip produces identical scores.
    params_json = scorer.parameters.model_dump_json()
    reloaded = SlotStatisticalScorer.from_parameters(
        scorer.parameters.model_validate_json(params_json)
    )
    reloaded_out = reloaded.score(outlier)
    assert reloaded_out.mahalanobis_distance == pytest.approx(
        out_res.mahalanobis_distance, abs=1e-9
    )
    assert reloaded_out.isolation_forest_score == pytest.approx(
        out_res.isolation_forest_score, abs=1e-9
    )
    assert reloaded_out.ocsvm_score == pytest.approx(out_res.ocsvm_score, abs=1e-9)

    # Small sample (n=2) and identical zero-variance (n=3) regimes stay finite and discriminate.
    small_scorer = SlotStatisticalScorer.fit(normal_cloud[:2])
    assert (
        small_scorer.score(outlier).mahalanobis_ratio > small_scorer.score(inlier).mahalanobis_ratio
    )

    zero_var = np.ones((3, dim), dtype=np.float64)
    zv_scorer = SlotStatisticalScorer.fit(zero_var)
    zv_in = zv_scorer.score(np.ones(dim, dtype=np.float64))
    zv_out = zv_scorer.score(np.ones(dim, dtype=np.float64) + 1.2)
    assert zv_in.mahalanobis_distance == pytest.approx(0.0, abs=1e-9)
    assert zv_out.mahalanobis_ratio >= 1.0
    assert zv_out.iforest_anomalous is True
    assert zv_out.ocsvm_anomalous is True


def test_fit_reference_bank_from_dataset_and_roundtrip(tmp_path: Path) -> None:
    """Verify labeled dataset bank fitting, slot counts, and pure-JSON persistence."""
    ds_dir = tmp_path / "ds"
    generate_dataset(
        output_dir=ds_dir,
        base_seed=42,
        golden_per_archetype=2,
        nominal_per_archetype=3,
        anomalies_per_type=0,
    )
    bank = fit_reference_bank_from_dataset(ds_dir, splits=("golden", "nominal_val"))
    assert bank.list_object_classes() == (
        "circular_badge",
        "octagonal_sign",
        "rectangular_plate",
    )
    assert len(bank.get_archetype("octagonal_sign").slots) == 7
    assert len(bank.get_archetype("circular_badge").slots) == 6
    assert len(bank.get_archetype("rectangular_plate").slots) == 9
    assert bank.get_archetype("octagonal_sign").sample_count == 5

    bank_path = tmp_path / "bank" / "nominal_bank.json"
    save_reference_bank(bank, bank_path)
    loaded = load_reference_bank(bank_path)
    assert isinstance(loaded, NominalReferenceBank)
    assert loaded.list_object_classes() == bank.list_object_classes()
    assert loaded.get_archetype("rectangular_plate").slots.keys() == (
        bank.get_archetype("rectangular_plate").slots.keys()
    )


def test_fit_reference_bank_from_unlabeled_graphs() -> None:
    """Verify fitting without labeled expected_graph templates creates valid auto slots."""
    graphs = []
    for seed in range(4):
        sample = generate_sample(
            AssemblyType.CIRCULAR_BADGE,
            seed=200 + seed,
            split="nominal_val",
            render_config=RenderConfig.nominal_jitter(),
        )
        graphs.append(
            extract_hierarchy_graph(
                sample.image,
                source_image_id=sample.record.sample_id,
                object_class="custom_badge",
            )
        )

    bank = fit_reference_bank_from_graphs({"custom_badge": graphs})
    model = bank.get_archetype("custom_badge")
    assert model.sample_count == 4
    assert len(model.slots) == 6
    assert model.max_depth == 2
