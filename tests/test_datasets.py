"""Unit and OpenCV RETR_TREE topology tests for synthetic datasets."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from hfor.cli import _compute_max_tree_depth
from hfor.datasets import (
    PASS1_ANOMALY_TYPES,
    AssemblyType,
    RenderConfig,
    ShapeDefectKind,
    apply_shape_defect,
    build_local_polygon,
    generate_dataset,
    generate_sample,
    get_archetype,
    iter_dataset,
    list_archetypes,
    load_image_file,
    load_manifest,
    load_sample,
    make_default_anomaly_spec,
)
from hfor.schema import AnomalySpec, AnomalyType

EXPECTED_NODE_COUNTS: dict[AssemblyType, int] = {
    AssemblyType.OCTAGONAL_SIGN: 7,
    AssemblyType.CIRCULAR_BADGE: 6,
    AssemblyType.RECTANGULAR_PLATE: 9,
}


@pytest.mark.parametrize("assembly_type", list_archetypes())
def test_golden_archetypes_preserve_exact_retr_tree_hierarchy(
    assembly_type: AssemblyType,
) -> None:
    """Verify clean golden samples yield exact contour count and depth 2 under RETR_TREE."""
    sample = generate_sample(assembly_type, seed=10, render_config=RenderConfig.clean())
    expected_nodes = EXPECTED_NODE_COUNTS[assembly_type]
    assert len(sample.record.expected_graph.nodes) == expected_nodes
    assert sample.record.expected_graph.max_depth == 2
    assert sample.record.is_anomalous is False
    assert sample.image.shape == (512, 512)
    assert sample.image.dtype == np.uint8

    _, binary = cv2.threshold(sample.image, 127, 255, cv2.THRESH_BINARY)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    assert len(contours) == expected_nodes
    assert _compute_max_tree_depth(hierarchy, len(contours)) == 2


def test_generator_determinism_and_seed_variation() -> None:
    """Verify identical seeds reproduce byte-identical pixels and distinct seeds vary."""
    cfg = RenderConfig.nominal_jitter()
    s1 = generate_sample(
        AssemblyType.OCTAGONAL_SIGN, seed=77, split="nominal_val", render_config=cfg
    )
    s2 = generate_sample(
        AssemblyType.OCTAGONAL_SIGN, seed=77, split="nominal_val", render_config=cfg
    )
    s3 = generate_sample(
        AssemblyType.OCTAGONAL_SIGN, seed=78, split="nominal_val", render_config=cfg
    )

    assert np.array_equal(s1.image, s2.image)
    assert s1.record == s2.record
    assert not np.array_equal(s1.image, s3.image)


@pytest.mark.parametrize("assembly_type", list_archetypes())
def test_relative_geometry_is_invariant_to_global_pose(
    assembly_type: AssemblyType,
) -> None:
    """Verify RelativeGeometry stays invariant under global shift, rotation, and scale."""
    clean = generate_sample(
        assembly_type,
        seed=1,
        render_config=RenderConfig.clean(),
    )
    perturbed = generate_sample(
        assembly_type,
        seed=99,
        render_config=RenderConfig(
            max_shift_px=15.0,
            max_rotation_deg=45.0,
            scale_range=(0.82, 1.12),
        ),
    )

    clean_nodes = {n.node_id: n for n in clean.record.expected_graph.nodes}
    pert_nodes = {n.node_id: n for n in perturbed.record.expected_graph.nodes}
    assert set(clean_nodes) == set(pert_nodes)

    for node_id, c_node in clean_nodes.items():
        p_node = pert_nodes[node_id]
        assert p_node.relative_geometry.offset.x == pytest.approx(
            c_node.relative_geometry.offset.x, abs=1e-5
        )
        assert p_node.relative_geometry.offset.y == pytest.approx(
            c_node.relative_geometry.offset.y, abs=1e-5
        )
        assert p_node.relative_geometry.scale_ratio == pytest.approx(
            c_node.relative_geometry.scale_ratio, abs=1e-5
        )
        assert p_node.relative_geometry.orientation_delta_deg == pytest.approx(
            c_node.relative_geometry.orientation_delta_deg, abs=1e-5
        )
        assert p_node.relative_geometry.area_ratio == pytest.approx(
            c_node.relative_geometry.area_ratio, abs=1e-5
        )


@pytest.mark.parametrize("assembly_type", list_archetypes())
@pytest.mark.parametrize("anomaly_type", PASS1_ANOMALY_TYPES)
def test_all_micro_anomalies_modify_image_and_preserve_retr_tree(
    assembly_type: AssemblyType,
    anomaly_type: AnomalyType,
) -> None:
    """Verify all 6 anomaly modes across all 3 archetypes preserve exact RETR_TREE counts."""
    golden = generate_sample(assembly_type, seed=5, render_config=RenderConfig.clean())
    spec = make_default_anomaly_spec(assembly_type, anomaly_type)
    anomalous = generate_sample(
        assembly_type,
        seed=5,
        split="anomaly_test",
        anomaly_spec=spec,
        render_config=RenderConfig.clean(),
    )

    assert anomalous.record.is_anomalous is True
    assert anomalous.record.expected_graph.is_anomalous is True
    assert anomalous.record.injected_anomalies == (spec,)
    assert len(anomalous.record.anomaly_regions) >= 1
    assert any(
        flag.anomaly_type == anomaly_type
        for flag in anomalous.record.expected_graph.anomaly_summary
    )
    assert not np.array_equal(anomalous.image, golden.image)

    base_count = EXPECTED_NODE_COUNTS[assembly_type]
    if anomaly_type == AnomalyType.MISSING_CHILD:
        expected_count = base_count - 1
    elif anomaly_type == AnomalyType.EXTRA_CHILD:
        expected_count = base_count + 1
    else:
        expected_count = base_count

    assert len(anomalous.record.expected_graph.nodes) == expected_count

    _, binary = cv2.threshold(anomalous.image, 127, 255, cv2.THRESH_BINARY)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    assert len(contours) == expected_count
    assert _compute_max_tree_depth(hierarchy, len(contours)) == 2


@pytest.mark.parametrize("defect_kind", ["notch", "burr", "squash"])
def test_shape_defect_variants_and_generation(defect_kind: ShapeDefectKind) -> None:
    """Verify all shape defect modes produce valid altered polygons and samples."""
    archetype = get_archetype(AssemblyType.RECTANGULAR_PLATE)
    poly = build_local_polygon(archetype.nodes[6])
    deformed = apply_shape_defect(poly, defect_kind=defect_kind, magnitude=0.35)
    assert deformed.ndim == 2
    assert deformed.shape[1] == 2
    if defect_kind == "squash":
        assert deformed.shape == poly.shape
        assert not np.allclose(deformed, poly)
    else:
        assert deformed.shape[0] == poly.shape[0] + 3

    spec = AnomalySpec(
        anomaly_type=AnomalyType.SHAPE_DEFECT,
        target_slot_id="key_pentagon",
        parameters={"defect_kind": defect_kind, "magnitude": 0.35},
    )
    sample = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=12,
        split="anomaly_test",
        anomaly_spec=spec,
    )
    assert sample.record.is_anomalous is True


def test_in_memory_generate_dataset_and_validation_guards() -> None:
    """Verify in-memory dataset generation and defensive validation errors."""
    manifest, samples = generate_dataset(
        output_dir=None,
        base_seed=7,
        golden_per_archetype=1,
        nominal_per_archetype=0,
        anomalies_per_type=1,
    )
    assert manifest.sample_count == len(samples) == 3 * (1 + len(PASS1_ANOMALY_TYPES))
    assert manifest.nominal_val_count == 0

    with pytest.raises(ValidationError):
        RenderConfig(scale_range=(1.1, 0.9))
    with pytest.raises(ValidationError):
        RenderConfig(background_intensity=90, foreground_intensity=105)

    with pytest.raises(ValueError):
        make_default_anomaly_spec(AssemblyType.OCTAGONAL_SIGN, AnomalyType.APPEARANCE_DEFECT)

    with pytest.raises(ValueError):
        generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            anomaly_spec=AnomalySpec(
                anomaly_type=AnomalyType.MISSING_CHILD,
                target_slot_id="outer_octagon",
            ),
        )
    with pytest.raises(ValueError):
        generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            anomaly_spec=AnomalySpec(
                anomaly_type=AnomalyType.MISSING_CHILD,
                target_slot_id="nonexistent_slot",
            ),
        )
    with pytest.raises(ValueError):
        generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            anomaly_spec=AnomalySpec(
                anomaly_type=AnomalyType.EXTRA_CHILD,
                target_slot_id="top_mount_hole",
            ),
        )
    with pytest.raises(ValueError):
        generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            anomaly_spec=AnomalySpec(
                anomaly_type=AnomalyType.SCALE_SHIFT,
                target_slot_id="lower_emblem",
                parameters={"scale_factor": 2.5},
            ),
        )
    with pytest.raises(ValueError):
        generate_sample(
            AssemblyType.OCTAGONAL_SIGN,
            anomaly_spec=AnomalySpec(
                anomaly_type=AnomalyType.SHAPE_DEFECT,
                target_slot_id="center_bar",
                parameters={"defect_kind": "crack"},
            ),
        )

    poly = build_local_polygon(get_archetype(AssemblyType.OCTAGONAL_SIGN).nodes[0])
    with pytest.raises(ValueError):
        apply_shape_defect(poly, magnitude=0.0)
    with pytest.raises(ValueError):
        apply_shape_defect(np.zeros((2, 2), dtype=np.float64))


def test_dataset_disk_export_and_loader_round_trip(tmp_path: Path) -> None:
    """Verify generate_dataset writes valid artifacts and loaders round-trip cleanly."""
    ds_dir = tmp_path / "synthetic_ds"
    manifest, generated = generate_dataset(
        output_dir=ds_dir,
        base_seed=42,
        golden_per_archetype=1,
        nominal_per_archetype=1,
        anomalies_per_type=1,
    )

    assert manifest.sample_count == 3 * (1 + 1 + len(PASS1_ANOMALY_TYPES))
    assert manifest.golden_count == 3
    assert manifest.nominal_val_count == 3
    assert manifest.anomaly_count == 3 * len(PASS1_ANOMALY_TYPES)

    loaded_manifest = load_manifest(ds_dir)
    assert loaded_manifest == manifest

    first = generated[0]
    loaded_first = load_sample(ds_dir, first.record.sample_id)
    assert np.array_equal(loaded_first.image, first.image)
    assert loaded_first.record == first.record

    filtered = list(
        iter_dataset(
            ds_dir,
            split="anomaly_test",
            assembly_type=AssemblyType.CIRCULAR_BADGE,
        )
    )
    assert len(filtered) == len(PASS1_ANOMALY_TYPES)
    assert all(item.record.split == "anomaly_test" for item in filtered)

    with pytest.raises(FileNotFoundError):
        load_image_file(tmp_path / "does_not_exist.png")

    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"not-a-png")
    with pytest.raises(ValueError):
        load_image_file(corrupt_path)

    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing_ds")

    with pytest.raises(KeyError):
        load_sample(ds_dir, "nonexistent_sample_id")
