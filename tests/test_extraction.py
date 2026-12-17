"""Unit and integration tests for classical extraction, filtering, and canonicalization."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from hfor.datasets import (
    PASS1_ANOMALY_TYPES,
    AssemblyType,
    RenderConfig,
    generate_sample,
    get_archetype,
    list_archetypes,
    make_default_anomaly_spec,
)
from hfor.datasets.archetypes import build_local_polygon
from hfor.extraction import (
    CanonicalizationConfig,
    ContourTreeConfig,
    ExtractionConfig,
    PreprocessConfig,
    extract_all_hierarchy_graphs,
    extract_contour_trees,
    extract_hierarchy_graph,
    preprocess_image,
    warp_to_canonical_frame,
)
from hfor.schema import AnomalyType, HierarchyGraph

EXPECTED_NODE_COUNTS: dict[AssemblyType, int] = {
    AssemblyType.OCTAGONAL_SIGN: 7,
    AssemblyType.CIRCULAR_BADGE: 6,
    AssemblyType.RECTANGULAR_PLATE: 9,
}


@pytest.mark.parametrize("assembly_type", list_archetypes())
@pytest.mark.parametrize("preset", ["clean", "nominal_jitter"])
def test_extract_golden_archetypes_clean_and_jitter(
    assembly_type: AssemblyType,
    preset: str,
) -> None:
    """Verify exact node counts, depth 2, and populated descriptors on clean & jittered splits."""
    cfg = RenderConfig.clean() if preset == "clean" else RenderConfig.nominal_jitter()
    sample = generate_sample(assembly_type, seed=21, split="nominal_val", render_config=cfg)
    graph = extract_hierarchy_graph(
        sample.image,
        source_image_id=sample.record.sample_id,
        object_class=assembly_type.value,
    )

    expected_count = EXPECTED_NODE_COUNTS[assembly_type]
    assert len(graph.nodes) == expected_count
    assert graph.max_depth == 2
    assert graph.canonical_frame is not None
    assert graph.metadata["preprocess_method"] == "otsu"
    assert graph.metadata["inverted"] is False
    assert graph.metadata["collapsed_concentric_count"] == 0

    for node in graph.nodes:
        payload = node.descriptor_vector
        assert len(payload.efd_coefficients) == 19
        assert len(payload.persoon_fu) == 19
        assert payload.geometric_moments is not None
        assert len(payload.geometric_moments.hu_moments) == 7
        assert len(payload.raw_vector) == 19 + 19 + 4 + 7
        assert all(np.isfinite(val) for val in payload.raw_vector)

    roundtrip = HierarchyGraph.model_validate_json(graph.model_dump_json())
    assert roundtrip == graph


@pytest.mark.parametrize("assembly_type", list_archetypes())
@pytest.mark.parametrize("anomaly_type", PASS1_ANOMALY_TYPES)
def test_extract_all_18_micro_anomaly_combinations(
    assembly_type: AssemblyType,
    anomaly_type: AnomalyType,
) -> None:
    """Verify extraction preserves exact tree counts across all 18 anomaly combinations."""
    spec = make_default_anomaly_spec(assembly_type, anomaly_type)
    sample = generate_sample(
        assembly_type,
        seed=15,
        split="anomaly_test",
        anomaly_spec=spec,
        render_config=RenderConfig.clean(),
    )
    graph = extract_hierarchy_graph(sample.image, source_image_id=sample.record.sample_id)

    base = EXPECTED_NODE_COUNTS[assembly_type]
    expected = (
        base - 1
        if anomaly_type == AnomalyType.MISSING_CHILD
        else base + 1
        if anomaly_type == AnomalyType.EXTRA_CHILD
        else base
    )
    assert len(graph.nodes) == expected
    assert graph.max_depth == 2


def test_concentric_border_collapsing_and_child_reparenting() -> None:
    """Verify concentric inner-stroke duplicate contours collapse while preserving children."""
    # Construct a 5px hollow outer frame enclosing an inner cutout and depth-2 island.
    canvas: NDArray[np.uint8] = np.zeros((320, 320), dtype=np.uint8)
    # Outer white ring: [40:280, 40:280], hollow interior [45:275, 45:275] (area ratio ~0.918).
    canvas[40:280, 40:280] = 255
    canvas[45:275, 45:275] = 0
    # Inner white island inside the frame.
    canvas[90:230, 90:230] = 255
    # Cutout inside the island.
    canvas[130:190, 130:190] = 0

    raw_trees = extract_contour_trees(
        canvas,
        config=ContourTreeConfig(concentric_filter_enabled=False),
    )
    assert len(raw_trees) == 1
    assert len(raw_trees[0].nodes) == 4
    assert max(n.depth for n in raw_trees[0].nodes) == 3

    filtered_trees = extract_contour_trees(
        canvas,
        config=ContourTreeConfig(concentric_filter_enabled=True),
    )
    assert len(filtered_trees) == 1
    assert filtered_trees[0].collapsed_concentric_count == 1
    assert len(filtered_trees[0].nodes) == 3
    assert max(n.depth for n in filtered_trees[0].nodes) == 2


def test_canny_concentric_collapsing_and_speck_pruning() -> None:
    """Verify Canny edge closing + concentric collapsing and speck filtering."""
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=3,
        render_config=RenderConfig.clean(),
    )
    img = sample.image.copy()
    # Inject isolated 2x2 white noise specks in corners.
    img[10:12, 10:12] = 255
    img[500:502, 500:502] = 255

    otsu_graph = extract_hierarchy_graph(img)
    assert len(otsu_graph.nodes) == 7
    assert int(otsu_graph.metadata["pruned_speck_count"]) >= 2

    canny_cfg = ExtractionConfig(
        preprocess=PreprocessConfig(method="canny", blur_sigma=0.6),
    )
    canny_graph = extract_hierarchy_graph(sample.image, config=canny_cfg)
    assert int(canny_graph.metadata["collapsed_concentric_count"]) >= 1
    assert canny_graph.max_depth == 2


def test_preprocessing_methods_bgr_and_auto_polarity_inversion() -> None:
    """Verify Otsu/fixed/adaptive segmentation, BGR conversion, and inverted polarity handling."""
    sample = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=9,
        render_config=RenderConfig.clean(),
    )

    inverted_img = (255 - sample.image).astype(np.uint8)
    inv_graph = extract_hierarchy_graph(inverted_img)
    assert len(inv_graph.nodes) == 6
    assert inv_graph.metadata["inverted"] is True

    bgr_img = np.asarray(cv2.cvtColor(sample.image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    bgr_graph = extract_hierarchy_graph(bgr_img)
    assert len(bgr_graph.nodes) == 6

    for cfg in (
        PreprocessConfig(method="otsu", morph_open_kernel=3, morph_close_kernel=3),
        PreprocessConfig(method="fixed", blur_sigma=0.0),
        PreprocessConfig(method="adaptive", adaptive_block_size=151, adaptive_c=-5.0),
    ):
        prep = preprocess_image(sample.image, config=cfg)
        trees = extract_contour_trees(prep.binary)
        assert len(trees) == 1
        assert len(trees[0].nodes) == 6

    depth1_graph = extract_hierarchy_graph(
        sample.image,
        config=ExtractionConfig(tree_filter=ContourTreeConfig(max_depth=1)),
    )
    assert depth1_graph.max_depth == 1
    assert len(depth1_graph.nodes) == 4

    with pytest.raises(ValueError):
        extract_hierarchy_graph(np.zeros((128, 128), dtype=np.uint8))
    with pytest.raises(ValueError):
        extract_hierarchy_graph(
            sample.image,
            config=ExtractionConfig(canonicalization=CanonicalizationConfig(mode="procrustes")),
        )
    with pytest.raises(ValidationError):
        PreprocessConfig(adaptive_block_size=30)
    with pytest.raises(ValidationError):
        PreprocessConfig(canny_low=150.0, canny_high=100.0)
    with pytest.raises(ValidationError):
        PreprocessConfig(morph_close_kernel=2)
    with pytest.raises(ValidationError):
        PreprocessConfig(morph_open_kernel=4)


def test_pose_canonicalization_warp_and_relative_geometry_invariance() -> None:
    """Verify canonical frame warping aligns rotated parents and preserves RelativeGeometry."""
    clean = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=1,
        render_config=RenderConfig.clean(),
    )
    rotated_cfg = RenderConfig(
        max_shift_px=12.0,
        max_rotation_deg=28.0,
        scale_range=(0.90, 0.90),
    )
    perturbed = generate_sample(
        AssemblyType.RECTANGULAR_PLATE,
        seed=4,
        render_config=rotated_cfg,
    )

    clean_graph = extract_hierarchy_graph(clean.image)
    pert_graph = extract_hierarchy_graph(perturbed.image)
    assert len(clean_graph.nodes) == 9
    assert len(pert_graph.nodes) == 9
    assert pert_graph.canonical_frame is not None

    # Warping the perturbed image into its canonical frame should align its angle near 0 deg.
    warped = warp_to_canonical_frame(
        perturbed.image,
        pert_graph.canonical_frame,
        output_size=256,
        padding_ratio=1.20,
        border_value=20,
    )
    warped_graph = extract_hierarchy_graph(warped)
    assert len(warped_graph.nodes) == 9
    assert warped_graph.canonical_frame is not None
    assert abs(warped_graph.canonical_frame.angle_deg) < 2.0
    assert warped_graph.canonical_frame.center.x == pytest.approx(128.0, abs=2.5)
    assert warped_graph.canonical_frame.center.y == pytest.approx(128.0, abs=2.5)

    # Child RelativeGeometry area_ratio and scale_ratio remain invariant under global pose shift.
    clean_ratios = sorted(n.relative_geometry.area_ratio for n in clean_graph.nodes)
    pert_ratios = sorted(n.relative_geometry.area_ratio for n in pert_graph.nodes)
    assert np.allclose(pert_ratios, clean_ratios, atol=0.015)

    # Procrustes canonicalization against the archetype root polygon yields low disparity.
    arch = get_archetype(AssemblyType.RECTANGULAR_PLATE)
    ref_poly = build_local_polygon(arch.nodes[0])
    proc_cfg = ExtractionConfig(
        canonicalization=CanonicalizationConfig(mode="procrustes"),
    )
    proc_graph = extract_hierarchy_graph(
        perturbed.image,
        config=proc_cfg,
        reference_root_contour=ref_poly,
    )
    assert "procrustes_disparity" in proc_graph.metadata
    assert float(proc_graph.metadata["procrustes_disparity"]) < 0.02


def test_extract_all_hierarchy_graphs_multi_object_sorted_by_area() -> None:
    """Verify extract_all_hierarchy_graphs returns multiple root trees sorted largest-first."""
    canvas: NDArray[np.uint8] = np.zeros((300, 500), dtype=np.uint8)
    # Larger square on the right with inner hole.
    canvas[40:240, 260:460] = 255
    canvas[90:190, 310:410] = 0
    # Smaller square on the left.
    canvas[80:180, 40:140] = 255

    graphs = extract_all_hierarchy_graphs(canvas, source_image_id="dual_scene")
    assert len(graphs) == 2
    assert len(graphs[0].nodes) == 2
    assert len(graphs[1].nodes) == 1
    assert graphs[0].nodes[0].descriptor_vector.geometric_moments is not None
    assert graphs[1].nodes[0].descriptor_vector.geometric_moments is not None
    assert (
        graphs[0].nodes[0].descriptor_vector.geometric_moments.area
        > graphs[1].nodes[0].descriptor_vector.geometric_moments.area
    )
