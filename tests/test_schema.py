"""Unit tests for canonical parent-child schema and dataset contracts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from hfor.schema import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    DatasetManifest,
    DescriptorPayload,
    EmbeddingRef,
    GeometricFeatures,
    HierarchyGraph,
    HierarchyNode,
    JepaResidual,
    OrientedPose,
    Point2D,
    RelativeGeometry,
    SampleIndexEntry,
    StatisticalScores,
    export_json_schema,
    load_graph,
    save_graph,
)


def _triangle(cx: float, cy: float, r: float) -> tuple[Point2D, ...]:
    return (
        Point2D(x=cx, y=cy - r),
        Point2D(x=cx + r, y=cy + r),
        Point2D(x=cx - r, y=cy + r),
    )


def _make_node(
    node_id: str,
    *,
    parent_id: str | None,
    child_ids: tuple[str, ...],
    depth: int,
    cx: float = 256.0,
    cy: float = 256.0,
    size: float = 100.0,
    embedding_ref: EmbeddingRef | None = None,
    jepa_residual: JepaResidual | None = None,
) -> HierarchyNode:
    half = size / 2.0
    return HierarchyNode(
        node_id=node_id,
        slot_id=node_id,
        class_label=f"cls_{node_id}",
        parent_id=parent_id,
        child_ids=child_ids,
        depth=depth,
        bbox=BoundingBox(x=cx - half, y=cy - half, width=size, height=size),
        pose=OrientedPose(
            center=Point2D(x=cx, y=cy),
            width=size,
            height=size,
            angle_deg=0.0,
        ),
        relative_geometry=RelativeGeometry(
            offset=Point2D(x=0.0, y=0.0),
            scale_ratio=1.0 if parent_id is None else 0.5,
            orientation_delta_deg=0.0,
            area_ratio=1.0 if parent_id is None else 0.25,
        ),
        contour_points=_triangle(cx, cy, half),
        descriptor_vector=DescriptorPayload(
            efd_coefficients=(1.0, 0.0, 0.0, 1.0),
            persoon_fu=(0.5, 0.25),
            geometric_moments=GeometricFeatures(
                area=size * size,
                perimeter=4.0 * size,
                circularity=0.785,
                solidity=1.0,
                eccentricity=0.0,
                aspect_ratio=1.0,
                hu_moments=(0.16, 0.0),
            ),
            raw_vector=(1.0, 0.5),
        ),
        statistical_scores=StatisticalScores(mahalanobis_distance=0.42),
        embedding_ref=embedding_ref,
        jepa_residual=jepa_residual,
    )


def _make_valid_graph() -> HierarchyGraph:
    root = _make_node("root", parent_id=None, child_ids=("mid",), depth=0, size=200.0)
    mid = _make_node("mid", parent_id="root", child_ids=("leaf",), depth=1, size=100.0)
    leaf = _make_node("leaf", parent_id="mid", child_ids=(), depth=2, size=40.0)
    return HierarchyGraph(
        graph_id="g_test",
        source_image_id="img_test",
        image_width=512,
        image_height=512,
        object_class="octagonal_sign",
        root_node_id="root",
        canonical_frame=root.pose,
        nodes=(root, mid, leaf),
    )


def test_valid_hierarchy_graph_traversal_and_bbox_properties(tmp_path: Path) -> None:
    """Verify valid 3-level HierarchyGraph, helpers, and JSON round-trip."""
    graph = _make_valid_graph()
    assert graph.schema_version == SCHEMA_VERSION
    assert graph.max_depth == 2
    assert graph.get_node("mid").depth == 1
    assert [n.node_id for n in graph.children_of("root")] == ["mid"]
    assert [n.node_id for n in graph.ancestors_of("leaf")] == ["mid", "root"]
    assert [n.node_id for n in graph.nodes_at_depth(2)] == ["leaf"]

    with pytest.raises(KeyError):
        graph.get_node("missing")

    bbox = graph.get_node("root").bbox
    assert bbox.x_min == 156.0
    assert bbox.y_min == 156.0
    assert bbox.x_max == 356.0
    assert bbox.y_max == 356.0
    assert bbox.center == Point2D(x=256.0, y=256.0)
    assert bbox.area == 40000.0

    out_path = tmp_path / "nested" / "graph.json"
    save_graph(graph, out_path)
    loaded = load_graph(out_path)
    assert loaded == graph


def test_pass2_embedding_and_jepa_slots_round_trip() -> None:
    """Verify forward-compatible Pass 2 EmbeddingRef and JepaResidual slots."""
    inline_emb = EmbeddingRef(
        model_name="dinov2_vits14",
        dim=4,
        layer="blocks.11",
        vector=(0.1, 0.2, 0.3, 0.4),
    )
    external_emb = EmbeddingRef(
        model_name="dinov2_vits14",
        dim=4,
        index_key="faiss:42",
        uri="qdrant://nominal/42",
    )
    jepa = JepaResidual(
        predictor_name="jepa_mlp_v1",
        l2_residual=0.87,
        cosine_distance=0.14,
        context_node_ids=("root", "mid"),
        predicted_embedding_ref=external_emb,
    )
    root = _make_node("root", parent_id=None, child_ids=("child",), depth=0, size=200.0)
    child = _make_node(
        "child",
        parent_id="root",
        child_ids=(),
        depth=1,
        size=80.0,
        embedding_ref=inline_emb,
        jepa_residual=jepa,
    )
    graph = HierarchyGraph(
        graph_id="g_pass2",
        source_image_id="img_pass2",
        image_width=512,
        image_height=512,
        object_class="circular_badge",
        root_node_id="root",
        nodes=(root, child),
        is_anomalous=True,
        anomaly_summary=(
            AnomalyFlag(
                anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
                severity=AnomalySeverity.SUBTLE,
                reason="Latent prediction residual exceeded threshold.",
                target_slot_id="child",
            ),
        ),
    )
    restored = HierarchyGraph.model_validate_json(graph.model_dump_json())
    assert restored == graph
    assert restored.get_node("child").embedding_ref == inline_emb
    assert restored.get_node("child").jepa_residual == jepa

    with pytest.raises(ValidationError):
        EmbeddingRef(model_name="dinov2", dim=4, vector=(0.1, 0.2))


def test_export_json_schema_contains_expected_contract() -> None:
    """Verify exported JSON Schema exposes Pass 1 and Pass 2 contract keys."""
    schema = export_json_schema()
    schema_text = json.dumps(schema)
    assert "schema_version" in schema_text
    assert "root_node_id" in schema_text
    assert "nodes" in schema_text
    assert "embedding_ref" in schema_text
    assert "jepa_residual" in schema_text


def test_graph_integrity_rejects_invalid_trees() -> None:
    """Verify HierarchyGraph enforces tree invariants and strict geometry bounds."""
    root = _make_node("root", parent_id=None, child_ids=("c1",), depth=0)
    c1 = _make_node("c1", parent_id="root", child_ids=(), depth=1)

    # Duplicate node_id
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="root",
            nodes=(root, root),
        )

    # Missing root_node_id
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="nonexistent",
            nodes=(root, c1),
        )

    # Root pointing to non-root node
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="c1",
            nodes=(root, c1),
        )

    # Multiple roots
    root2 = _make_node("root2", parent_id=None, child_ids=(), depth=0)
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="root",
            nodes=(root, c1, root2),
        )

    # Missing parent_id target
    orphan = _make_node("orphan", parent_id="ghost", child_ids=(), depth=1)
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="root",
            nodes=(root, c1, orphan),
        )

    # Depth mismatch (child depth != parent.depth + 1)
    bad_depth = _make_node("c_bad", parent_id="root", child_ids=(), depth=2)
    root_bad_depth = _make_node("root", parent_id=None, child_ids=("c_bad",), depth=0)
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="root",
            nodes=(root_bad_depth, bad_depth),
        )

    # Bidirectional child_ids mismatch
    root_no_child = _make_node("root", parent_id=None, child_ids=(), depth=0)
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="root",
            nodes=(root_no_child, c1),
        )

    # Stray child_id in parent
    root_stray = _make_node("root", parent_id=None, child_ids=("c1", "ghost"), depth=0)
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g1",
            source_image_id="i1",
            image_width=512,
            image_height=512,
            object_class="test",
            root_node_id="root",
            nodes=(root_stray, c1),
        )

    # Node depth vs parent_id mismatch
    with pytest.raises(ValidationError):
        _make_node("bad_root", parent_id=None, child_ids=(), depth=1)
    with pytest.raises(ValidationError):
        _make_node("bad_child", parent_id="root", child_ids=(), depth=0)


def test_geometry_and_manifest_validation_guards() -> None:
    """Verify strict scalar bounds, extra='forbid', and manifest count invariants."""
    with pytest.raises(ValidationError):
        BoundingBox(x=0.0, y=0.0, width=0.0, height=10.0)
    with pytest.raises(ValidationError):
        RelativeGeometry(
            offset=Point2D(x=0.0, y=0.0),
            scale_ratio=0.0,
            orientation_delta_deg=0.0,
            area_ratio=1.0,
        )
    with pytest.raises(ValidationError):
        Point2D(x=math.nan, y=1.0)
    with pytest.raises(ValidationError):
        Point2D.model_validate({"x": 1.0, "y": 2.0, "unexpected": 3.0})

    entry = SampleIndexEntry(
        sample_id="s1",
        split="golden",
        assembly_type="octagonal_sign",
        seed=1,
        is_anomalous=False,
        image_relpath="images/s1.png",
        record_relpath="records/s1.json",
        graph_relpath="graphs/s1.json",
    )
    with pytest.raises(ValidationError):
        DatasetManifest(
            dataset_name="bad",
            generator_version="1.0.0",
            base_seed=1,
            assembly_types=("octagonal_sign",),
            sample_count=2,
            golden_count=1,
            nominal_val_count=0,
            anomaly_count=0,
            samples=(entry,),
        )
    with pytest.raises(ValidationError):
        DatasetManifest(
            dataset_name="bad_split_sum",
            generator_version="1.0.0",
            base_seed=1,
            assembly_types=("octagonal_sign",),
            sample_count=1,
            golden_count=0,
            nominal_val_count=0,
            anomaly_count=0,
            samples=(entry,),
        )
