"""Contract tests for the shared Pass 1 / Pass 2 HierarchyGraph v1.0.0 schema."""

from __future__ import annotations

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
    EmbeddingRef,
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


def _square_contour(x: float, y: float, size: float) -> tuple[Point2D, ...]:
    return (
        Point2D(x=x, y=y),
        Point2D(x=x + size, y=y),
        Point2D(x=x + size, y=y + size),
        Point2D(x=x, y=y + size),
    )


def _make_node(
    node_id: str,
    *,
    parent_id: str | None,
    child_ids: tuple[str, ...],
    depth: int,
    slot_id: str,
    embedding_ref: EmbeddingRef | None = None,
    jepa_residual: JepaResidual | None = None,
    statistical_scores: StatisticalScores | None = None,
    anomaly_flags: tuple[AnomalyFlag, ...] = (),
) -> HierarchyNode:
    return HierarchyNode(
        node_id=node_id,
        slot_id=slot_id,
        class_label=slot_id,
        parent_id=parent_id,
        child_ids=child_ids,
        depth=depth,
        bbox=BoundingBox(x=10.0, y=10.0, width=50.0, height=50.0),
        pose=OrientedPose(center=Point2D(x=35.0, y=35.0), width=50.0, height=50.0, angle_deg=0.0),
        relative_geometry=RelativeGeometry(
            offset=Point2D(x=0.0, y=0.0),
            scale_ratio=1.0,
            orientation_delta_deg=0.0,
            area_ratio=1.0,
        ),
        contour_points=_square_contour(10.0, 10.0, 50.0),
        embedding_ref=embedding_ref,
        jepa_residual=jepa_residual,
        statistical_scores=statistical_scores,
        anomaly_flags=anomaly_flags,
    )


def test_schema_round_trip_and_pass2_fields(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == "1.0.0"

    emb = EmbeddingRef(
        model_name="dinov2_vits14",
        dim=4,
        layer="blocks.11",
        vector=(0.1, 0.2, 0.3, 0.4),
        index_key="slot:child:0",
    )
    jepa = JepaResidual(
        predictor_name="jepa_mlp_v1",
        l2_residual=0.25,
        cosine_distance=0.1,
        context_node_ids=("root",),
        predicted_embedding_ref=EmbeddingRef(model_name="jepa_mlp_v1", dim=4),
    )
    scores = StatisticalScores(
        structural_delta_score=0.01,
        memory_bank_score=0.42,
        jepa_residual_score=0.25,
        fused_anomaly_score=0.68,
    )
    flags = (
        AnomalyFlag(
            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
            severity=AnomalySeverity.MODERATE,
            reason="Surface stain detected",
            target_slot_id="child",
        ),
        AnomalyFlag(
            anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
            severity=AnomalySeverity.SEVERE,
            reason="Latent context mismatch",
            target_slot_id="child",
        ),
    )
    root = _make_node("root", parent_id=None, child_ids=("child",), depth=0, slot_id="root")
    child = _make_node(
        "child",
        parent_id="root",
        child_ids=(),
        depth=1,
        slot_id="child",
        embedding_ref=emb,
        jepa_residual=jepa,
        statistical_scores=scores,
        anomaly_flags=flags,
    )
    graph = HierarchyGraph(
        graph_id="g_0",
        source_image_id="img_0",
        image_width=256,
        image_height=256,
        object_class="test_assembly",
        root_node_id="root",
        canonical_frame=root.pose,
        nodes=(root, child),
        is_anomalous=True,
        anomaly_summary=flags,
    )

    out_path = tmp_path / "graph.json"
    save_graph(graph, out_path)
    loaded = load_graph(out_path)
    assert loaded == graph
    assert loaded.get_node("child") == child
    assert loaded.children_of("root") == (child,)
    assert loaded.ancestors_of("child") == (root,)
    assert loaded.nodes_at_depth(1) == (child,)
    assert loaded.max_depth == 1


def test_embedding_and_jepa_validation() -> None:
    with pytest.raises(ValidationError):
        EmbeddingRef(model_name="dinov2", dim=4, vector=(0.1, 0.2))

    with pytest.raises(ValidationError):
        JepaResidual(predictor_name="jepa", l2_residual=-0.1)

    with pytest.raises(ValidationError):
        JepaResidual(predictor_name="jepa", l2_residual=0.1, cosine_distance=2.5)


def test_tree_integrity_validation_and_helpers() -> None:
    root = _make_node("root", parent_id=None, child_ids=("child",), depth=0, slot_id="root")
    child = _make_node("child", parent_id="root", child_ids=(), depth=1, slot_id="child")
    valid = HierarchyGraph(
        graph_id="g",
        source_image_id="img",
        image_width=128,
        image_height=128,
        object_class="obj",
        root_node_id="root",
        nodes=(root, child),
    )
    with pytest.raises(KeyError):
        valid.get_node("missing")

    # Duplicate node_id
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(root, root),
        )

    # Wrong depth progression
    bad_depth_child = _make_node("child", parent_id="root", child_ids=(), depth=2, slot_id="child")
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(root, bad_depth_child),
        )

    # Mismatched child_ids
    bad_root = _make_node("root", parent_id=None, child_ids=(), depth=0, slot_id="root")
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(bad_root, child),
        )


def test_tree_integrity_defensive_validation_branches() -> None:
    root = _make_node("root", parent_id=None, child_ids=("child",), depth=0, slot_id="root")
    child = _make_node("child", parent_id="root", child_ids=(), depth=1, slot_id="child")

    # Root node (parent_id=None) with depth != 0
    with pytest.raises(ValidationError):
        _make_node("root", parent_id=None, child_ids=(), depth=1, slot_id="root")

    # Non-root node (parent_id="root") with depth == 0
    with pytest.raises(ValidationError):
        _make_node("child", parent_id="root", child_ids=(), depth=0, slot_id="child")

    # root_node_id missing from nodes
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="missing_root",
            nodes=(root, child),
        )

    # root_node_id pointing to a non-root node (parent_id != None or depth != 0)
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="child",
            nodes=(root, child),
        )

    # Multiple root nodes (parent_id=None)
    second_root = _make_node("root_2", parent_id=None, child_ids=(), depth=0, slot_id="root_2")
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(root, child, second_root),
        )

    # Child node referencing missing parent_id
    orphan = _make_node(
        "orphan", parent_id="missing_parent", child_ids=(), depth=1, slot_id="orphan"
    )
    root_no_children = _make_node("root", parent_id=None, child_ids=(), depth=0, slot_id="root")
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(root_no_children, orphan),
        )

    # Duplicate entries in child_ids
    dup_root = _make_node(
        "root", parent_id=None, child_ids=("child", "child"), depth=0, slot_id="root"
    )
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(dup_root, child),
        )

    # Missing child_id referenced in parent.child_ids
    missing_child_root = _make_node(
        "root", parent_id=None, child_ids=("child", "ghost"), depth=0, slot_id="root"
    )
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(missing_child_root, child),
        )

    # Child listed in parent.child_ids whose parent_id points to a different node
    root_with_gc = _make_node(
        "root",
        parent_id=None,
        child_ids=("child", "grandchild"),
        depth=0,
        slot_id="root",
    )
    parent_child = _make_node(
        "child", parent_id="root", child_ids=("grandchild",), depth=1, slot_id="child"
    )
    grandchild = _make_node(
        "grandchild", parent_id="child", child_ids=(), depth=2, slot_id="grandchild"
    )
    with pytest.raises(ValidationError):
        HierarchyGraph(
            graph_id="g",
            source_image_id="img",
            image_width=128,
            image_height=128,
            object_class="obj",
            root_node_id="root",
            nodes=(root_with_gc, parent_child, grandchild),
        )


def test_dataset_manifest_and_json_schema_export() -> None:
    entry = SampleIndexEntry(
        sample_id="s_0",
        split="golden",
        assembly_type="circular_badge",
        seed=42,
        is_anomalous=False,
        image_relpath="images/s_0.png",
        record_relpath="records/s_0.json",
        graph_relpath="graphs/s_0.json",
    )
    manifest = DatasetManifest(
        dataset_name="smoke_ds",
        generator_version="0.2.0",
        base_seed=42,
        assembly_types=("circular_badge",),
        sample_count=1,
        golden_count=1,
        nominal_val_count=0,
        anomaly_count=0,
        samples=(entry,),
    )
    assert manifest.sample_count == 1

    with pytest.raises(ValidationError):
        DatasetManifest(
            dataset_name="bad_ds",
            generator_version="0.2.0",
            base_seed=42,
            assembly_types=("circular_badge",),
            sample_count=2,
            golden_count=1,
            nominal_val_count=0,
            anomaly_count=0,
            samples=(entry,),
        )

    schema_dict = export_json_schema()
    assert schema_dict["title"] == "HierarchyGraph"
