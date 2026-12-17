"""Canonical parent-child hierarchical graph schema for Pass 1 and Pass 2."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Final, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Final[str] = "1.0.0"

MetadataScalar: TypeAlias = str | int | float | bool


class AnomalyType(StrEnum):
    """Canonical micro-anomaly categories across Pass 1 and Pass 2."""

    MISSING_CHILD = "missing_child"
    EXTRA_CHILD = "extra_child"
    ABNORMAL_DEPTH = "abnormal_depth"
    SPATIAL_DRIFT = "spatial_drift"
    ROTATION_SHIFT = "rotation_shift"
    SCALE_SHIFT = "scale_shift"
    SHAPE_DEFECT = "shape_defect"
    APPEARANCE_DEFECT = "appearance_defect"
    JEPA_CONTEXT_MISMATCH = "jepa_context_mismatch"


class AnomalySeverity(StrEnum):
    """Qualitative severity tier for localized micro-anomalies."""

    SUBTLE = "subtle"
    MODERATE = "moderate"
    SEVERE = "severe"


class Point2D(BaseModel):
    """2D coordinate in image or canonical parent frame."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)


class BoundingBox(BaseModel):
    """Axis-aligned 2D bounding box in image pixel coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    width: float = Field(gt=0.0, allow_inf_nan=False)
    height: float = Field(gt=0.0, allow_inf_nan=False)

    @property
    def x_min(self) -> float:
        """Left edge x-coordinate."""
        return self.x

    @property
    def y_min(self) -> float:
        """Top edge y-coordinate."""
        return self.y

    @property
    def x_max(self) -> float:
        """Right edge x-coordinate."""
        return self.x + self.width

    @property
    def y_max(self) -> float:
        """Bottom edge y-coordinate."""
        return self.y + self.height

    @property
    def center(self) -> Point2D:
        """Geometric center of the bounding box."""
        return Point2D(x=self.x + self.width / 2.0, y=self.y + self.height / 2.0)

    @property
    def area(self) -> float:
        """Bounding box area in square pixels."""
        return self.width * self.height


class OrientedPose(BaseModel):
    """Oriented minimum-area rectangle pose representation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    center: Point2D
    width: float = Field(gt=0.0, allow_inf_nan=False)
    height: float = Field(gt=0.0, allow_inf_nan=False)
    angle_deg: float = Field(allow_inf_nan=False)


class RelativeGeometry(BaseModel):
    """Pose and scale of a node expressed inside its parent's canonical frame."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    offset: Point2D
    scale_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    orientation_delta_deg: float = Field(allow_inf_nan=False)
    area_ratio: float = Field(gt=0.0, allow_inf_nan=False)


class GeometricFeatures(BaseModel):
    """Classical scalar and Hu moment invariants for a contour node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    area: float = Field(ge=0.0, allow_inf_nan=False)
    perimeter: float = Field(ge=0.0, allow_inf_nan=False)
    circularity: float = Field(ge=0.0, allow_inf_nan=False)
    solidity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    eccentricity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    aspect_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    hu_moments: tuple[float, ...] = ()


class DescriptorPayload(BaseModel):
    """Pass 1 shape descriptor payload attached to a hierarchy node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    efd_coefficients: tuple[float, ...] = ()
    persoon_fu: tuple[float, ...] = ()
    geometric_moments: GeometricFeatures | None = None
    raw_vector: tuple[float, ...] = ()


class StatisticalScores(BaseModel):
    """Per-node anomaly scores across Pass 1 statistical and Pass 2 neural scorers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mahalanobis_distance: float | None = Field(default=None, allow_inf_nan=False)
    isolation_forest_score: float | None = Field(default=None, allow_inf_nan=False)
    ocsvm_score: float | None = Field(default=None, allow_inf_nan=False)
    structural_delta_score: float | None = Field(default=None, allow_inf_nan=False)
    memory_bank_score: float | None = Field(default=None, allow_inf_nan=False)
    jepa_residual_score: float | None = Field(default=None, allow_inf_nan=False)
    fused_anomaly_score: float | None = Field(default=None, allow_inf_nan=False)


class AnomalyFlag(BaseModel):
    """Structured micro-anomaly annotation attached to a node or graph summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    anomaly_type: AnomalyType
    severity: AnomalySeverity = AnomalySeverity.MODERATE
    reason: str = Field(min_length=1)
    target_slot_id: str | None = None
    expected_value: float | None = Field(default=None, allow_inf_nan=False)
    observed_value: float | None = Field(default=None, allow_inf_nan=False)
    delta: float | None = Field(default=None, allow_inf_nan=False)


class EmbeddingRef(BaseModel):
    """Pass 2 forward-compatible reference to a dense node/patch embedding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(min_length=1)
    dim: int = Field(gt=0)
    layer: str | None = None
    vector: tuple[float, ...] | None = None
    index_key: str | None = None
    uri: str | None = None

    @model_validator(mode="after")
    def _validate_vector_dimension(self) -> EmbeddingRef:
        if self.vector is not None and len(self.vector) != self.dim:
            msg = f"Embedding vector length {len(self.vector)} does not match dim={self.dim}."
            raise ValueError(msg)
        return self


class JepaResidual(BaseModel):
    """Pass 2 forward-compatible JEPA latent prediction residual payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predictor_name: str = Field(min_length=1)
    l2_residual: float = Field(ge=0.0, allow_inf_nan=False)
    cosine_distance: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    context_node_ids: tuple[str, ...] = ()
    predicted_embedding_ref: EmbeddingRef | None = None


class HierarchyNode(BaseModel):
    """Single node in the canonical parent-child spatial hierarchy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    slot_id: str | None = None
    class_label: str = Field(min_length=1)
    parent_id: str | None = None
    child_ids: tuple[str, ...] = ()
    depth: int = Field(ge=0)
    bbox: BoundingBox
    pose: OrientedPose
    relative_geometry: RelativeGeometry
    contour_points: tuple[Point2D, ...] = Field(min_length=3)
    descriptor_vector: DescriptorPayload = Field(default_factory=DescriptorPayload)
    statistical_scores: StatisticalScores | None = None
    anomaly_flags: tuple[AnomalyFlag, ...] = ()
    embedding_ref: EmbeddingRef | None = None
    jepa_residual: JepaResidual | None = None

    @model_validator(mode="after")
    def _validate_root_depth_consistency(self) -> HierarchyNode:
        if self.parent_id is None and self.depth != 0:
            msg = f"Root node '{self.node_id}' with parent_id=None must have depth=0."
            raise ValueError(msg)
        if self.parent_id is not None and self.depth == 0:
            msg = (
                f"Non-root node '{self.node_id}' with parent_id='{self.parent_id}' "
                "cannot have depth=0."
            )
            raise ValueError(msg)
        return self


class HierarchyGraph(BaseModel):
    """Canonical parent-child graph contract shared by Pass 1 and Pass 2."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    graph_id: str = Field(min_length=1)
    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    source_image_id: str = Field(min_length=1)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    object_class: str = Field(min_length=1)
    root_node_id: str = Field(min_length=1)
    canonical_frame: OrientedPose | None = None
    nodes: tuple[HierarchyNode, ...] = Field(min_length=1)
    is_anomalous: bool = False
    anomaly_summary: tuple[AnomalyFlag, ...] = ()
    metadata: dict[str, MetadataScalar] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_tree_integrity(self) -> HierarchyGraph:
        node_map: dict[str, HierarchyNode] = {}
        for node in self.nodes:
            if node.node_id in node_map:
                msg = f"Duplicate node_id '{node.node_id}' in HierarchyGraph."
                raise ValueError(msg)
            node_map[node.node_id] = node

        root = node_map.get(self.root_node_id)
        if root is None:
            msg = f"root_node_id '{self.root_node_id}' not found in nodes."
            raise ValueError(msg)
        if root.parent_id is not None or root.depth != 0:
            msg = f"Root node '{self.root_node_id}' must have parent_id=None and depth=0."
            raise ValueError(msg)

        root_count = sum(1 for node in self.nodes if node.parent_id is None)
        if root_count != 1:
            msg = f"HierarchyGraph must have exactly one root node, found {root_count}."
            raise ValueError(msg)

        expected_children: dict[str, list[str]] = {node.node_id: [] for node in self.nodes}
        for node in self.nodes:
            if node.parent_id is None:
                continue
            parent = node_map.get(node.parent_id)
            if parent is None:
                msg = f"Node '{node.node_id}' references missing parent_id '{node.parent_id}'."
                raise ValueError(msg)
            if node.depth != parent.depth + 1:
                msg = (
                    f"Node '{node.node_id}' depth={node.depth} must equal "
                    f"parent '{parent.node_id}' depth + 1 ({parent.depth + 1})."
                )
                raise ValueError(msg)
            expected_children[parent.node_id].append(node.node_id)

        for node in self.nodes:
            if len(set(node.child_ids)) != len(node.child_ids):
                msg = f"Node '{node.node_id}' contains duplicate entries in child_ids."
                raise ValueError(msg)
            for child_id in node.child_ids:
                child = node_map.get(child_id)
                if child is None:
                    msg = f"Node '{node.node_id}' references missing child_id '{child_id}'."
                    raise ValueError(msg)
                if child.parent_id != node.node_id:
                    msg = (
                        f"Node '{node.node_id}' lists child '{child_id}', "
                        f"whose parent_id is '{child.parent_id}'."
                    )
                    raise ValueError(msg)
            if set(node.child_ids) != set(expected_children[node.node_id]):
                msg = (
                    f"Node '{node.node_id}' child_ids {node.child_ids} do not match "
                    f"nodes referencing it as parent {tuple(expected_children[node.node_id])}."
                )
                raise ValueError(msg)

        return self

    def get_node(self, node_id: str) -> HierarchyNode:
        """Return the node matching ``node_id`` or raise KeyError."""
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        msg = f"Node '{node_id}' not found in graph '{self.graph_id}'."
        raise KeyError(msg)

    def children_of(self, node_id: str) -> tuple[HierarchyNode, ...]:
        """Return direct children of ``node_id`` in declared child order."""
        parent = self.get_node(node_id)
        node_map = {node.node_id: node for node in self.nodes}
        return tuple(node_map[child_id] for child_id in parent.child_ids)

    def ancestors_of(self, node_id: str) -> tuple[HierarchyNode, ...]:
        """Return ancestors of ``node_id`` ordered from immediate parent up to root."""
        node_map = {node.node_id: node for node in self.nodes}
        current = self.get_node(node_id)
        ancestors: list[HierarchyNode] = []
        while current.parent_id is not None:
            parent = node_map[current.parent_id]
            ancestors.append(parent)
            current = parent
        return tuple(ancestors)

    def nodes_at_depth(self, depth: int) -> tuple[HierarchyNode, ...]:
        """Return all nodes at the requested hierarchy depth."""
        return tuple(node for node in self.nodes if node.depth == depth)

    @property
    def max_depth(self) -> int:
        """Maximum node depth across the graph."""
        return max(node.depth for node in self.nodes)


def export_json_schema() -> dict[str, object]:
    """Return the canonical JSON Schema for ``HierarchyGraph``."""
    return HierarchyGraph.model_json_schema()


def save_graph(graph: HierarchyGraph, path: Path) -> None:
    """Serialize ``graph`` to UTF-8 JSON on disk, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(graph.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_graph(path: Path) -> HierarchyGraph:
    """Load and validate a ``HierarchyGraph`` from a JSON file."""
    return HierarchyGraph.model_validate_json(path.read_text(encoding="utf-8"))
