"""Runtime device detection and core dependency smoke checks for Pass 2."""

from __future__ import annotations

import faiss
import numpy as np
import numpy.typing as npt
import torch
from pydantic import BaseModel, ConfigDict, Field

from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    EmbeddingRef,
    HierarchyGraph,
    HierarchyNode,
    JepaResidual,
    OrientedPose,
    Point2D,
    RelativeGeometry,
    StatisticalScores,
)


class DeviceInfo(BaseModel):
    """Detected PyTorch compute device metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_device: str = Field(min_length=1)
    cuda_available: bool
    cuda_version: str | None = None
    device_count: int = Field(ge=0)
    device_name: str | None = None
    vram_total_mb: int | None = Field(default=None, ge=0)


def detect_device(prefer_cuda: bool = True) -> DeviceInfo:
    """Inspect PyTorch CPU/CUDA availability and return structured device metadata."""
    cuda_available = bool(torch.cuda.is_available())
    cuda_version = torch.version.cuda
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_name: str | None = None
    vram_total_mb: int | None = None

    if cuda_available and device_count > 0:
        device_name = str(torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        vram_total_mb = int(props.total_memory // (1024 * 1024))

    selected_device = "cuda:0" if (prefer_cuda and cuda_available and device_count > 0) else "cpu"
    return DeviceInfo(
        selected_device=selected_device,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        device_count=device_count,
        device_name=device_name,
        vram_total_mb=vram_total_mb,
    )


def run_torch_smoke(device: str) -> tuple[bool, str]:
    """Run a deterministic matrix multiply on ``device`` and verify numerical accuracy."""
    target_device = torch.device(device)
    lhs = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=target_device)
    rhs = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32, device=target_device)
    with torch.no_grad():
        out = torch.matmul(lhs, rhs)
    finite_ok = bool(torch.isfinite(out).all().item())
    # Expected top-left element: 1*2 + 2*1 = 4.0
    value_ok = abs(float(out[0, 0].item()) - 4.0) < 1e-5
    return (finite_ok and value_ok, str(target_device))


def run_faiss_smoke(dim: int = 16) -> tuple[bool, float]:
    """Index orthonormal vectors in FAISS IndexFlatL2 and verify exact top-1 retrieval."""
    index = faiss.IndexFlatL2(dim)
    vectors: npt.NDArray[np.float32] = np.eye(dim, dtype=np.float32)
    index.add(vectors)
    query: npt.NDArray[np.float32] = vectors[:1]
    search_result: tuple[object, object] = index.search(query, 1)
    distances: npt.NDArray[np.float32] = np.asarray(search_result[0], dtype=np.float32)
    indices: npt.NDArray[np.int64] = np.asarray(search_result[1], dtype=np.int64)
    top1_idx = int(indices[0, 0])
    top1_l2 = float(distances[0, 0])
    ok = top1_idx == 0 and top1_l2 < 1e-6
    return (ok, top1_l2)


def run_schema_smoke() -> bool:
    """Validate Pass 2 HierarchyGraph v1.0.0 serialization round-trip."""
    parent_embedding = EmbeddingRef(
        model_name="smoke-dinov2-vits14",
        dim=8,
        layer="blocks.11",
        vector=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
        index_key="parent:0",
    )
    child_embedding = EmbeddingRef(
        model_name="smoke-dinov2-vits14",
        dim=8,
        layer="blocks.11",
        vector=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        index_key="child:0",
    )
    jepa_pred = JepaResidual(
        predictor_name="smoke-jepa-mlp",
        l2_residual=0.125,
        cosine_distance=0.05,
        context_node_ids=("node_root",),
        predicted_embedding_ref=EmbeddingRef(
            model_name="smoke-jepa-mlp",
            dim=8,
            vector=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85),
        ),
    )
    root = HierarchyNode(
        node_id="node_root",
        slot_id="root",
        class_label="assembly_parent",
        parent_id=None,
        child_ids=("node_child_0",),
        depth=0,
        bbox=BoundingBox(x=10.0, y=10.0, width=100.0, height=100.0),
        pose=OrientedPose(center=Point2D(x=60.0, y=60.0), width=100.0, height=100.0, angle_deg=0.0),
        relative_geometry=RelativeGeometry(
            offset=Point2D(x=0.0, y=0.0),
            scale_ratio=1.0,
            orientation_delta_deg=0.0,
            area_ratio=1.0,
        ),
        contour_points=(
            Point2D(x=10.0, y=10.0),
            Point2D(x=110.0, y=10.0),
            Point2D(x=110.0, y=110.0),
            Point2D(x=10.0, y=110.0),
        ),
        embedding_ref=parent_embedding,
    )
    child = HierarchyNode(
        node_id="node_child_0",
        slot_id="center_emblem",
        class_label="emblem",
        parent_id="node_root",
        child_ids=(),
        depth=1,
        bbox=BoundingBox(x=40.0, y=40.0, width=40.0, height=40.0),
        pose=OrientedPose(center=Point2D(x=60.0, y=60.0), width=40.0, height=40.0, angle_deg=0.0),
        relative_geometry=RelativeGeometry(
            offset=Point2D(x=0.0, y=0.0),
            scale_ratio=0.4,
            orientation_delta_deg=0.0,
            area_ratio=0.16,
        ),
        contour_points=(
            Point2D(x=40.0, y=40.0),
            Point2D(x=80.0, y=40.0),
            Point2D(x=80.0, y=80.0),
            Point2D(x=40.0, y=80.0),
        ),
        statistical_scores=StatisticalScores(
            structural_delta_score=0.02,
            memory_bank_score=0.45,
            jepa_residual_score=0.125,
            fused_anomaly_score=0.595,
        ),
        anomaly_flags=(
            AnomalyFlag(
                anomaly_type=AnomalyType.APPEARANCE_DEFECT,
                severity=AnomalySeverity.SUBTLE,
                reason="Synthetic smoke appearance check",
                target_slot_id="center_emblem",
            ),
            AnomalyFlag(
                anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
                severity=AnomalySeverity.SUBTLE,
                reason="Synthetic smoke JEPA context check",
                target_slot_id="center_emblem",
            ),
        ),
        embedding_ref=child_embedding,
        jepa_residual=jepa_pred,
    )
    graph = HierarchyGraph(
        graph_id="smoke_graph_0",
        schema_version=SCHEMA_VERSION,
        source_image_id="smoke_img_0",
        image_width=128,
        image_height=128,
        object_class="smoke_assembly",
        root_node_id="node_root",
        canonical_frame=root.pose,
        nodes=(root, child),
        is_anomalous=True,
        anomaly_summary=child.anomaly_flags,
    )
    reloaded = HierarchyGraph.model_validate_json(graph.model_dump_json())
    return reloaded == graph
