"""Nominal hierarchical reference bank models, fitting, and JSON persistence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.datasets.loader import iter_dataset
from hfor.descriptors.payload import DescriptorConfig
from hfor.extraction.pipeline import ExtractionConfig, extract_hierarchy_graph
from hfor.models.features import (
    ShapeFeatureConfig,
    canonicalize_contour_in_frame,
    compute_node_area,
    compute_symmetry_aware_procrustes_metrics,
    extract_shape_feature_vector,
    feature_sigma_floor,
    rotate_points_xy,
)
from hfor.models.scorers import (
    SlotScorerParameters,
    SlotStatisticalScorer,
    StatisticalScorerConfig,
)
from hfor.schema.dataset import DatasetSplit
from hfor.schema.graph import SCHEMA_VERSION, HierarchyGraph, HierarchyNode, Point2D

BANK_VERSION: Final[str] = "1.0.0"


class SlotPrototype(BaseModel):
    """Nominal geometric, contour, and statistical prototype for one hierarchy slot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot_id: str = Field(min_length=1)
    class_label: str = Field(min_length=1)
    parent_slot_id: str | None = None
    child_slot_ids: tuple[str, ...] = ()
    depth: int = Field(ge=0)
    canonical_root_offset: Point2D
    canonical_parent_offset: Point2D
    nominal_drift_mean: float = Field(ge=0.0, allow_inf_nan=False)
    nominal_drift_std: float = Field(ge=0.0, allow_inf_nan=False)
    mean_scale_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    std_scale_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    mean_area_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    canonical_contour_points: tuple[Point2D, ...] = Field(min_length=8)
    nominal_procrustes_mean: float = Field(ge=0.0, allow_inf_nan=False)
    nominal_procrustes_std: float = Field(ge=0.0, allow_inf_nan=False)
    nominal_rot_mean_deg: float = Field(ge=0.0, allow_inf_nan=False)
    nominal_rot_std_deg: float = Field(ge=0.0, allow_inf_nan=False)
    is_rotationally_isotropic: bool = False
    scorer_params: SlotScorerParameters


class ArchetypeReferenceModel(BaseModel):
    """Hierarchical nominal reference model for a single object class."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_class: str = Field(min_length=1)
    root_slot_id: str = Field(min_length=1)
    max_depth: int = Field(ge=0)
    sample_count: int = Field(ge=1)
    slots: dict[str, SlotPrototype]

    def get_slot(self, slot_id: str) -> SlotPrototype:
        """Return the ``SlotPrototype`` for ``slot_id`` or raise KeyError."""
        if slot_id not in self.slots:
            msg = f"Slot '{slot_id}' not found in archetype '{self.object_class}'."
            raise KeyError(msg)
        return self.slots[slot_id]

    def children_of(self, slot_id: str) -> tuple[SlotPrototype, ...]:
        """Return direct child prototypes of ``slot_id`` in declared order."""
        parent = self.get_slot(slot_id)
        return tuple(self.slots[cid] for cid in parent.child_slot_ids)

    def slots_at_depth(self, depth: int) -> tuple[SlotPrototype, ...]:
        """Return all slot prototypes at ``depth``."""
        return tuple(slot for slot in self.slots.values() if slot.depth == depth)


class NominalReferenceBank(BaseModel):
    """Collection of per-archetype nominal hierarchical reference models."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bank_version: str = Field(default=BANK_VERSION, min_length=1)
    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    feature_config: ShapeFeatureConfig = Field(default_factory=ShapeFeatureConfig)
    scorer_config: StatisticalScorerConfig = Field(default_factory=StatisticalScorerConfig)
    extraction_config: ExtractionConfig = Field(default_factory=ExtractionConfig)
    archetypes: dict[str, ArchetypeReferenceModel]

    def get_archetype(self, object_class: str) -> ArchetypeReferenceModel:
        """Return the ``ArchetypeReferenceModel`` for ``object_class`` or raise KeyError."""
        if object_class not in self.archetypes:
            msg = f"Object class '{object_class}' not found in NominalReferenceBank."
            raise KeyError(msg)
        return self.archetypes[object_class]

    def list_object_classes(self) -> tuple[str, ...]:
        """Return sorted object classes stored in the reference bank."""
        return tuple(sorted(self.archetypes.keys()))


def _resolve_slot_id(node: HierarchyNode, index: int) -> str:
    """Resolve a deterministic slot identifier for template construction."""
    if node.slot_id is not None and node.slot_id.strip():
        return node.slot_id
    return f"slot_{index}"


def build_template_archetype_from_graph(
    graph: HierarchyGraph,
    *,
    object_class: str | None = None,
    feature_config: ShapeFeatureConfig | None = None,
    scorer_config: StatisticalScorerConfig | None = None,
    descriptor_config: DescriptorConfig | None = None,
) -> ArchetypeReferenceModel:
    """Build a single-sample template ``ArchetypeReferenceModel`` from ``graph``."""
    f_cfg = feature_config if feature_config is not None else ShapeFeatureConfig()
    s_cfg = scorer_config if scorer_config is not None else StatisticalScorerConfig()

    root = graph.get_node(graph.root_node_id)
    root_angle = float(root.pose.angle_deg)
    root_area = compute_node_area(root)
    root_scale = math.sqrt(root_area)

    node_to_slot: dict[str, str] = {
        node.node_id: _resolve_slot_id(node, idx) for idx, node in enumerate(graph.nodes)
    }

    slots: dict[str, SlotPrototype] = {}
    for node in graph.nodes:
        slot_id = node_to_slot[node.node_id]
        parent_slot_id = node_to_slot[node.parent_id] if node.parent_id is not None else None
        child_slot_ids = tuple(node_to_slot[cid] for cid in node.child_ids)

        if node.parent_id is None:
            root_off = Point2D(x=0.0, y=0.0)
            parent_off = Point2D(x=0.0, y=0.0)
            scale_ratio = 1.0
            area_ratio = 1.0
        else:
            parent_node = graph.get_node(node.parent_id)
            parent_area = compute_node_area(parent_node)
            parent_scale = math.sqrt(parent_area)
            node_area = compute_node_area(node)

            delta_root = np.array(
                [
                    [
                        node.pose.center.x - root.pose.center.x,
                        node.pose.center.y - root.pose.center.y,
                    ]
                ],
                dtype=np.float64,
            )
            rot_root = rotate_points_xy(delta_root, -root_angle)[0] / root_scale
            root_off = Point2D(x=float(rot_root[0]), y=float(rot_root[1]))

            delta_parent = np.array(
                [
                    [
                        node.pose.center.x - parent_node.pose.center.x,
                        node.pose.center.y - parent_node.pose.center.y,
                    ]
                ],
                dtype=np.float64,
            )
            rot_parent = rotate_points_xy(delta_parent, -root_angle)[0] / parent_scale
            parent_off = Point2D(x=float(rot_parent[0]), y=float(rot_parent[1]))

            scale_ratio = math.sqrt(node_area / parent_area)
            area_ratio = node_area / parent_area

        canon_pts = canonicalize_contour_in_frame(
            node.contour_points,
            root_angle_deg=root_angle,
            root_scale=root_scale,
            num_points=64,
        )
        _, _, _, _, is_iso = compute_symmetry_aware_procrustes_metrics(
            node.contour_points,
            canon_pts,
            root_angle_deg=root_angle,
        )
        feat_vec = extract_shape_feature_vector(
            node,
            f_cfg,
            descriptor_config=descriptor_config,
        )
        floors = feature_sigma_floor(feat_vec.shape[0], f_cfg, base_floor=s_cfg.sigma_floor)
        scorer = SlotStatisticalScorer.fit(
            feat_vec.reshape(1, -1),
            config=s_cfg,
            scale_floor=floors,
        )

        slots[slot_id] = SlotPrototype(
            slot_id=slot_id,
            class_label=node.class_label,
            parent_slot_id=parent_slot_id,
            child_slot_ids=child_slot_ids,
            depth=node.depth,
            canonical_root_offset=root_off,
            canonical_parent_offset=parent_off,
            nominal_drift_mean=0.0,
            nominal_drift_std=0.0,
            mean_scale_ratio=scale_ratio,
            std_scale_ratio=0.0,
            mean_area_ratio=area_ratio,
            canonical_contour_points=tuple(
                Point2D(x=float(pt[0]), y=float(pt[1])) for pt in canon_pts
            ),
            nominal_procrustes_mean=0.0,
            nominal_procrustes_std=0.0,
            nominal_rot_mean_deg=0.0,
            nominal_rot_std_deg=0.0,
            is_rotationally_isotropic=is_iso,
            scorer_params=scorer.parameters,
        )

    resolved_class = object_class if object_class is not None else graph.object_class
    return ArchetypeReferenceModel(
        object_class=resolved_class,
        root_slot_id=node_to_slot[graph.root_node_id],
        max_depth=graph.max_depth,
        sample_count=1,
        slots=slots,
    )


def fit_archetype_model(
    object_class: str,
    graphs: Sequence[HierarchyGraph],
    *,
    template_graph: HierarchyGraph | None = None,
    feature_config: ShapeFeatureConfig | None = None,
    scorer_config: StatisticalScorerConfig | None = None,
    descriptor_config: DescriptorConfig | None = None,
) -> ArchetypeReferenceModel:
    """Fit a statistical ``ArchetypeReferenceModel`` from nominal extracted graphs."""
    if not graphs:
        msg = f"Cannot fit archetype '{object_class}' from zero graphs."
        raise ValueError(msg)

    # Local import breaks package cycle between hfor.models and hfor.anomaly.
    from hfor.anomaly.matcher import match_graph_to_archetype

    f_cfg = feature_config if feature_config is not None else ShapeFeatureConfig()
    s_cfg = scorer_config if scorer_config is not None else StatisticalScorerConfig()

    seed_graph = template_graph if template_graph is not None else graphs[0]
    template = build_template_archetype_from_graph(
        seed_graph,
        object_class=object_class,
        feature_config=f_cfg,
        scorer_config=s_cfg,
        descriptor_config=descriptor_config,
    )

    slot_ids = list(template.slots.keys())
    feat_obs: dict[str, list[NDArray[np.float64]]] = {sid: [] for sid in slot_ids}
    root_offsets_obs: dict[str, list[NDArray[np.float64]]] = {sid: [] for sid in slot_ids}
    parent_offsets_obs: dict[str, list[NDArray[np.float64]]] = {sid: [] for sid in slot_ids}
    scale_ratios_obs: dict[str, list[float]] = {sid: [] for sid in slot_ids}
    area_ratios_obs: dict[str, list[float]] = {sid: [] for sid in slot_ids}
    contours_obs: dict[str, list[tuple[HierarchyNode, float, float]]] = {
        sid: [] for sid in slot_ids
    }

    for graph in graphs:
        match_res = match_graph_to_archetype(graph, template, feature_config=f_cfg)
        root_node = graph.get_node(graph.root_node_id)
        root_area = compute_node_area(root_node)
        root_scale = math.sqrt(root_area)
        theta = match_res.aligned_root_angle_deg

        for node_id, slot_id in match_res.node_to_slot.items():
            node = graph.get_node(node_id)
            feat = extract_shape_feature_vector(
                node,
                f_cfg,
                descriptor_config=descriptor_config,
            )
            feat_obs[slot_id].append(feat)
            contours_obs[slot_id].append((node, theta, root_scale))

            if node.parent_id is None:
                root_offsets_obs[slot_id].append(np.zeros(2, dtype=np.float64))
                parent_offsets_obs[slot_id].append(np.zeros(2, dtype=np.float64))
                scale_ratios_obs[slot_id].append(1.0)
                area_ratios_obs[slot_id].append(1.0)
            else:
                parent_node = graph.get_node(node.parent_id)
                parent_area = compute_node_area(parent_node)
                parent_scale = math.sqrt(parent_area)
                node_area = compute_node_area(node)

                d_root = np.array(
                    [
                        [
                            node.pose.center.x - root_node.pose.center.x,
                            node.pose.center.y - root_node.pose.center.y,
                        ]
                    ],
                    dtype=np.float64,
                )
                r_root = rotate_points_xy(d_root, -theta)[0] / root_scale
                root_offsets_obs[slot_id].append(r_root)

                d_parent = np.array(
                    [
                        [
                            node.pose.center.x - parent_node.pose.center.x,
                            node.pose.center.y - parent_node.pose.center.y,
                        ]
                    ],
                    dtype=np.float64,
                )
                r_parent = rotate_points_xy(d_parent, -theta)[0] / parent_scale
                parent_offsets_obs[slot_id].append(r_parent)

                scale_ratios_obs[slot_id].append(math.sqrt(node_area / parent_area))
                area_ratios_obs[slot_id].append(node_area / parent_area)

    fitted_slots: dict[str, SlotPrototype] = {}
    for slot_id in slot_ids:
        t_slot = template.slots[slot_id]
        feats_list = feat_obs[slot_id]
        if not feats_list:
            msg = (
                f"Slot '{slot_id}' of archetype '{object_class}' had zero matched observations "
                "across training graphs."
            )
            raise ValueError(msg)

        feat_matrix = np.vstack(feats_list).astype(np.float64)
        floors = feature_sigma_floor(feat_matrix.shape[1], f_cfg, base_floor=s_cfg.sigma_floor)
        scorer = SlotStatisticalScorer.fit(feat_matrix, config=s_cfg, scale_floor=floors)

        root_off_arr = np.vstack(root_offsets_obs[slot_id]).astype(np.float64)
        parent_off_arr = np.vstack(parent_offsets_obs[slot_id]).astype(np.float64)
        mean_root_off = np.mean(root_off_arr, axis=0)
        mean_parent_off = np.mean(parent_off_arr, axis=0)
        drift_dists = np.linalg.norm(parent_off_arr - mean_parent_off, axis=1)

        scale_arr = np.asarray(scale_ratios_obs[slot_id], dtype=np.float64)
        area_arr = np.asarray(area_ratios_obs[slot_id], dtype=np.float64)

        # Pick the medoid sample contour closest to the slot feature mean to preserve crisp corners.
        mean_feat = np.mean(feat_matrix, axis=0)
        medoid_idx = int(np.argmin(np.linalg.norm(feat_matrix - mean_feat, axis=1)))
        medoid_node, medoid_theta, medoid_root_scale = contours_obs[slot_id][medoid_idx]
        canon_pts = canonicalize_contour_in_frame(
            medoid_node.contour_points,
            root_angle_deg=medoid_theta,
            root_scale=medoid_root_scale,
            num_points=64,
        )

        disparities: list[float] = []
        abs_rots: list[float] = []
        iso_votes = 0
        for obs_node, obs_theta, _ in contours_obs[slot_id]:
            _, abs_rot, _, disp, is_iso = compute_symmetry_aware_procrustes_metrics(
                obs_node.contour_points,
                canon_pts,
                root_angle_deg=obs_theta,
            )
            disparities.append(disp)
            abs_rots.append(abs_rot)
            if is_iso:
                iso_votes += 1

        is_isotropic = iso_votes > (len(contours_obs[slot_id]) // 2)
        disp_arr = np.asarray(disparities, dtype=np.float64)
        rot_arr = np.asarray(abs_rots, dtype=np.float64)

        fitted_slots[slot_id] = SlotPrototype(
            slot_id=slot_id,
            class_label=t_slot.class_label,
            parent_slot_id=t_slot.parent_slot_id,
            child_slot_ids=t_slot.child_slot_ids,
            depth=t_slot.depth,
            canonical_root_offset=Point2D(x=float(mean_root_off[0]), y=float(mean_root_off[1])),
            canonical_parent_offset=Point2D(
                x=float(mean_parent_off[0]),
                y=float(mean_parent_off[1]),
            ),
            nominal_drift_mean=float(np.mean(drift_dists)),
            nominal_drift_std=float(np.std(drift_dists)),
            mean_scale_ratio=float(np.mean(scale_arr)),
            std_scale_ratio=float(np.std(scale_arr)),
            mean_area_ratio=float(np.mean(area_arr)),
            canonical_contour_points=tuple(
                Point2D(x=float(pt[0]), y=float(pt[1])) for pt in canon_pts
            ),
            nominal_procrustes_mean=float(np.mean(disp_arr)),
            nominal_procrustes_std=float(np.std(disp_arr)),
            nominal_rot_mean_deg=float(np.mean(rot_arr)),
            nominal_rot_std_deg=float(np.std(rot_arr)),
            is_rotationally_isotropic=is_isotropic,
            scorer_params=scorer.parameters,
        )

    return ArchetypeReferenceModel(
        object_class=object_class,
        root_slot_id=template.root_slot_id,
        max_depth=template.max_depth,
        sample_count=len(graphs),
        slots=fitted_slots,
    )


def fit_reference_bank_from_graphs(
    graphs_by_class: Mapping[str, Sequence[HierarchyGraph]],
    *,
    templates_by_class: Mapping[str, HierarchyGraph] | None = None,
    extraction_config: ExtractionConfig | None = None,
    feature_config: ShapeFeatureConfig | None = None,
    scorer_config: StatisticalScorerConfig | None = None,
) -> NominalReferenceBank:
    """Fit a multi-class ``NominalReferenceBank`` from grouped ``HierarchyGraph`` lists."""
    if not graphs_by_class:
        msg = "graphs_by_class cannot be empty."
        raise ValueError(msg)

    e_cfg = extraction_config if extraction_config is not None else ExtractionConfig()
    f_cfg = feature_config if feature_config is not None else ShapeFeatureConfig()
    s_cfg = scorer_config if scorer_config is not None else StatisticalScorerConfig()

    archetypes: dict[str, ArchetypeReferenceModel] = {}
    for object_class in sorted(graphs_by_class.keys()):
        class_graphs = graphs_by_class[object_class]
        tpl = templates_by_class.get(object_class) if templates_by_class is not None else None
        archetypes[object_class] = fit_archetype_model(
            object_class,
            class_graphs,
            template_graph=tpl,
            feature_config=f_cfg,
            scorer_config=s_cfg,
            descriptor_config=e_cfg.descriptors,
        )

    return NominalReferenceBank(
        feature_config=f_cfg,
        scorer_config=s_cfg,
        extraction_config=e_cfg,
        archetypes=archetypes,
    )


def fit_reference_bank_from_dataset(
    dataset_dir: Path,
    *,
    splits: Sequence[DatasetSplit] = ("golden", "nominal_val"),
    extraction_config: ExtractionConfig | None = None,
    feature_config: ShapeFeatureConfig | None = None,
    scorer_config: StatisticalScorerConfig | None = None,
) -> NominalReferenceBank:
    """Extract nominal samples from ``dataset_dir`` and fit a ``NominalReferenceBank``."""
    e_cfg = extraction_config if extraction_config is not None else ExtractionConfig()
    graphs_by_class: dict[str, list[HierarchyGraph]] = {}
    templates_by_class: dict[str, HierarchyGraph] = {}
    golden_template_classes: set[str] = set()

    for split in splits:
        for sample in iter_dataset(dataset_dir, split=split):
            if sample.record.is_anomalous:
                continue
            obj_class = sample.record.assembly_type
            extracted = extract_hierarchy_graph(
                sample.image,
                source_image_id=sample.record.sample_id,
                object_class=obj_class,
                config=e_cfg,
            )
            graphs_by_class.setdefault(obj_class, []).append(extracted)
            if obj_class not in templates_by_class:
                templates_by_class[obj_class] = sample.record.expected_graph
                if split == "golden":
                    golden_template_classes.add(obj_class)
            elif split == "golden" and obj_class not in golden_template_classes:
                templates_by_class[obj_class] = sample.record.expected_graph
                golden_template_classes.add(obj_class)

    if not graphs_by_class:
        msg = f"No nominal samples found in '{dataset_dir}' for splits={tuple(splits)}."
        raise ValueError(msg)

    return fit_reference_bank_from_graphs(
        graphs_by_class,
        templates_by_class=templates_by_class,
        extraction_config=e_cfg,
        feature_config=feature_config,
        scorer_config=scorer_config,
    )


def save_reference_bank(bank: NominalReferenceBank, path: Path) -> None:
    """Serialize ``bank`` to pure UTF-8 JSON on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(bank.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_reference_bank(path: Path) -> NominalReferenceBank:
    """Load and validate a ``NominalReferenceBank`` from JSON on disk."""
    if not path.is_file():
        msg = f"Reference bank file not found: '{path}'."
        raise FileNotFoundError(msg)
    return NominalReferenceBank.model_validate_json(path.read_text(encoding="utf-8"))
