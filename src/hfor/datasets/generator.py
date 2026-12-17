"""Deterministic synthetic generator for golden and micro-anomalous assemblies."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.datasets.archetypes import (
    AssemblyArchetype,
    AssemblyType,
    NodeBlueprint,
    ShapeDefectKind,
    apply_shape_defect,
    build_local_polygon,
    get_archetype,
    list_archetypes,
)
from hfor.schema.dataset import (
    AnomalySpec,
    DatasetManifest,
    DatasetSplit,
    SampleIndexEntry,
    SampleRecord,
)
from hfor.schema.graph import (
    SCHEMA_VERSION,
    AnomalyFlag,
    AnomalySeverity,
    AnomalyType,
    BoundingBox,
    HierarchyGraph,
    HierarchyNode,
    OrientedPose,
    Point2D,
    RelativeGeometry,
    save_graph,
)

GENERATOR_VERSION: Final[str] = "1.0.0"

PASS1_ANOMALY_TYPES: Final[tuple[AnomalyType, ...]] = (
    AnomalyType.MISSING_CHILD,
    AnomalyType.EXTRA_CHILD,
    AnomalyType.SPATIAL_DRIFT,
    AnomalyType.ROTATION_SHIFT,
    AnomalyType.SCALE_SHIFT,
    AnomalyType.SHAPE_DEFECT,
)


class RenderConfig(BaseModel):
    """Rendering and global pose perturbation settings for synthetic samples."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image_size: int = Field(default=512, ge=256, le=2048)
    background_intensity: int = Field(default=20, ge=0, le=100)
    foreground_intensity: int = Field(default=235, ge=155, le=255)
    anti_alias: bool = False
    blur_sigma: float = Field(default=0.0, ge=0.0, le=3.0, allow_inf_nan=False)
    noise_std: float = Field(default=0.0, ge=0.0, le=25.0, allow_inf_nan=False)
    max_shift_px: float = Field(default=0.0, ge=0.0, le=30.0, allow_inf_nan=False)
    max_rotation_deg: float = Field(default=0.0, ge=0.0, le=180.0, allow_inf_nan=False)
    scale_range: tuple[float, float] = (1.0, 1.0)

    @model_validator(mode="after")
    def _validate_render_bounds(self) -> RenderConfig:
        min_scale, max_scale = self.scale_range
        if min_scale < 0.5 or max_scale > 1.25 or min_scale > max_scale:
            msg = f"scale_range must satisfy 0.5 <= min <= max <= 1.25, got {self.scale_range}."
            raise ValueError(msg)
        if self.foreground_intensity <= self.background_intensity + 20:
            msg = "foreground_intensity must exceed background_intensity by > 20."
            raise ValueError(msg)
        return self

    @classmethod
    def clean(cls, *, image_size: int = 512) -> RenderConfig:
        """Return an unperturbed, crisp binary-friendly render configuration."""
        return cls(image_size=image_size)

    @classmethod
    def nominal_jitter(cls, *, image_size: int = 512) -> RenderConfig:
        """Return a controlled nominal pose + imaging perturbation configuration."""
        return cls(
            image_size=image_size,
            anti_alias=True,
            blur_sigma=0.6,
            noise_std=3.0,
            max_shift_px=12.0,
            max_rotation_deg=15.0,
            scale_range=(0.90, 1.08),
        )


@dataclass(frozen=True)
class GeneratedSample:
    """In-memory or loaded synthetic sample image paired with its SampleRecord."""

    image: NDArray[np.uint8]
    record: SampleRecord


@dataclass(frozen=True)
class _PreparedNode:
    """Resolved geometric state for a single blueprint node before rendering."""

    blueprint: NodeBlueprint
    local_poly: NDArray[np.float64]
    unrotated_extents: tuple[float, float]
    effective_angle_deg: float
    canonical_area: float
    anomaly_flags: tuple[AnomalyFlag, ...]
    is_anomalous_region: bool


def _normalize_angle_deg(angle: float) -> float:
    """Wrap an angle in degrees into [-180.0, 180.0)."""
    return ((angle + 180.0) % 360.0) - 180.0


def _rotate_points(points: NDArray[np.float64], angle_deg: float) -> NDArray[np.float64]:
    """Rotate (N, 2) points around the origin by ``angle_deg`` degrees."""
    if abs(angle_deg) < 1e-12:
        return points.copy()
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    return points @ rot.T


def _polygon_area(points: NDArray[np.float64]) -> float:
    """Compute positive polygon area via the Shoelace formula."""
    x = points[:, 0]
    y = points[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return max(area, 1e-6)


def _polygon_bbox(points: NDArray[np.float64]) -> BoundingBox:
    """Compute the axis-aligned ``BoundingBox`` enclosing ``points``."""
    min_xy = np.min(points, axis=0)
    max_xy = np.max(points, axis=0)
    width = max(float(max_xy[0] - min_xy[0]), 1e-3)
    height = max(float(max_xy[1] - min_xy[1]), 1e-3)
    return BoundingBox(
        x=float(min_xy[0]),
        y=float(min_xy[1]),
        width=width,
        height=height,
    )


def _unrotated_extents(blueprint: NodeBlueprint) -> tuple[float, float]:
    """Compute bounding (width, height) in the node's own local frame."""
    unrotated = build_local_polygon(replace(blueprint, angle_deg=0.0))
    min_xy = np.min(unrotated, axis=0)
    max_xy = np.max(unrotated, axis=0)
    return (
        max(float(max_xy[0] - min_xy[0]), 1e-3),
        max(float(max_xy[1] - min_xy[1]), 1e-3),
    )


def _transform_points(
    points: NDArray[np.float64],
    *,
    canvas_scale: float,
    global_rot_deg: float,
    global_center: tuple[float, float],
) -> NDArray[np.float64]:
    """Transform canonical assembly points into image pixel coordinates."""
    scaled = points * canvas_scale
    rotated = _rotate_points(scaled, global_rot_deg)
    return rotated + np.array(global_center, dtype=np.float64)


def make_default_anomaly_spec(
    assembly_type: AssemblyType | str,
    anomaly_type: AnomalyType,
    *,
    severity: AnomalySeverity = AnomalySeverity.MODERATE,
) -> AnomalySpec:
    """Construct the canonical ``AnomalySpec`` for an archetype and anomaly type."""
    if anomaly_type not in PASS1_ANOMALY_TYPES:
        msg = f"AnomalyType '{anomaly_type}' is not a supported Pass 1 synthetic anomaly."
        raise ValueError(msg)
    archetype = get_archetype(assembly_type)
    target_slot = archetype.default_anomaly_targets[anomaly_type]
    return AnomalySpec(
        anomaly_type=anomaly_type,
        target_slot_id=target_slot,
        severity=severity,
    )


def _apply_anomaly_to_blueprints(
    archetype: AssemblyArchetype,
    anomaly_spec: AnomalySpec | None,
) -> tuple[
    list[NodeBlueprint],
    dict[str, NDArray[np.float64]],
    dict[str, tuple[float, float]],
    dict[str, list[AnomalyFlag]],
    list[AnomalyFlag],
    list[NodeBlueprint],
]:
    """Apply optional anomaly specification to archetype blueprints."""
    blueprints = list(archetype.nodes)
    local_polys: dict[str, NDArray[np.float64]] = {
        bp.slot_id: build_local_polygon(bp) for bp in blueprints
    }
    extents_map: dict[str, tuple[float, float]] = {
        bp.slot_id: _unrotated_extents(bp) for bp in blueprints
    }
    node_flags: dict[str, list[AnomalyFlag]] = {bp.slot_id: [] for bp in blueprints}
    summary_flags: list[AnomalyFlag] = []
    missing_blueprints: list[NodeBlueprint] = []

    if anomaly_spec is None:
        return (
            blueprints,
            local_polys,
            extents_map,
            node_flags,
            summary_flags,
            missing_blueprints,
        )

    target_id = anomaly_spec.target_slot_id
    atype = anomaly_spec.anomaly_type
    params = anomaly_spec.parameters

    if atype == AnomalyType.MISSING_CHILD:
        by_slot = {bp.slot_id: bp for bp in blueprints}
        if target_id not in by_slot:
            msg = f"Target slot '{target_id}' not found in '{archetype.assembly_type}'."
            raise ValueError(msg)
        target_bp = by_slot[target_id]
        if target_bp.parent_slot_id is None:
            msg = f"Cannot remove root slot '{target_id}' with MISSING_CHILD."
            raise ValueError(msg)

        # Remove target and any descendants rooted at target.
        removed_ids: set[str] = {target_id}
        changed = True
        while changed:
            changed = False
            for bp in blueprints:
                if bp.parent_slot_id in removed_ids and bp.slot_id not in removed_ids:
                    removed_ids.add(bp.slot_id)
                    changed = True

        missing_blueprints = [bp for bp in blueprints if bp.slot_id in removed_ids]
        blueprints = [bp for bp in blueprints if bp.slot_id not in removed_ids]
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.MISSING_CHILD,
            severity=anomaly_spec.severity,
            reason=(
                f"Expected child slot '{target_id}' is missing from parent "
                f"'{target_bp.parent_slot_id}'."
            ),
            target_slot_id=target_id,
            expected_value=1.0,
            observed_value=0.0,
            delta=-1.0,
        )
        node_flags[target_bp.parent_slot_id].append(flag)
        summary_flags.append(flag)
        return (
            blueprints,
            local_polys,
            extents_map,
            node_flags,
            summary_flags,
            missing_blueprints,
        )

    if atype == AnomalyType.EXTRA_CHILD:
        extra_bp = replace(archetype.extra_child_blueprint, slot_id=target_id)
        if any(bp.slot_id == target_id for bp in blueprints):
            msg = f"Extra child slot '{target_id}' collides with existing slot."
            raise ValueError(msg)
        blueprints.append(extra_bp)
        local_polys[extra_bp.slot_id] = build_local_polygon(extra_bp)
        extents_map[extra_bp.slot_id] = _unrotated_extents(extra_bp)
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.EXTRA_CHILD,
            severity=anomaly_spec.severity,
            reason=(
                f"Unexpected extra child '{target_id}' detected under '{extra_bp.parent_slot_id}'."
            ),
            target_slot_id=target_id,
            expected_value=0.0,
            observed_value=1.0,
            delta=1.0,
        )
        node_flags[extra_bp.slot_id] = [flag]
        summary_flags.append(flag)
        return (
            blueprints,
            local_polys,
            extents_map,
            node_flags,
            summary_flags,
            missing_blueprints,
        )

    target_idx = next((i for i, bp in enumerate(blueprints) if bp.slot_id == target_id), None)
    if target_idx is None:
        msg = f"Target slot '{target_id}' not found in '{archetype.assembly_type}'."
        raise ValueError(msg)
    target_bp = blueprints[target_idx]

    if atype == AnomalyType.SPATIAL_DRIFT:
        default_dx, default_dy = archetype.default_drift_offsets.get(target_id, (18.0, 8.0))
        dx = float(params.get("dx", default_dx))
        dy = float(params.get("dy", default_dy))
        updated_bp = replace(
            target_bp,
            center=(target_bp.center[0] + dx, target_bp.center[1] + dy),
        )
        blueprints[target_idx] = updated_bp
        drift_dist = math.hypot(dx, dy)
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.SPATIAL_DRIFT,
            severity=anomaly_spec.severity,
            reason=f"Slot '{target_id}' drifted by ({dx:+.1f}, {dy:+.1f}) canonical units.",
            target_slot_id=target_id,
            expected_value=0.0,
            observed_value=drift_dist,
            delta=drift_dist,
        )
        node_flags[target_id].append(flag)
        summary_flags.append(flag)
    elif atype == AnomalyType.ROTATION_SHIFT:
        angle_delta = float(params.get("angle_delta_deg", 32.0))
        updated_bp = replace(target_bp, angle_deg=target_bp.angle_deg + angle_delta)
        blueprints[target_idx] = updated_bp
        local_polys[target_id] = build_local_polygon(updated_bp)
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.ROTATION_SHIFT,
            severity=anomaly_spec.severity,
            reason=(
                f"Slot '{target_id}' rotated by {angle_delta:+.1f} deg from nominal orientation."
            ),
            target_slot_id=target_id,
            expected_value=target_bp.angle_deg,
            observed_value=updated_bp.angle_deg,
            delta=angle_delta,
        )
        node_flags[target_id].append(flag)
        summary_flags.append(flag)
    elif atype == AnomalyType.SCALE_SHIFT:
        scale_factor = float(params.get("scale_factor", 0.68))
        if scale_factor <= 0.35 or scale_factor >= 1.35:
            msg = f"scale_factor must be in (0.35, 1.35), got {scale_factor}."
            raise ValueError(msg)
        local_polys[target_id] = local_polys[target_id] * scale_factor
        w, h = extents_map[target_id]
        extents_map[target_id] = (w * scale_factor, h * scale_factor)
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.SCALE_SHIFT,
            severity=anomaly_spec.severity,
            reason=f"Slot '{target_id}' scaled by factor {scale_factor:.2f} from nominal size.",
            target_slot_id=target_id,
            expected_value=1.0,
            observed_value=scale_factor,
            delta=scale_factor - 1.0,
        )
        node_flags[target_id].append(flag)
        summary_flags.append(flag)
    elif atype == AnomalyType.SHAPE_DEFECT:
        raw_kind = str(params.get("defect_kind", "notch"))
        defect_kind: ShapeDefectKind
        if raw_kind == "notch":
            defect_kind = "notch"
        elif raw_kind == "burr":
            defect_kind = "burr"
        elif raw_kind == "squash":
            defect_kind = "squash"
        else:
            msg = f"Unsupported shape defect kind '{raw_kind}'."
            raise ValueError(msg)
        magnitude = float(params.get("magnitude", 0.35))
        deformed = apply_shape_defect(
            local_polys[target_id],
            defect_kind=defect_kind,
            magnitude=magnitude,
        )
        local_polys[target_id] = deformed
        unrot_deformed = _rotate_points(deformed, -target_bp.angle_deg)
        min_xy = np.min(unrot_deformed, axis=0)
        max_xy = np.max(unrot_deformed, axis=0)
        extents_map[target_id] = (
            max(float(max_xy[0] - min_xy[0]), 1e-3),
            max(float(max_xy[1] - min_xy[1]), 1e-3),
        )
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.SHAPE_DEFECT,
            severity=anomaly_spec.severity,
            reason=(
                f"Slot '{target_id}' exhibits '{defect_kind}' contour defect "
                f"(magnitude={magnitude:.2f})."
            ),
            target_slot_id=target_id,
            expected_value=0.0,
            observed_value=magnitude,
            delta=magnitude,
        )
        node_flags[target_id].append(flag)
        summary_flags.append(flag)
    else:
        msg = f"AnomalyType '{atype}' is not implemented in Pass 1 generator."
        raise ValueError(msg)

    return (
        blueprints,
        local_polys,
        extents_map,
        node_flags,
        summary_flags,
        missing_blueprints,
    )


def generate_sample(
    assembly_type: AssemblyType | str,
    *,
    seed: int = 0,
    split: DatasetSplit = "golden",
    anomaly_spec: AnomalySpec | None = None,
    render_config: RenderConfig | None = None,
    sample_id: str | None = None,
) -> GeneratedSample:
    """Deterministically synthesize a grayscale assembly image and ``SampleRecord``."""
    archetype = get_archetype(assembly_type)
    config = render_config if render_config is not None else RenderConfig.clean()
    rng = np.random.default_rng(seed)

    global_dx = (
        float(rng.uniform(-config.max_shift_px, config.max_shift_px))
        if config.max_shift_px > 0.0
        else 0.0
    )
    global_dy = (
        float(rng.uniform(-config.max_shift_px, config.max_shift_px))
        if config.max_shift_px > 0.0
        else 0.0
    )
    global_rot_deg = (
        float(rng.uniform(-config.max_rotation_deg, config.max_rotation_deg))
        if config.max_rotation_deg > 0.0
        else 0.0
    )
    min_scale, max_scale = config.scale_range
    global_scale = float(rng.uniform(min_scale, max_scale)) if max_scale > min_scale else min_scale

    canvas_scale = (config.image_size / 512.0) * global_scale
    global_center = (
        config.image_size / 2.0 + global_dx,
        config.image_size / 2.0 + global_dy,
    )

    (
        blueprints,
        local_polys,
        extents_map,
        node_flags,
        summary_flags,
        missing_blueprints,
    ) = _apply_anomaly_to_blueprints(archetype, anomaly_spec)

    # Sort strictly by depth so parent foregrounds render before child cutouts/islands.
    ordered_blueprints = sorted(blueprints, key=lambda bp: bp.depth)
    prepared: dict[str, _PreparedNode] = {}
    for bp in ordered_blueprints:
        lpoly = local_polys[bp.slot_id]
        flags = tuple(node_flags.get(bp.slot_id, ()))
        is_target_region = any(flag.anomaly_type != AnomalyType.MISSING_CHILD for flag in flags)
        prepared[bp.slot_id] = _PreparedNode(
            blueprint=bp,
            local_poly=lpoly,
            unrotated_extents=extents_map[bp.slot_id],
            effective_angle_deg=bp.angle_deg,
            canonical_area=_polygon_area(lpoly),
            anomaly_flags=flags,
            is_anomalous_region=is_target_region,
        )

    children_by_slot: dict[str, list[str]] = {bp.slot_id: [] for bp in ordered_blueprints}
    for bp in ordered_blueprints:
        if bp.parent_slot_id is not None:
            children_by_slot[bp.parent_slot_id].append(bp.slot_id)

    canvas: NDArray[np.uint8] = np.full(
        (config.image_size, config.image_size),
        fill_value=config.background_intensity,
        dtype=np.uint8,
    )
    line_type = cv2.LINE_AA if config.anti_alias else cv2.LINE_8

    resolved_sample_id = (
        sample_id if sample_id is not None else f"{archetype.assembly_type.value}_{split}_{seed}"
    )

    hierarchy_nodes: list[HierarchyNode] = []
    anomaly_regions: list[BoundingBox] = []
    root_node: HierarchyNode | None = None

    for bp in ordered_blueprints:
        prep = prepared[bp.slot_id]
        canonical_poly = prep.local_poly + np.array(bp.center, dtype=np.float64)
        img_poly = _transform_points(
            canonical_poly,
            canvas_scale=canvas_scale,
            global_rot_deg=global_rot_deg,
            global_center=global_center,
        )
        img_center_arr = _transform_points(
            np.array([bp.center], dtype=np.float64),
            canvas_scale=canvas_scale,
            global_rot_deg=global_rot_deg,
            global_center=global_center,
        )[0]

        fill_val = (
            config.foreground_intensity
            if bp.polarity == "foreground"
            else config.background_intensity
        )
        pts_i32 = np.rint(img_poly).astype(np.int32)
        cv2.fillPoly(
            canvas,
            [pts_i32],
            color=(float(fill_val),),
            lineType=line_type,
        )

        bbox = _polygon_bbox(img_poly)
        pose = OrientedPose(
            center=Point2D(x=float(img_center_arr[0]), y=float(img_center_arr[1])),
            width=prep.unrotated_extents[0] * canvas_scale,
            height=prep.unrotated_extents[1] * canvas_scale,
            angle_deg=_normalize_angle_deg(prep.effective_angle_deg + global_rot_deg),
        )

        if bp.parent_slot_id is None:
            rel_geom = RelativeGeometry(
                offset=Point2D(x=0.0, y=0.0),
                scale_ratio=1.0,
                orientation_delta_deg=0.0,
                area_ratio=1.0,
            )
        else:
            parent_prep = prepared[bp.parent_slot_id]
            parent_scale = math.sqrt(parent_prep.canonical_area)
            delta_vec = np.array(
                [
                    bp.center[0] - parent_prep.blueprint.center[0],
                    bp.center[1] - parent_prep.blueprint.center[1],
                ],
                dtype=np.float64,
            )
            aligned_delta = _rotate_points(
                delta_vec.reshape(1, 2),
                -parent_prep.effective_angle_deg,
            )[0]
            rel_geom = RelativeGeometry(
                offset=Point2D(
                    x=float(aligned_delta[0] / parent_scale),
                    y=float(aligned_delta[1] / parent_scale),
                ),
                scale_ratio=math.sqrt(prep.canonical_area / parent_prep.canonical_area),
                orientation_delta_deg=_normalize_angle_deg(
                    prep.effective_angle_deg - parent_prep.effective_angle_deg
                ),
                area_ratio=prep.canonical_area / parent_prep.canonical_area,
            )

        contour_pts = tuple(Point2D(x=float(pt[0]), y=float(pt[1])) for pt in img_poly)
        node = HierarchyNode(
            node_id=bp.slot_id,
            slot_id=bp.slot_id,
            class_label=bp.class_label,
            parent_id=bp.parent_slot_id,
            child_ids=tuple(children_by_slot[bp.slot_id]),
            depth=bp.depth,
            bbox=bbox,
            pose=pose,
            relative_geometry=rel_geom,
            contour_points=contour_pts,
            anomaly_flags=prep.anomaly_flags,
        )
        hierarchy_nodes.append(node)
        if node.parent_id is None:
            root_node = node
        if prep.is_anomalous_region:
            anomaly_regions.append(bbox)

    # Record expected bounding boxes of missing slots as localized anomaly regions.
    for missing_bp in missing_blueprints:
        missing_local = build_local_polygon(missing_bp)
        missing_canonical = missing_local + np.array(missing_bp.center, dtype=np.float64)
        missing_img = _transform_points(
            missing_canonical,
            canvas_scale=canvas_scale,
            global_rot_deg=global_rot_deg,
            global_center=global_center,
        )
        anomaly_regions.append(_polygon_bbox(missing_img))

    if config.blur_sigma > 0.0:
        blurred = cv2.GaussianBlur(
            canvas,
            (0, 0),
            sigmaX=config.blur_sigma,
            sigmaY=config.blur_sigma,
        )
        canvas = np.asarray(blurred, dtype=np.uint8)

    if config.noise_std > 0.0:
        noise = rng.normal(0.0, config.noise_std, size=canvas.shape)
        noisy = np.clip(canvas.astype(np.float64) + noise, 0.0, 255.0)
        canvas = np.rint(noisy).astype(np.uint8)

    if root_node is None:
        msg = f"Archetype '{archetype.assembly_type}' produced no root node."
        raise RuntimeError(msg)

    is_anomalous = len(summary_flags) > 0
    graph = HierarchyGraph(
        graph_id=f"graph_{resolved_sample_id}",
        schema_version=SCHEMA_VERSION,
        source_image_id=resolved_sample_id,
        image_width=config.image_size,
        image_height=config.image_size,
        object_class=archetype.assembly_type.value,
        root_node_id=root_node.node_id,
        canonical_frame=root_node.pose,
        nodes=tuple(hierarchy_nodes),
        is_anomalous=is_anomalous,
        anomaly_summary=tuple(summary_flags),
        metadata={
            "assembly_type": archetype.assembly_type.value,
            "seed": seed,
            "split": split,
            "generator_version": GENERATOR_VERSION,
        },
    )

    record = SampleRecord(
        sample_id=resolved_sample_id,
        schema_version=SCHEMA_VERSION,
        split=split,
        assembly_type=archetype.assembly_type.value,
        seed=seed,
        is_anomalous=is_anomalous,
        injected_anomalies=(anomaly_spec,) if anomaly_spec is not None else (),
        expected_graph=graph,
        anomaly_regions=tuple(anomaly_regions),
    )
    return GeneratedSample(image=canvas, record=record)


def generate_dataset(
    *,
    output_dir: Path | None = None,
    base_seed: int = 42,
    assembly_types: Sequence[AssemblyType | str] | None = None,
    golden_per_archetype: int = 3,
    nominal_per_archetype: int = 2,
    anomalies_per_type: int = 1,
    golden_config: RenderConfig | None = None,
    nominal_config: RenderConfig | None = None,
    anomaly_config: RenderConfig | None = None,
    dataset_name: str = "hfor_synthetic_v1",
) -> tuple[DatasetManifest, list[GeneratedSample]]:
    """Generate a deterministic multi-archetype dataset in memory and optionally on disk."""
    resolved_types = (
        tuple(AssemblyType(t) for t in assembly_types)
        if assembly_types is not None
        else list_archetypes()
    )
    g_cfg = golden_config if golden_config is not None else RenderConfig.clean()
    n_cfg = nominal_config if nominal_config is not None else RenderConfig.nominal_jitter()
    a_cfg = anomaly_config if anomaly_config is not None else RenderConfig.clean()

    samples: list[GeneratedSample] = []
    index_entries: list[SampleIndexEntry] = []
    golden_count = 0
    nominal_count = 0
    anomaly_count = 0
    next_seed = base_seed

    if output_dir is not None:
        (output_dir / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / "records").mkdir(parents=True, exist_ok=True)
        (output_dir / "graphs").mkdir(parents=True, exist_ok=True)

    for atype in resolved_types:
        for idx in range(golden_per_archetype):
            sample_id = f"{atype.value}_golden_{idx:03d}"
            sample = generate_sample(
                atype,
                seed=next_seed,
                split="golden",
                render_config=g_cfg,
                sample_id=sample_id,
            )
            samples.append(sample)
            golden_count += 1
            next_seed += 1

        for idx in range(nominal_per_archetype):
            sample_id = f"{atype.value}_nominal_val_{idx:03d}"
            sample = generate_sample(
                atype,
                seed=next_seed,
                split="nominal_val",
                render_config=n_cfg,
                sample_id=sample_id,
            )
            samples.append(sample)
            nominal_count += 1
            next_seed += 1

        for anomaly_type in PASS1_ANOMALY_TYPES:
            for idx in range(anomalies_per_type):
                spec = make_default_anomaly_spec(atype, anomaly_type)
                sample_id = f"{atype.value}_anomaly_{anomaly_type.value}_{idx:03d}"
                sample = generate_sample(
                    atype,
                    seed=next_seed,
                    split="anomaly_test",
                    anomaly_spec=spec,
                    render_config=a_cfg,
                    sample_id=sample_id,
                )
                samples.append(sample)
                anomaly_count += 1
                next_seed += 1

    if output_dir is not None:
        persisted_samples: list[GeneratedSample] = []
        for sample in samples:
            sid = sample.record.sample_id
            image_rel = f"images/{sid}.png"
            record_rel = f"records/{sid}.json"
            graph_rel = f"graphs/{sid}.json"

            img_path = output_dir / image_rel
            if not cv2.imwrite(str(img_path), sample.image):
                msg = f"Failed to write synthetic image to '{img_path}'."
                raise OSError(msg)

            save_graph(sample.record.expected_graph, output_dir / graph_rel)
            persisted_record = sample.record.model_copy(
                update={"image_relpath": image_rel, "graph_relpath": graph_rel}
            )
            (output_dir / record_rel).write_text(
                persisted_record.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            persisted_samples.append(GeneratedSample(image=sample.image, record=persisted_record))
            index_entries.append(
                SampleIndexEntry(
                    sample_id=sid,
                    split=persisted_record.split,
                    assembly_type=persisted_record.assembly_type,
                    seed=persisted_record.seed,
                    is_anomalous=persisted_record.is_anomalous,
                    anomaly_types=tuple(
                        spec.anomaly_type for spec in persisted_record.injected_anomalies
                    ),
                    image_relpath=image_rel,
                    record_relpath=record_rel,
                    graph_relpath=graph_rel,
                )
            )
        samples = persisted_samples
    else:
        for sample in samples:
            sid = sample.record.sample_id
            index_entries.append(
                SampleIndexEntry(
                    sample_id=sid,
                    split=sample.record.split,
                    assembly_type=sample.record.assembly_type,
                    seed=sample.record.seed,
                    is_anomalous=sample.record.is_anomalous,
                    anomaly_types=tuple(
                        spec.anomaly_type for spec in sample.record.injected_anomalies
                    ),
                    image_relpath=f"images/{sid}.png",
                    record_relpath=f"records/{sid}.json",
                    graph_relpath=f"graphs/{sid}.json",
                )
            )

    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        dataset_name=dataset_name,
        generator_version=GENERATOR_VERSION,
        base_seed=base_seed,
        assembly_types=tuple(atype.value for atype in resolved_types),
        sample_count=len(samples),
        golden_count=golden_count,
        nominal_val_count=nominal_count,
        anomaly_count=anomaly_count,
        samples=tuple(index_entries),
    )

    if output_dir is not None:
        (output_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    return manifest, samples
