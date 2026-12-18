"""Deterministic Pass 2 RGB synthetic dataset and multi-object scene generator."""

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
    AppearanceDefectKind,
    AssemblyArchetype,
    AssemblyType,
    BackgroundKind,
    ColorwayPalette,
    JepaMismatchKind,
    MaterialAppearance,
    NodeBlueprint,
    ShapeDefectKind,
    apply_shape_defect,
    build_local_polygon,
    get_archetype,
    get_colorway,
    list_archetypes,
)
from hfor.datasets.textures import (
    apply_camera_degradation,
    apply_lighting_and_vignette,
    composite_masked_node,
    inject_appearance_defect,
    render_background,
    render_surface_texture,
    resolve_jepa_mismatch_appearance,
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
    MetadataScalar,
    OrientedPose,
    Point2D,
    RelativeGeometry,
    save_graph,
)

GENERATOR_VERSION: Final[str] = "2.0.0"

PASS1_ANOMALY_TYPES: Final[tuple[AnomalyType, ...]] = (
    AnomalyType.MISSING_CHILD,
    AnomalyType.EXTRA_CHILD,
    AnomalyType.SPATIAL_DRIFT,
    AnomalyType.ROTATION_SHIFT,
    AnomalyType.SCALE_SHIFT,
    AnomalyType.SHAPE_DEFECT,
)

PASS2_ANOMALY_TYPES: Final[tuple[AnomalyType, ...]] = (
    AnomalyType.APPEARANCE_DEFECT,
    AnomalyType.JEPA_CONTEXT_MISMATCH,
)

ALL_SYNTHETIC_ANOMALY_TYPES: Final[tuple[AnomalyType, ...]] = (
    *PASS1_ANOMALY_TYPES,
    *PASS2_ANOMALY_TYPES,
)

DEFAULT_APPEARANCE_DEFECT_KINDS: Final[tuple[AppearanceDefectKind, ...]] = (
    "stain",
    "micro_scratch",
    "discoloration",
)

DEFAULT_JEPA_MISMATCH_KINDS: Final[tuple[JepaMismatchKind, ...]] = (
    "colorway_mismatch",
    "material_mismatch",
    "motif_swap",
)

_SEVERITY_SCALE_MAP: Final[dict[AnomalySeverity, float]] = {
    AnomalySeverity.SUBTLE: 0.65,
    AnomalySeverity.MODERATE: 1.0,
    AnomalySeverity.SEVERE: 1.45,
}

_SHAPE_DEFECT_MAGNITUDE_MAP: Final[dict[AnomalySeverity, float]] = {
    AnomalySeverity.SUBTLE: 0.22,
    AnomalySeverity.MODERATE: 0.35,
    AnomalySeverity.SEVERE: 0.42,
}


class RenderConfig(BaseModel):
    """Rendering, material, background, and perturbation settings for Pass 2 synthesis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image_size: int = Field(default=512, ge=256, le=2048)
    background_kind: BackgroundKind = "workbench_wood"
    background_pool: tuple[BackgroundKind, ...] | None = None
    colorway_id: str | None = None
    randomize_colorway: bool = False
    distractor_count: int = Field(default=8, ge=0, le=40)
    anti_alias: bool = True
    lighting_strength: float = Field(default=0.25, ge=0.0, le=1.0, allow_inf_nan=False)
    vignette_strength: float = Field(default=0.20, ge=0.0, le=1.0, allow_inf_nan=False)
    blur_sigma: float = Field(default=0.0, ge=0.0, le=3.0, allow_inf_nan=False)
    noise_std: float = Field(default=0.0, ge=0.0, le=25.0, allow_inf_nan=False)
    max_shift_px: float = Field(default=0.0, ge=0.0, le=36.0, allow_inf_nan=False)
    max_rotation_deg: float = Field(default=0.0, ge=0.0, le=180.0, allow_inf_nan=False)
    scale_range: tuple[float, float] = (1.0, 1.0)
    low_contrast_mode: bool = False

    @model_validator(mode="after")
    def _validate_render_bounds(self) -> RenderConfig:
        min_scale, max_scale = self.scale_range
        if min_scale < 0.5 or max_scale > 1.25 or min_scale > max_scale:
            msg = f"scale_range must satisfy 0.5 <= min <= max <= 1.25, got {self.scale_range}."
            raise ValueError(msg)
        if self.background_pool is not None and len(self.background_pool) == 0:
            msg = "background_pool must be non-empty when provided."
            raise ValueError(msg)
        return self

    @classmethod
    def clean(cls, *, image_size: int = 512) -> RenderConfig:
        """Return a minimal unperturbed clean-studio configuration."""
        return cls(
            image_size=image_size,
            background_kind="clean_studio",
            distractor_count=0,
            anti_alias=False,
            lighting_strength=0.0,
            vignette_strength=0.0,
        )

    @classmethod
    def nominal_textured(cls, *, image_size: int = 512) -> RenderConfig:
        """Return a textured, multi-colorway, lightly perturbed nominal configuration."""
        return cls(
            image_size=image_size,
            background_kind="workbench_wood",
            background_pool=(
                "workbench_wood",
                "concrete_speckle",
                "grid_mat",
                "cluttered_shapes",
            ),
            randomize_colorway=True,
            distractor_count=10,
            anti_alias=True,
            lighting_strength=0.32,
            vignette_strength=0.22,
            blur_sigma=0.35,
            noise_std=2.5,
            max_shift_px=12.0,
            max_rotation_deg=15.0,
            scale_range=(0.90, 1.08),
        )

    @classmethod
    def cluttered_stress(cls, *, image_size: int = 512) -> RenderConfig:
        """Return a high-clutter, low-contrast, blurred stress configuration (Pass 1 gap)."""
        return cls(
            image_size=image_size,
            background_kind="cluttered_shapes",
            randomize_colorway=True,
            distractor_count=14,
            anti_alias=True,
            lighting_strength=0.45,
            vignette_strength=0.30,
            blur_sigma=0.70,
            noise_std=4.0,
            max_shift_px=14.0,
            max_rotation_deg=20.0,
            scale_range=(0.88, 1.08),
            low_contrast_mode=True,
        )


@dataclass(frozen=True)
class GeneratedSample:
    """In-memory or loaded synthetic RGB sample paired with its ``SampleRecord``."""

    image: NDArray[np.uint8]
    record: SampleRecord


@dataclass(frozen=True)
class SceneObjectPlacement:
    """Resolved placement metadata for one object inside a multi-object scene."""

    assembly_type: AssemblyType
    seed: int
    center_xy: tuple[float, float]
    scale: float
    rotation_deg: float
    colorway_id: str
    anomaly_spec: AnomalySpec | None = None


@dataclass(frozen=True)
class GeneratedScene:
    """Multi-object cluttered RGB scene paired with per-object ``SampleRecord``s."""

    image: NDArray[np.uint8]
    scene_id: str
    background_kind: BackgroundKind
    objects: tuple[SampleRecord, ...]
    placements: tuple[SceneObjectPlacement, ...]


@dataclass(frozen=True)
class _PreparedNode:
    """Resolved geometric and appearance state for a single node before rasterization."""

    blueprint: NodeBlueprint
    local_poly: NDArray[np.float64]
    unrotated_extents: tuple[float, float]
    effective_angle_deg: float
    canonical_area: float
    anomaly_flags: tuple[AnomalyFlag, ...]
    is_geometry_anomaly_region: bool
    appearance_override: MaterialAppearance | None = None


@dataclass(frozen=True)
class _AnomalyPlan:
    """Complete result of applying an ``AnomalySpec`` to an archetype blueprint tree."""

    blueprints: list[NodeBlueprint]
    local_polys: dict[str, NDArray[np.float64]]
    extents_map: dict[str, tuple[float, float]]
    node_flags: dict[str, list[AnomalyFlag]]
    summary_flags: list[AnomalyFlag]
    missing_blueprints: list[NodeBlueprint]
    appearance_defect: tuple[str, AppearanceDefectKind, float] | None = None
    jepa_appearance_override: tuple[str, MaterialAppearance] | None = None


def _normalize_angle_deg(angle: float) -> float:
    """Wrap an angle in degrees into ``[-180.0, 180.0)``."""
    return ((angle + 180.0) % 360.0) - 180.0


def _rotate_points(points: NDArray[np.float64], angle_deg: float) -> NDArray[np.float64]:
    """Rotate ``(N, 2)`` points around the origin by ``angle_deg`` degrees."""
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
    """Compute bounding ``(width, height)`` in the node's own unrotated local frame."""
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


def _blend_rgb(
    fg: tuple[int, int, int],
    anchor: tuple[int, int, int],
    weight_to_anchor: float,
) -> tuple[int, int, int]:
    """Linearly pull ``fg`` RGB toward ``anchor`` for low-contrast stress synthesis."""
    w = max(0.0, min(1.0, weight_to_anchor))
    return (
        round(fg[0] * (1.0 - w) + anchor[0] * w),
        round(fg[1] * (1.0 - w) + anchor[1] * w),
        round(fg[2] * (1.0 - w) + anchor[2] * w),
    )


def _apply_low_contrast(
    appearance: MaterialAppearance,
    parent_appearance: MaterialAppearance,
) -> MaterialAppearance:
    """Reduce luminance/chromatic separation relative to the parent surface."""
    return MaterialAppearance(
        material=appearance.material,
        base_rgb=_blend_rgb(appearance.base_rgb, parent_appearance.base_rgb, 0.55),
        accent_rgb=_blend_rgb(appearance.accent_rgb, parent_appearance.accent_rgb, 0.55),
        texture_strength=appearance.texture_strength,
        bevel_strength=appearance.bevel_strength * 0.65,
    )


def _parse_shape_defect_kind(raw_kind: str) -> ShapeDefectKind:
    if raw_kind == "notch":
        return "notch"
    if raw_kind == "burr":
        return "burr"
    if raw_kind == "squash":
        return "squash"
    msg = f"Unsupported shape defect kind '{raw_kind}'."
    raise ValueError(msg)


def _parse_appearance_defect_kind(raw_kind: str) -> AppearanceDefectKind:
    if raw_kind == "stain":
        return "stain"
    if raw_kind == "micro_scratch":
        return "micro_scratch"
    if raw_kind == "discoloration":
        return "discoloration"
    msg = f"Unsupported appearance defect kind '{raw_kind}'."
    raise ValueError(msg)


def _parse_jepa_mismatch_kind(raw_kind: str) -> JepaMismatchKind:
    if raw_kind == "colorway_mismatch":
        return "colorway_mismatch"
    if raw_kind == "material_mismatch":
        return "material_mismatch"
    if raw_kind == "motif_swap":
        return "motif_swap"
    msg = f"Unsupported JEPA mismatch kind '{raw_kind}'."
    raise ValueError(msg)


def make_default_anomaly_spec(
    assembly_type: AssemblyType | str,
    anomaly_type: AnomalyType,
    *,
    severity: AnomalySeverity = AnomalySeverity.MODERATE,
    parameters: dict[str, MetadataScalar] | None = None,
) -> AnomalySpec:
    """Construct the canonical ``AnomalySpec`` for an archetype and Pass 1/Pass 2 anomaly."""
    if anomaly_type not in ALL_SYNTHETIC_ANOMALY_TYPES:
        msg = f"AnomalyType '{anomaly_type}' is not a supported synthetic anomaly."
        raise ValueError(msg)
    archetype = get_archetype(assembly_type)
    target_slot = archetype.default_anomaly_targets[anomaly_type]
    resolved_params: dict[str, MetadataScalar] = dict(parameters) if parameters is not None else {}

    if anomaly_type == AnomalyType.APPEARANCE_DEFECT and "defect_kind" not in resolved_params:
        resolved_params["defect_kind"] = "stain"
    elif (
        anomaly_type == AnomalyType.JEPA_CONTEXT_MISMATCH and "mismatch_kind" not in resolved_params
    ):
        resolved_params["mismatch_kind"] = "colorway_mismatch"

    return AnomalySpec(
        anomaly_type=anomaly_type,
        target_slot_id=target_slot,
        severity=severity,
        parameters=resolved_params,
    )


def _apply_anomaly_to_blueprints(
    archetype: AssemblyArchetype,
    active_colorway: ColorwayPalette,
    anomaly_spec: AnomalySpec | None,
) -> _AnomalyPlan:
    """Apply an optional Pass 1 or Pass 2 ``AnomalySpec`` to archetype blueprints."""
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
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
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
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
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
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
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
        blueprints[target_idx] = replace(
            target_bp,
            center=(target_bp.center[0] + dx, target_bp.center[1] + dy),
        )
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
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
        )

    if atype == AnomalyType.ROTATION_SHIFT:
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
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
        )

    if atype == AnomalyType.SCALE_SHIFT:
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
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
        )

    if atype == AnomalyType.SHAPE_DEFECT:
        defect_kind = _parse_shape_defect_kind(str(params.get("defect_kind", "notch")))
        default_mag = _SHAPE_DEFECT_MAGNITUDE_MAP[anomaly_spec.severity]
        magnitude = float(params.get("magnitude", default_mag))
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
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
        )

    if atype == AnomalyType.APPEARANCE_DEFECT:
        app_kind = _parse_appearance_defect_kind(str(params.get("defect_kind", "stain")))
        severity_scale = float(
            params.get("severity_scale", _SEVERITY_SCALE_MAP[anomaly_spec.severity])
        )
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.APPEARANCE_DEFECT,
            severity=anomaly_spec.severity,
            reason=(
                f"Slot '{target_id}' exhibits localized '{app_kind}' surface defect "
                f"(severity_scale={severity_scale:.2f})."
            ),
            target_slot_id=target_id,
            expected_value=0.0,
            observed_value=severity_scale,
            delta=severity_scale,
        )
        node_flags[target_id].append(flag)
        summary_flags.append(flag)
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
            appearance_defect=(target_id, app_kind, severity_scale),
        )

    if atype == AnomalyType.JEPA_CONTEXT_MISMATCH:
        mismatch_kind = _parse_jepa_mismatch_kind(
            str(params.get("mismatch_kind", "colorway_mismatch"))
        )
        if target_bp.parent_slot_id is None:
            msg = f"JEPA_CONTEXT_MISMATCH requires a child slot, got root '{target_id}'."
            raise ValueError(msg)

        if mismatch_kind == "motif_swap":
            swapped = archetype.motif_swap_candidates.get(target_id)
            if swapped is None:
                available = ", ".join(sorted(archetype.motif_swap_candidates.keys()))
                msg = (
                    f"No motif_swap candidate registered for slot '{target_id}' in "
                    f"'{archetype.assembly_type}'. Available: {available}."
                )
                raise ValueError(msg)
            blueprints[target_idx] = swapped
            local_polys[target_id] = build_local_polygon(swapped)
            extents_map[target_id] = _unrotated_extents(swapped)

        override_appearance = resolve_jepa_mismatch_appearance(
            archetype,
            active_colorway,
            blueprints[target_idx],
            mismatch_kind=mismatch_kind,
        )
        flag = AnomalyFlag(
            anomaly_type=AnomalyType.JEPA_CONTEXT_MISMATCH,
            severity=anomaly_spec.severity,
            reason=(
                f"Slot '{target_id}' violates parent '{target_bp.parent_slot_id}' context via "
                f"'{mismatch_kind}'."
            ),
            target_slot_id=target_id,
        )
        node_flags[target_id].append(flag)
        summary_flags.append(flag)
        return _AnomalyPlan(
            blueprints=blueprints,
            local_polys=local_polys,
            extents_map=extents_map,
            node_flags=node_flags,
            summary_flags=summary_flags,
            missing_blueprints=missing_blueprints,
            jepa_appearance_override=(target_id, override_appearance),
        )

    msg = f"Unsupported synthetic AnomalyType '{atype}'."
    raise ValueError(msg)


def _resolve_background_kind(
    config: RenderConfig,
    rng: np.random.Generator,
) -> BackgroundKind:
    if config.background_pool is not None:
        idx = int(rng.integers(0, len(config.background_pool)))
        return config.background_pool[idx]
    return config.background_kind


def _resolve_colorway(
    archetype: AssemblyArchetype,
    config: RenderConfig,
    rng: np.random.Generator,
) -> ColorwayPalette:
    if config.colorway_id is not None:
        return get_colorway(archetype, config.colorway_id)
    if config.randomize_colorway and len(archetype.colorways) > 1:
        idx = int(rng.integers(0, len(archetype.colorways)))
        return archetype.colorways[idx]
    return get_colorway(archetype, None)


def _render_assembly_onto_canvas(
    canvas: NDArray[np.uint8],
    *,
    archetype: AssemblyArchetype,
    active_colorway: ColorwayPalette,
    config: RenderConfig,
    canvas_scale: float,
    global_rot_deg: float,
    global_center: tuple[float, float],
    anomaly_spec: AnomalySpec | None,
    tex_rng: np.random.Generator,
    defect_rng: np.random.Generator,
) -> tuple[
    NDArray[np.uint8],
    list[HierarchyNode],
    HierarchyNode,
    list[AnomalyFlag],
    list[BoundingBox],
]:
    """Rasterize one textured assembly onto ``canvas`` and construct its ``HierarchyNode``s."""
    height, width = canvas.shape[:2]
    plan = _apply_anomaly_to_blueprints(archetype, active_colorway, anomaly_spec)
    ordered_blueprints = sorted(plan.blueprints, key=lambda bp: bp.depth)

    prepared: dict[str, _PreparedNode] = {}
    override_slot = (
        plan.jepa_appearance_override[0] if plan.jepa_appearance_override is not None else None
    )
    override_app = (
        plan.jepa_appearance_override[1] if plan.jepa_appearance_override is not None else None
    )

    for bp in ordered_blueprints:
        lpoly = plan.local_polys[bp.slot_id]
        flags = tuple(plan.node_flags.get(bp.slot_id, ()))
        is_geom_region = any(
            flag.anomaly_type not in (AnomalyType.MISSING_CHILD, AnomalyType.APPEARANCE_DEFECT)
            for flag in flags
        )
        app_override = override_app if bp.slot_id == override_slot else None
        prepared[bp.slot_id] = _PreparedNode(
            blueprint=bp,
            local_poly=lpoly,
            unrotated_extents=plan.extents_map[bp.slot_id],
            effective_angle_deg=bp.angle_deg,
            canonical_area=_polygon_area(lpoly),
            anomaly_flags=flags,
            is_geometry_anomaly_region=is_geom_region,
            appearance_override=app_override,
        )

    children_by_slot: dict[str, list[str]] = {bp.slot_id: [] for bp in ordered_blueprints}
    for bp in ordered_blueprints:
        if bp.parent_slot_id is not None:
            children_by_slot[bp.parent_slot_id].append(bp.slot_id)

    line_type = cv2.LINE_AA if config.anti_alias else cv2.LINE_8
    root_blueprint = next(bp for bp in ordered_blueprints if bp.parent_slot_id is None)
    parent_nominal_app = active_colorway.appearance_for_slot(root_blueprint)

    out_canvas = canvas.copy()
    node_masks: dict[str, NDArray[np.uint8]] = {}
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

        mask = np.zeros((height, width), dtype=np.uint8)
        pts_i32 = np.rint(img_poly).astype(np.int32)
        cv2.fillPoly(mask, [pts_i32], 255.0, lineType=line_type)
        node_masks[bp.slot_id] = mask

        appearance = (
            prep.appearance_override
            if prep.appearance_override is not None
            else active_colorway.appearance_for_slot(bp)
        )
        if config.low_contrast_mode and bp.parent_slot_id is not None:
            appearance = _apply_low_contrast(appearance, parent_nominal_app)

        texture = render_surface_texture(
            height,
            width,
            appearance=appearance,
            center_xy=(float(img_center_arr[0]), float(img_center_arr[1])),
            angle_deg=prep.effective_angle_deg + global_rot_deg,
            rng=tex_rng,
        )
        out_canvas = composite_masked_node(
            out_canvas,
            texture,
            mask,
            bevel_strength=appearance.bevel_strength,
            anti_alias=config.anti_alias,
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
        if prep.is_geometry_anomaly_region:
            anomaly_regions.append(bbox)

    if plan.appearance_defect is not None:
        target_slot, app_kind, severity_scale = plan.appearance_defect
        target_bp = next(bp for bp in ordered_blueprints if bp.slot_id == target_slot)
        visible_mask = node_masks[target_slot].copy()
        # Exclude higher-depth child overlays so surface defects remain unoccluded inside target.
        for other_bp in ordered_blueprints:
            if other_bp.depth > target_bp.depth:
                visible_mask[node_masks[other_bp.slot_id] > 0] = 0
        if not np.any(visible_mask > 0):
            visible_mask = node_masks[target_slot]

        out_canvas, defect_bbox = inject_appearance_defect(
            out_canvas,
            visible_mask,
            defect_kind=app_kind,
            severity_scale=severity_scale,
            rng=defect_rng,
        )
        anomaly_regions.append(defect_bbox)

    for missing_bp in plan.missing_blueprints:
        missing_local = build_local_polygon(missing_bp)
        missing_canonical = missing_local + np.array(missing_bp.center, dtype=np.float64)
        missing_img = _transform_points(
            missing_canonical,
            canvas_scale=canvas_scale,
            global_rot_deg=global_rot_deg,
            global_center=global_center,
        )
        anomaly_regions.append(_polygon_bbox(missing_img))

    if root_node is None:
        msg = f"Archetype '{archetype.assembly_type}' produced no root node."
        raise RuntimeError(msg)

    return out_canvas, hierarchy_nodes, root_node, plan.summary_flags, anomaly_regions


def generate_sample(
    assembly_type: AssemblyType | str,
    *,
    seed: int = 0,
    split: DatasetSplit = "golden",
    anomaly_spec: AnomalySpec | None = None,
    render_config: RenderConfig | None = None,
    sample_id: str | None = None,
) -> GeneratedSample:
    """Deterministically synthesize an RGB assembly image and ``SampleRecord``."""
    archetype = get_archetype(assembly_type)
    config = render_config if render_config is not None else RenderConfig.nominal_textured()

    # Independent child RNG streams guarantee APPEARANCE_DEFECT geometry & background invariance.
    seed_seq = np.random.SeedSequence(seed)
    pose_seed, bg_seed, tex_seed, defect_seed, cam_seed = seed_seq.spawn(5)
    pose_rng = np.random.default_rng(pose_seed)
    bg_rng = np.random.default_rng(bg_seed)
    tex_rng = np.random.default_rng(tex_seed)
    defect_rng = np.random.default_rng(defect_seed)
    cam_rng = np.random.default_rng(cam_seed)

    global_dx = (
        float(pose_rng.uniform(-config.max_shift_px, config.max_shift_px))
        if config.max_shift_px > 0.0
        else 0.0
    )
    global_dy = (
        float(pose_rng.uniform(-config.max_shift_px, config.max_shift_px))
        if config.max_shift_px > 0.0
        else 0.0
    )
    global_rot_deg = (
        float(pose_rng.uniform(-config.max_rotation_deg, config.max_rotation_deg))
        if config.max_rotation_deg > 0.0
        else 0.0
    )
    min_scale, max_scale = config.scale_range
    global_scale = (
        float(pose_rng.uniform(min_scale, max_scale)) if max_scale > min_scale else min_scale
    )

    bg_kind = _resolve_background_kind(config, pose_rng)
    active_colorway = _resolve_colorway(archetype, config, pose_rng)
    light_angle_deg = float(pose_rng.uniform(0.0, 360.0))

    canvas_scale = (config.image_size / 512.0) * global_scale
    global_center = (
        config.image_size / 2.0 + global_dx,
        config.image_size / 2.0 + global_dy,
    )

    canvas = render_background(
        config.image_size,
        config.image_size,
        background_kind=bg_kind,
        rng=bg_rng,
        distractor_count=config.distractor_count,
    )

    canvas, hierarchy_nodes, root_node, summary_flags, anomaly_regions = (
        _render_assembly_onto_canvas(
            canvas,
            archetype=archetype,
            active_colorway=active_colorway,
            config=config,
            canvas_scale=canvas_scale,
            global_rot_deg=global_rot_deg,
            global_center=global_center,
            anomaly_spec=anomaly_spec,
            tex_rng=tex_rng,
            defect_rng=defect_rng,
        )
    )

    canvas = apply_lighting_and_vignette(
        canvas,
        light_angle_deg=light_angle_deg,
        lighting_strength=config.lighting_strength,
        vignette_strength=config.vignette_strength,
    )
    canvas = apply_camera_degradation(
        canvas,
        blur_sigma=config.blur_sigma,
        noise_std=config.noise_std,
        rng=cam_rng,
    )

    resolved_sample_id = (
        sample_id if sample_id is not None else f"{archetype.assembly_type.value}_{split}_{seed}"
    )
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
            "colorway_id": active_colorway.colorway_id,
            "background_kind": bg_kind,
            "low_contrast_mode": config.low_contrast_mode,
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


def generate_multi_object_scene(
    assembly_specs: Sequence[tuple[AssemblyType | str, AnomalySpec | None]],
    *,
    seed: int = 100,
    scene_size: int = 896,
    render_config: RenderConfig | None = None,
    scene_id: str | None = None,
) -> GeneratedScene:
    """Synthesize a cluttered multi-object RGB scene with non-overlapping placements."""
    if not 1 <= len(assembly_specs) <= 4:
        msg = f"Expected 1 to 4 objects in multi-object scene, got {len(assembly_specs)}."
        raise ValueError(msg)

    base_cfg = render_config if render_config is not None else RenderConfig.nominal_textured()
    config = base_cfg.model_copy(update={"image_size": scene_size})
    seed_seq = np.random.SeedSequence(seed)
    layout_seed, bg_seed, cam_seed, *obj_seeds = seed_seq.spawn(3 + len(assembly_specs))
    layout_rng = np.random.default_rng(layout_seed)
    bg_rng = np.random.default_rng(bg_seed)
    cam_rng = np.random.default_rng(cam_seed)

    bg_kind = _resolve_background_kind(config, layout_rng)
    light_angle_deg = float(layout_rng.uniform(0.0, 360.0))
    canvas = render_background(
        scene_size,
        scene_size,
        background_kind=bg_kind,
        rng=bg_rng,
        distractor_count=max(config.distractor_count, 12),
    )

    quadrants: list[tuple[float, float]] = [
        (0.28 * scene_size, 0.28 * scene_size),
        (0.72 * scene_size, 0.28 * scene_size),
        (0.28 * scene_size, 0.72 * scene_size),
        (0.72 * scene_size, 0.72 * scene_size),
    ]
    if len(assembly_specs) == 1:
        anchors = [(0.5 * scene_size, 0.5 * scene_size)]
    elif len(assembly_specs) == 2:
        anchors = [(0.28 * scene_size, 0.5 * scene_size), (0.72 * scene_size, 0.5 * scene_size)]
    else:
        anchors = quadrants[: len(assembly_specs)]

    resolved_scene_id = scene_id if scene_id is not None else f"scene_{seed}"
    records: list[SampleRecord] = []
    placements: list[SceneObjectPlacement] = []

    obj_scale_base = (scene_size / 512.0) * (0.58 if len(assembly_specs) > 1 else 0.90)
    jitter_limit = 0.03 * scene_size

    for idx, (raw_atype, anomaly_spec) in enumerate(assembly_specs):
        archetype = get_archetype(raw_atype)
        obj_rng_seq = obj_seeds[idx]
        p_seed, t_seed, d_seed = obj_rng_seq.spawn(3)
        p_rng = np.random.default_rng(p_seed)
        t_rng = np.random.default_rng(t_seed)
        d_rng = np.random.default_rng(d_seed)

        ax, ay = anchors[idx]
        cx = ax + float(p_rng.uniform(-jitter_limit, jitter_limit))
        cy = ay + float(p_rng.uniform(-jitter_limit, jitter_limit))
        rot_deg = float(p_rng.uniform(-25.0, 25.0))
        rel_scale = float(p_rng.uniform(0.92, 1.06))
        canvas_scale = obj_scale_base * rel_scale
        colorway = _resolve_colorway(archetype, config, p_rng)

        canvas, hierarchy_nodes, root_node, summary_flags, anomaly_regions = (
            _render_assembly_onto_canvas(
                canvas,
                archetype=archetype,
                active_colorway=colorway,
                config=config,
                canvas_scale=canvas_scale,
                global_rot_deg=rot_deg,
                global_center=(cx, cy),
                anomaly_spec=anomaly_spec,
                tex_rng=t_rng,
                defect_rng=d_rng,
            )
        )

        obj_sample_id = f"{resolved_scene_id}_obj_{idx:02d}_{archetype.assembly_type.value}"
        is_anomalous = len(summary_flags) > 0
        split: DatasetSplit = "anomaly_test" if is_anomalous else "nominal_val"
        graph = HierarchyGraph(
            graph_id=f"graph_{obj_sample_id}",
            schema_version=SCHEMA_VERSION,
            source_image_id=resolved_scene_id,
            image_width=scene_size,
            image_height=scene_size,
            object_class=archetype.assembly_type.value,
            root_node_id=root_node.node_id,
            canonical_frame=root_node.pose,
            nodes=tuple(hierarchy_nodes),
            is_anomalous=is_anomalous,
            anomaly_summary=tuple(summary_flags),
            metadata={
                "scene_id": resolved_scene_id,
                "object_index": idx,
                "assembly_type": archetype.assembly_type.value,
                "colorway_id": colorway.colorway_id,
                "background_kind": bg_kind,
                "seed": seed,
                "generator_version": GENERATOR_VERSION,
            },
        )
        record = SampleRecord(
            sample_id=obj_sample_id,
            schema_version=SCHEMA_VERSION,
            split=split,
            assembly_type=archetype.assembly_type.value,
            seed=seed + idx,
            is_anomalous=is_anomalous,
            injected_anomalies=(anomaly_spec,) if anomaly_spec is not None else (),
            expected_graph=graph,
            anomaly_regions=tuple(anomaly_regions),
        )
        records.append(record)
        placements.append(
            SceneObjectPlacement(
                assembly_type=archetype.assembly_type,
                seed=seed + idx,
                center_xy=(cx, cy),
                scale=canvas_scale,
                rotation_deg=rot_deg,
                colorway_id=colorway.colorway_id,
                anomaly_spec=anomaly_spec,
            )
        )

    canvas = apply_lighting_and_vignette(
        canvas,
        light_angle_deg=light_angle_deg,
        lighting_strength=config.lighting_strength,
        vignette_strength=config.vignette_strength,
    )
    canvas = apply_camera_degradation(
        canvas,
        blur_sigma=config.blur_sigma,
        noise_std=config.noise_std,
        rng=cam_rng,
    )

    return GeneratedScene(
        image=canvas,
        scene_id=resolved_scene_id,
        background_kind=bg_kind,
        objects=tuple(records),
        placements=tuple(placements),
    )


def write_dataset_to_disk(
    samples: Sequence[GeneratedSample],
    *,
    output_dir: Path,
    base_seed: int,
    assembly_types: Sequence[str],
    dataset_name: str = "hfor_pass2_synthetic",
) -> tuple[DatasetManifest, list[GeneratedSample]]:
    """Persist ``samples`` as RGB PNGs, JSON records/graphs, and ``manifest.json``."""
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "records").mkdir(parents=True, exist_ok=True)
    (output_dir / "graphs").mkdir(parents=True, exist_ok=True)

    persisted_samples: list[GeneratedSample] = []
    index_entries: list[SampleIndexEntry] = []
    golden_count = 0
    nominal_count = 0
    anomaly_count = 0

    for sample in samples:
        sid = sample.record.sample_id
        image_rel = f"images/{sid}.png"
        record_rel = f"records/{sid}.json"
        graph_rel = f"graphs/{sid}.json"

        img_path = output_dir / image_rel
        # Convert internal RGB uint8 convention to OpenCV BGR strictly at disk I/O boundary.
        bgr_image = cv2.cvtColor(sample.image, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(img_path), bgr_image):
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
        if persisted_record.split == "golden":
            golden_count += 1
        elif persisted_record.split == "nominal_val":
            nominal_count += 1
        else:
            anomaly_count += 1

    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        dataset_name=dataset_name,
        generator_version=GENERATOR_VERSION,
        base_seed=base_seed,
        assembly_types=tuple(assembly_types),
        sample_count=len(persisted_samples),
        golden_count=golden_count,
        nominal_val_count=nominal_count,
        anomaly_count=anomaly_count,
        samples=tuple(index_entries),
    )
    (output_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest, persisted_samples


def generate_dataset(
    *,
    output_dir: Path | None = None,
    base_seed: int = 42,
    assembly_types: Sequence[AssemblyType | str] | None = None,
    golden_per_archetype: int = 3,
    nominal_per_archetype: int = 2,
    anomalies_per_type: int = 1,
    include_pass1_anomalies: bool = True,
    include_pass2_anomalies: bool = True,
    golden_config: RenderConfig | None = None,
    nominal_config: RenderConfig | None = None,
    anomaly_config: RenderConfig | None = None,
    dataset_name: str = "hfor_pass2_synthetic",
) -> tuple[DatasetManifest, list[GeneratedSample]]:
    """Generate a deterministic Pass 2 RGB dataset in memory and optionally write to disk."""
    resolved_types = (
        tuple(AssemblyType(t) for t in assembly_types)
        if assembly_types is not None
        else list_archetypes()
    )
    g_cfg = golden_config if golden_config is not None else RenderConfig.nominal_textured()
    n_cfg = nominal_config if nominal_config is not None else RenderConfig.nominal_textured()
    a_cfg = anomaly_config if anomaly_config is not None else RenderConfig.nominal_textured()

    samples: list[GeneratedSample] = []
    golden_count = 0
    nominal_count = 0
    anomaly_count = 0
    next_seed = base_seed

    for atype in resolved_types:
        for idx in range(golden_per_archetype):
            sample_id = f"{atype.value}_golden_{idx:03d}"
            samples.append(
                generate_sample(
                    atype,
                    seed=next_seed,
                    split="golden",
                    render_config=g_cfg,
                    sample_id=sample_id,
                )
            )
            golden_count += 1
            next_seed += 1

        for idx in range(nominal_per_archetype):
            sample_id = f"{atype.value}_nominal_val_{idx:03d}"
            samples.append(
                generate_sample(
                    atype,
                    seed=next_seed,
                    split="nominal_val",
                    render_config=n_cfg,
                    sample_id=sample_id,
                )
            )
            nominal_count += 1
            next_seed += 1

        if include_pass1_anomalies:
            for anomaly_type in PASS1_ANOMALY_TYPES:
                for idx in range(anomalies_per_type):
                    spec = make_default_anomaly_spec(atype, anomaly_type)
                    sample_id = f"{atype.value}_anomaly_{anomaly_type.value}_{idx:03d}"
                    samples.append(
                        generate_sample(
                            atype,
                            seed=next_seed,
                            split="anomaly_test",
                            anomaly_spec=spec,
                            render_config=a_cfg,
                            sample_id=sample_id,
                        )
                    )
                    anomaly_count += 1
                    next_seed += 1

        if include_pass2_anomalies:
            for idx in range(anomalies_per_type):
                for defect_kind in DEFAULT_APPEARANCE_DEFECT_KINDS:
                    spec = make_default_anomaly_spec(
                        atype,
                        AnomalyType.APPEARANCE_DEFECT,
                        parameters={"defect_kind": defect_kind},
                    )
                    sample_id = f"{atype.value}_anomaly_appearance_{defect_kind}_{idx:03d}"
                    samples.append(
                        generate_sample(
                            atype,
                            seed=next_seed,
                            split="anomaly_test",
                            anomaly_spec=spec,
                            render_config=a_cfg,
                            sample_id=sample_id,
                        )
                    )
                    anomaly_count += 1
                    next_seed += 1

                for mismatch_kind in DEFAULT_JEPA_MISMATCH_KINDS:
                    spec = make_default_anomaly_spec(
                        atype,
                        AnomalyType.JEPA_CONTEXT_MISMATCH,
                        parameters={"mismatch_kind": mismatch_kind},
                    )
                    sample_id = f"{atype.value}_anomaly_jepa_{mismatch_kind}_{idx:03d}"
                    samples.append(
                        generate_sample(
                            atype,
                            seed=next_seed,
                            split="anomaly_test",
                            anomaly_spec=spec,
                            render_config=a_cfg,
                            sample_id=sample_id,
                        )
                    )
                    anomaly_count += 1
                    next_seed += 1

    if output_dir is not None:
        return write_dataset_to_disk(
            samples,
            output_dir=output_dir,
            base_seed=base_seed,
            assembly_types=tuple(atype.value for atype in resolved_types),
            dataset_name=dataset_name,
        )

    index_entries = [
        SampleIndexEntry(
            sample_id=sample.record.sample_id,
            split=sample.record.split,
            assembly_type=sample.record.assembly_type,
            seed=sample.record.seed,
            is_anomalous=sample.record.is_anomalous,
            anomaly_types=tuple(spec.anomaly_type for spec in sample.record.injected_anomalies),
            image_relpath=f"images/{sample.record.sample_id}.png",
            record_relpath=f"records/{sample.record.sample_id}.json",
            graph_relpath=f"graphs/{sample.record.sample_id}.json",
        )
        for sample in samples
    ]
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
    return manifest, samples


def generate_dataset_splits(
    *,
    output_dir: Path | None = None,
    base_seed: int = 42,
    assembly_types: Sequence[AssemblyType | str] | None = None,
    golden_per_archetype: int = 3,
    nominal_per_archetype: int = 2,
    anomalies_per_type: int = 1,
    include_pass1_anomalies: bool = True,
    include_pass2_anomalies: bool = True,
    golden_config: RenderConfig | None = None,
    nominal_config: RenderConfig | None = None,
    anomaly_config: RenderConfig | None = None,
    dataset_name: str = "hfor_pass2_synthetic",
) -> tuple[DatasetManifest, list[GeneratedSample]]:
    """Alias for ``generate_dataset`` providing explicit split-generation naming."""
    return generate_dataset(
        output_dir=output_dir,
        base_seed=base_seed,
        assembly_types=assembly_types,
        golden_per_archetype=golden_per_archetype,
        nominal_per_archetype=nominal_per_archetype,
        anomalies_per_type=anomalies_per_type,
        include_pass1_anomalies=include_pass1_anomalies,
        include_pass2_anomalies=include_pass2_anomalies,
        golden_config=golden_config,
        nominal_config=nominal_config,
        anomaly_config=anomaly_config,
        dataset_name=dataset_name,
    )
