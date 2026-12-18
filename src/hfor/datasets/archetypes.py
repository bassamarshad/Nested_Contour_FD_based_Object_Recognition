"""Deterministic depth-2 assembly archetypes, material colorways, and defect primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from hfor.schema.graph import AnomalyType

ShapeDefectKind = Literal["notch", "burr", "squash"]
NodePolarity = Literal["foreground", "cutout"]
SurfaceMaterialKind = Literal[
    "brushed_metal",
    "anodized_grain",
    "powder_coat",
    "matte_enamel",
    "machined_radial",
]
BackgroundKind = Literal[
    "workbench_wood",
    "concrete_speckle",
    "grid_mat",
    "cluttered_shapes",
    "clean_studio",
]
AppearanceDefectKind = Literal["stain", "micro_scratch", "discoloration"]
JepaMismatchKind = Literal["colorway_mismatch", "material_mismatch", "motif_swap"]


class AssemblyType(StrEnum):
    """Supported synthetic depth-2 assembly archetypes."""

    OCTAGONAL_SIGN = "octagonal_sign"
    CIRCULAR_BADGE = "circular_badge"
    RECTANGULAR_PLATE = "rectangular_plate"


class ShapeKind(StrEnum):
    """Primitive 2D contour shapes used by assembly node blueprints."""

    REGULAR_POLYGON = "regular_polygon"
    CIRCLE = "circle"
    RECTANGLE = "rectangle"
    CHAMFERED_RECT = "chamfered_rect"
    DIAMOND = "diamond"
    STAR = "star"


@dataclass(frozen=True)
class NodeBlueprint:
    """Blueprint specification for a single node in a synthetic assembly."""

    slot_id: str
    class_label: str
    parent_slot_id: str | None
    depth: int
    polarity: NodePolarity
    shape_kind: ShapeKind
    center: tuple[float, float]
    angle_deg: float = 0.0
    radius: float | None = None
    inner_radius: float | None = None
    sides: int | None = None
    width: float | None = None
    height: float | None = None
    chamfer: float = 0.0


@dataclass(frozen=True)
class MaterialAppearance:
    """Procedural surface material and RGB appearance parameters for a node."""

    material: SurfaceMaterialKind
    base_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    texture_strength: float = 0.14
    bevel_strength: float = 0.10


@dataclass(frozen=True)
class ColorwayPalette:
    """Nominal multi-tier colorway mapping assembly depth/polarity to materials."""

    colorway_id: str
    description: str
    parent_appearance: MaterialAppearance
    cutout_appearance: MaterialAppearance
    emblem_appearance: MaterialAppearance
    slot_overrides: dict[str, MaterialAppearance] = field(default_factory=dict)

    def appearance_for_slot(self, blueprint: NodeBlueprint) -> MaterialAppearance:
        """Resolve the nominal ``MaterialAppearance`` for ``blueprint``."""
        if blueprint.slot_id in self.slot_overrides:
            return self.slot_overrides[blueprint.slot_id]
        if blueprint.depth == 0:
            return self.parent_appearance
        if blueprint.polarity == "cutout":
            return self.cutout_appearance
        return self.emblem_appearance


@dataclass(frozen=True)
class AssemblyArchetype:
    """Complete depth-2 blueprint, colorways, and anomaly defaults for an archetype."""

    assembly_type: AssemblyType
    nodes: tuple[NodeBlueprint, ...]
    extra_child_blueprint: NodeBlueprint
    default_anomaly_targets: dict[AnomalyType, str]
    default_drift_offsets: dict[str, tuple[float, float]]
    colorways: tuple[ColorwayPalette, ...]
    motif_swap_candidates: dict[str, NodeBlueprint]


def _rotate_points(points: NDArray[np.float64], angle_deg: float) -> NDArray[np.float64]:
    """Rotate (N, 2) points around the origin by ``angle_deg`` degrees."""
    if abs(angle_deg) < 1e-12:
        return points.copy()
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
    return np.asarray(points @ rot.T, dtype=np.float64)


def build_local_polygon(blueprint: NodeBlueprint) -> NDArray[np.float64]:
    """Build a (N, 2) float64 polygon centered at (0, 0) in canonical orientation."""
    kind = blueprint.shape_kind

    if kind in (ShapeKind.REGULAR_POLYGON, ShapeKind.CIRCLE):
        if blueprint.radius is None:
            msg = f"Node '{blueprint.slot_id}' ({kind}) requires radius."
            raise ValueError(msg)
        default_sides = 48 if kind == ShapeKind.CIRCLE else 6
        sides = blueprint.sides if blueprint.sides is not None else default_sides
        angles = np.linspace(0.0, 2.0 * math.pi, num=sides, endpoint=False, dtype=np.float64)
        pts = np.column_stack(
            (blueprint.radius * np.cos(angles), blueprint.radius * np.sin(angles))
        )
        return _rotate_points(pts, blueprint.angle_deg)

    if kind == ShapeKind.RECTANGLE:
        if blueprint.width is None or blueprint.height is None:
            msg = f"Node '{blueprint.slot_id}' (rectangle) requires width and height."
            raise ValueError(msg)
        hw = blueprint.width / 2.0
        hh = blueprint.height / 2.0
        pts = np.array(
            [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]],
            dtype=np.float64,
        )
        return _rotate_points(pts, blueprint.angle_deg)

    if kind == ShapeKind.CHAMFERED_RECT:
        if blueprint.width is None or blueprint.height is None:
            msg = f"Node '{blueprint.slot_id}' (chamfered_rect) requires width and height."
            raise ValueError(msg)
        hw = blueprint.width / 2.0
        hh = blueprint.height / 2.0
        c = min(blueprint.chamfer, hw * 0.45, hh * 0.45)
        pts = np.array(
            [
                [-hw + c, -hh],
                [hw - c, -hh],
                [hw, -hh + c],
                [hw, hh - c],
                [hw - c, hh],
                [-hw + c, hh],
                [-hw, hh - c],
                [-hw, -hh + c],
            ],
            dtype=np.float64,
        )
        return _rotate_points(pts, blueprint.angle_deg)

    if kind == ShapeKind.DIAMOND:
        if blueprint.radius is None:
            msg = f"Node '{blueprint.slot_id}' (diamond) requires radius."
            raise ValueError(msg)
        r = blueprint.radius
        pts = np.array(
            [[0.0, -r], [r, 0.0], [0.0, r], [-r, 0.0]],
            dtype=np.float64,
        )
        return _rotate_points(pts, blueprint.angle_deg)

    if kind == ShapeKind.STAR:
        if blueprint.radius is None or blueprint.inner_radius is None:
            msg = f"Node '{blueprint.slot_id}' (star) requires radius and inner_radius."
            raise ValueError(msg)
        points_count = blueprint.sides if blueprint.sides is not None else 4
        total_vertices = 2 * points_count
        angles = np.linspace(
            0.0,
            2.0 * math.pi,
            num=total_vertices,
            endpoint=False,
            dtype=np.float64,
        )
        radii = np.array(
            [
                blueprint.radius if idx % 2 == 0 else blueprint.inner_radius
                for idx in range(total_vertices)
            ],
            dtype=np.float64,
        )
        pts = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
        return _rotate_points(pts, blueprint.angle_deg)

    msg = f"Unsupported shape kind: {kind}"
    raise ValueError(msg)


def apply_shape_defect(
    local_poly: NDArray[np.float64],
    defect_kind: ShapeDefectKind = "notch",
    magnitude: float = 0.35,
) -> NDArray[np.float64]:
    """Inject a non-self-intersecting geometric defect into a local polygon."""
    if local_poly.ndim != 2 or local_poly.shape[1] != 2 or local_poly.shape[0] < 3:
        msg = "local_poly must have shape (N, 2) with N >= 3."
        raise ValueError(msg)
    if magnitude <= 0.0:
        msg = f"magnitude must be positive, got {magnitude}."
        raise ValueError(msg)

    if defect_kind == "squash":
        scale_x = 1.0 + min(magnitude, 0.45)
        scale_y = 1.0 / scale_x
        out = local_poly.copy()
        out[:, 0] *= scale_x
        out[:, 1] *= scale_y
        return out

    # Locate the longest edge so notches/burrs remain well separated from corners.
    n_verts = local_poly.shape[0]
    next_verts = np.roll(local_poly, shift=-1, axis=0)
    edge_vecs = next_verts - local_poly
    edge_lengths = np.linalg.norm(edge_vecs, axis=1)
    longest_idx = int(np.argmax(edge_lengths))

    p0 = local_poly[longest_idx]
    p1 = local_poly[(longest_idx + 1) % n_verts]
    edge_vec = p1 - p0
    edge_len = float(np.linalg.norm(edge_vec))
    if edge_len < 1e-6:
        return local_poly.copy()

    midpoint = 0.5 * (p0 + p1)
    centroid = np.mean(local_poly, axis=0)
    normal = np.array([-edge_vec[1], edge_vec[0]], dtype=np.float64) / edge_len
    to_centroid = centroid - midpoint
    if float(np.dot(normal, to_centroid)) < 0.0:
        normal = -normal

    dist_to_centroid = max(float(np.linalg.norm(to_centroid)), 1.0)
    clamped_mag = min(magnitude, 0.40)

    p_a = p0 + 0.30 * edge_vec
    p_b = p0 + 0.70 * edge_vec

    if defect_kind == "notch":
        inward_depth = clamped_mag * dist_to_centroid
        p_tip = midpoint + inward_depth * normal
    elif defect_kind == "burr":
        outward_height = clamped_mag * 0.45 * dist_to_centroid
        p_tip = midpoint - outward_height * normal
    else:
        msg = f"Unsupported shape defect kind: {defect_kind}"
        raise ValueError(msg)

    prefix = local_poly[: longest_idx + 1]
    suffix = local_poly[longest_idx + 1 :]
    inserted = np.vstack((p_a, p_tip, p_b))
    return np.asarray(np.vstack((prefix, inserted, suffix)), dtype=np.float64)


_OCTAGONAL_SIGN = AssemblyArchetype(
    assembly_type=AssemblyType.OCTAGONAL_SIGN,
    nodes=(
        NodeBlueprint(
            slot_id="outer_octagon",
            class_label="sign_body",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, 0.0),
            angle_deg=22.5,
            radius=165.0,
            sides=8,
        ),
        NodeBlueprint(
            slot_id="inner_field",
            class_label="inner_cutout",
            parent_slot_id="outer_octagon",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, 0.0),
            angle_deg=22.5,
            radius=112.0,
            sides=8,
        ),
        NodeBlueprint(
            slot_id="top_mount_hole",
            class_label="mount_hole",
            parent_slot_id="outer_octagon",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.CIRCLE,
            center=(0.0, -128.0),
            radius=11.0,
            sides=36,
        ),
        NodeBlueprint(
            slot_id="bottom_mount_hole",
            class_label="mount_hole",
            parent_slot_id="outer_octagon",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.CIRCLE,
            center=(0.0, 128.0),
            radius=11.0,
            sides=36,
        ),
        NodeBlueprint(
            slot_id="center_bar",
            class_label="center_bar",
            parent_slot_id="inner_field",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.RECTANGLE,
            center=(0.0, 0.0),
            width=110.0,
            height=24.0,
        ),
        NodeBlueprint(
            slot_id="upper_emblem",
            class_label="triangle_emblem",
            parent_slot_id="inner_field",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, -54.0),
            angle_deg=-90.0,
            radius=22.0,
            sides=3,
        ),
        NodeBlueprint(
            slot_id="lower_emblem",
            class_label="diamond_emblem",
            parent_slot_id="inner_field",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.DIAMOND,
            center=(0.0, 54.0),
            radius=22.0,
        ),
    ),
    extra_child_blueprint=NodeBlueprint(
        slot_id="extra_left_hole",
        class_label="mount_hole",
        parent_slot_id="outer_octagon",
        depth=1,
        polarity="cutout",
        shape_kind=ShapeKind.CIRCLE,
        center=(-128.0, 0.0),
        radius=11.0,
        sides=36,
    ),
    default_anomaly_targets={
        AnomalyType.MISSING_CHILD: "top_mount_hole",
        AnomalyType.EXTRA_CHILD: "extra_left_hole",
        AnomalyType.SPATIAL_DRIFT: "upper_emblem",
        AnomalyType.ROTATION_SHIFT: "upper_emblem",
        AnomalyType.SCALE_SHIFT: "lower_emblem",
        AnomalyType.SHAPE_DEFECT: "center_bar",
        AnomalyType.APPEARANCE_DEFECT: "center_bar",
        AnomalyType.JEPA_CONTEXT_MISMATCH: "upper_emblem",
    },
    default_drift_offsets={
        "upper_emblem": (22.0, -8.0),
        "lower_emblem": (-20.0, 8.0),
        "center_bar": (14.0, 10.0),
        "top_mount_hole": (16.0, 0.0),
        "bottom_mount_hole": (-16.0, 0.0),
    },
    colorways=(
        ColorwayPalette(
            colorway_id="safety_crimson",
            description="Powder-coated crimson sign with cream enamel cutout and dark emblems.",
            parent_appearance=MaterialAppearance(
                material="powder_coat",
                base_rgb=(186, 36, 42),
                accent_rgb=(214, 62, 68),
                texture_strength=0.14,
                bevel_strength=0.12,
            ),
            cutout_appearance=MaterialAppearance(
                material="matte_enamel",
                base_rgb=(238, 234, 224),
                accent_rgb=(216, 210, 198),
                texture_strength=0.09,
                bevel_strength=0.08,
            ),
            emblem_appearance=MaterialAppearance(
                material="anodized_grain",
                base_rgb=(28, 36, 48),
                accent_rgb=(52, 64, 82),
                texture_strength=0.14,
                bevel_strength=0.10,
            ),
        ),
        ColorwayPalette(
            colorway_id="industrial_cobalt",
            description="Anodized cobalt sign with brushed steel field and amber emblems.",
            parent_appearance=MaterialAppearance(
                material="anodized_grain",
                base_rgb=(32, 78, 152),
                accent_rgb=(56, 108, 184),
                texture_strength=0.15,
                bevel_strength=0.11,
            ),
            cutout_appearance=MaterialAppearance(
                material="brushed_metal",
                base_rgb=(214, 222, 230),
                accent_rgb=(186, 196, 206),
                texture_strength=0.16,
                bevel_strength=0.10,
            ),
            emblem_appearance=MaterialAppearance(
                material="powder_coat",
                base_rgb=(220, 138, 32),
                accent_rgb=(242, 168, 62),
                texture_strength=0.13,
                bevel_strength=0.10,
            ),
        ),
        ColorwayPalette(
            colorway_id="hazard_amber",
            description="Matte amber sign with dark charcoal cutout and machined silver emblems.",
            parent_appearance=MaterialAppearance(
                material="matte_enamel",
                base_rgb=(224, 164, 28),
                accent_rgb=(244, 192, 62),
                texture_strength=0.11,
                bevel_strength=0.11,
            ),
            cutout_appearance=MaterialAppearance(
                material="powder_coat",
                base_rgb=(36, 40, 46),
                accent_rgb=(58, 64, 72),
                texture_strength=0.14,
                bevel_strength=0.09,
            ),
            emblem_appearance=MaterialAppearance(
                material="machined_radial",
                base_rgb=(228, 232, 236),
                accent_rgb=(196, 204, 212),
                texture_strength=0.16,
                bevel_strength=0.12,
            ),
        ),
    ),
    motif_swap_candidates={
        "upper_emblem": NodeBlueprint(
            slot_id="upper_emblem",
            class_label="triangle_emblem",
            parent_slot_id="inner_field",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, -54.0),
            angle_deg=45.0,
            radius=20.0,
            sides=4,
        ),
        "lower_emblem": NodeBlueprint(
            slot_id="lower_emblem",
            class_label="diamond_emblem",
            parent_slot_id="inner_field",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, 54.0),
            angle_deg=0.0,
            radius=21.0,
            sides=6,
        ),
    },
)

_CIRCULAR_BADGE = AssemblyArchetype(
    assembly_type=AssemblyType.CIRCULAR_BADGE,
    nodes=(
        NodeBlueprint(
            slot_id="outer_ring",
            class_label="badge_body",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.CIRCLE,
            center=(0.0, 0.0),
            radius=165.0,
            sides=64,
        ),
        NodeBlueprint(
            slot_id="center_aperture",
            class_label="center_aperture",
            parent_slot_id="outer_ring",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.CIRCLE,
            center=(0.0, 0.0),
            radius=105.0,
            sides=64,
        ),
        NodeBlueprint(
            slot_id="index_notch_left",
            class_label="index_square",
            parent_slot_id="outer_ring",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.RECTANGLE,
            center=(-135.0, 0.0),
            width=22.0,
            height=22.0,
        ),
        NodeBlueprint(
            slot_id="index_notch_right",
            class_label="index_triangle",
            parent_slot_id="outer_ring",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(135.0, 0.0),
            angle_deg=0.0,
            radius=15.0,
            sides=3,
        ),
        NodeBlueprint(
            slot_id="core_star",
            class_label="star_emblem",
            parent_slot_id="center_aperture",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.STAR,
            center=(0.0, -24.0),
            angle_deg=0.0,
            radius=36.0,
            inner_radius=15.0,
            sides=4,
        ),
        NodeBlueprint(
            slot_id="lower_pill",
            class_label="alignment_bar",
            parent_slot_id="center_aperture",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.RECTANGLE,
            center=(0.0, 52.0),
            width=76.0,
            height=20.0,
        ),
    ),
    extra_child_blueprint=NodeBlueprint(
        slot_id="extra_top_hole",
        class_label="extra_aperture",
        parent_slot_id="outer_ring",
        depth=1,
        polarity="cutout",
        shape_kind=ShapeKind.CIRCLE,
        center=(0.0, -135.0),
        radius=11.0,
        sides=36,
    ),
    default_anomaly_targets={
        AnomalyType.MISSING_CHILD: "index_notch_right",
        AnomalyType.EXTRA_CHILD: "extra_top_hole",
        AnomalyType.SPATIAL_DRIFT: "lower_pill",
        AnomalyType.ROTATION_SHIFT: "core_star",
        AnomalyType.SCALE_SHIFT: "core_star",
        AnomalyType.SHAPE_DEFECT: "lower_pill",
        AnomalyType.APPEARANCE_DEFECT: "lower_pill",
        AnomalyType.JEPA_CONTEXT_MISMATCH: "core_star",
    },
    default_drift_offsets={
        "lower_pill": (16.0, 10.0),
        "core_star": (18.0, -10.0),
        "index_notch_left": (0.0, 16.0),
        "index_notch_right": (0.0, -16.0),
    },
    colorways=(
        ColorwayPalette(
            colorway_id="cobalt_silver",
            description="Radial-machined cobalt badge with brushed silver center and navy core.",
            parent_appearance=MaterialAppearance(
                material="machined_radial",
                base_rgb=(42, 82, 142),
                accent_rgb=(70, 114, 176),
                texture_strength=0.16,
                bevel_strength=0.12,
            ),
            cutout_appearance=MaterialAppearance(
                material="brushed_metal",
                base_rgb=(212, 218, 224),
                accent_rgb=(182, 190, 198),
                texture_strength=0.15,
                bevel_strength=0.10,
            ),
            emblem_appearance=MaterialAppearance(
                material="anodized_grain",
                base_rgb=(30, 44, 68),
                accent_rgb=(56, 76, 108),
                texture_strength=0.14,
                bevel_strength=0.10,
            ),
        ),
        ColorwayPalette(
            colorway_id="emerald_cream",
            description="Matte emerald badge with cream cutout and brushed copper core.",
            parent_appearance=MaterialAppearance(
                material="matte_enamel",
                base_rgb=(28, 118, 84),
                accent_rgb=(48, 148, 110),
                texture_strength=0.11,
                bevel_strength=0.11,
            ),
            cutout_appearance=MaterialAppearance(
                material="powder_coat",
                base_rgb=(236, 230, 212),
                accent_rgb=(214, 206, 186),
                texture_strength=0.13,
                bevel_strength=0.09,
            ),
            emblem_appearance=MaterialAppearance(
                material="brushed_metal",
                base_rgb=(142, 52, 44),
                accent_rgb=(172, 76, 66),
                texture_strength=0.16,
                bevel_strength=0.11,
            ),
        ),
        ColorwayPalette(
            colorway_id="slate_gold",
            description="Anodized slate badge with obsidian cutout and radial gold core.",
            parent_appearance=MaterialAppearance(
                material="anodized_grain",
                base_rgb=(88, 96, 110),
                accent_rgb=(116, 126, 144),
                texture_strength=0.15,
                bevel_strength=0.12,
            ),
            cutout_appearance=MaterialAppearance(
                material="matte_enamel",
                base_rgb=(24, 28, 34),
                accent_rgb=(44, 50, 60),
                texture_strength=0.10,
                bevel_strength=0.09,
            ),
            emblem_appearance=MaterialAppearance(
                material="machined_radial",
                base_rgb=(222, 178, 58),
                accent_rgb=(244, 206, 94),
                texture_strength=0.16,
                bevel_strength=0.12,
            ),
        ),
    ),
    motif_swap_candidates={
        "core_star": NodeBlueprint(
            slot_id="core_star",
            class_label="star_emblem",
            parent_slot_id="center_aperture",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(0.0, -24.0),
            angle_deg=0.0,
            radius=28.0,
            sides=6,
        ),
        "index_notch_right": NodeBlueprint(
            slot_id="index_notch_right",
            class_label="index_triangle",
            parent_slot_id="outer_ring",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.RECTANGLE,
            center=(135.0, 0.0),
            width=22.0,
            height=22.0,
        ),
    },
)

_RECTANGULAR_PLATE = AssemblyArchetype(
    assembly_type=AssemblyType.RECTANGULAR_PLATE,
    nodes=(
        NodeBlueprint(
            slot_id="plate_body",
            class_label="mounting_plate",
            parent_slot_id=None,
            depth=0,
            polarity="foreground",
            shape_kind=ShapeKind.CHAMFERED_RECT,
            center=(0.0, 0.0),
            width=340.0,
            height=260.0,
            chamfer=24.0,
        ),
        NodeBlueprint(
            slot_id="central_bay",
            class_label="central_bay",
            parent_slot_id="plate_body",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.RECTANGLE,
            center=(0.0, 0.0),
            width=200.0,
            height=140.0,
        ),
        NodeBlueprint(
            slot_id="bolt_tl",
            class_label="bolt_hole",
            parent_slot_id="plate_body",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.CIRCLE,
            center=(-135.0, -95.0),
            radius=13.0,
            sides=36,
        ),
        NodeBlueprint(
            slot_id="bolt_tr",
            class_label="bolt_hole",
            parent_slot_id="plate_body",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.CIRCLE,
            center=(135.0, -95.0),
            radius=13.0,
            sides=36,
        ),
        NodeBlueprint(
            slot_id="bolt_bl",
            class_label="bolt_hole",
            parent_slot_id="plate_body",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.CIRCLE,
            center=(-135.0, 95.0),
            radius=13.0,
            sides=36,
        ),
        NodeBlueprint(
            slot_id="bolt_br",
            class_label="bolt_hole",
            parent_slot_id="plate_body",
            depth=1,
            polarity="cutout",
            shape_kind=ShapeKind.CIRCLE,
            center=(135.0, 95.0),
            radius=13.0,
            sides=36,
        ),
        NodeBlueprint(
            slot_id="key_pentagon",
            class_label="key_island",
            parent_slot_id="central_bay",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(-48.0, 0.0),
            angle_deg=-90.0,
            radius=28.0,
            sides=5,
        ),
        NodeBlueprint(
            slot_id="fiducial_circle",
            class_label="fiducial_dot",
            parent_slot_id="central_bay",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.CIRCLE,
            center=(46.0, -32.0),
            radius=17.0,
            sides=48,
        ),
        NodeBlueprint(
            slot_id="fiducial_diamond",
            class_label="fiducial_diamond",
            parent_slot_id="central_bay",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.DIAMOND,
            center=(46.0, 32.0),
            radius=19.0,
        ),
    ),
    extra_child_blueprint=NodeBlueprint(
        slot_id="extra_left_hole",
        class_label="bolt_hole",
        parent_slot_id="plate_body",
        depth=1,
        polarity="cutout",
        shape_kind=ShapeKind.CIRCLE,
        center=(-135.0, 0.0),
        radius=12.0,
        sides=36,
    ),
    default_anomaly_targets={
        AnomalyType.MISSING_CHILD: "bolt_br",
        AnomalyType.EXTRA_CHILD: "extra_left_hole",
        AnomalyType.SPATIAL_DRIFT: "fiducial_circle",
        AnomalyType.ROTATION_SHIFT: "key_pentagon",
        AnomalyType.SCALE_SHIFT: "key_pentagon",
        AnomalyType.SHAPE_DEFECT: "key_pentagon",
        AnomalyType.APPEARANCE_DEFECT: "central_bay",
        AnomalyType.JEPA_CONTEXT_MISMATCH: "key_pentagon",
    },
    default_drift_offsets={
        "fiducial_circle": (18.0, 6.0),
        "fiducial_diamond": (18.0, -6.0),
        "key_pentagon": (-14.0, 12.0),
        "bolt_br": (-12.0, -12.0),
    },
    colorways=(
        ColorwayPalette(
            colorway_id="brushed_steel",
            description="Brushed steel mounting plate with dark enamel bay and orange islands.",
            parent_appearance=MaterialAppearance(
                material="brushed_metal",
                base_rgb=(186, 192, 200),
                accent_rgb=(154, 162, 172),
                texture_strength=0.16,
                bevel_strength=0.12,
            ),
            cutout_appearance=MaterialAppearance(
                material="matte_enamel",
                base_rgb=(36, 42, 50),
                accent_rgb=(54, 62, 74),
                texture_strength=0.10,
                bevel_strength=0.09,
            ),
            emblem_appearance=MaterialAppearance(
                material="anodized_grain",
                base_rgb=(204, 88, 42),
                accent_rgb=(232, 116, 66),
                texture_strength=0.14,
                bevel_strength=0.10,
            ),
        ),
        ColorwayPalette(
            colorway_id="olive_anodized",
            description="Olive anodized plate with cream powder-coated bay and charcoal islands.",
            parent_appearance=MaterialAppearance(
                material="anodized_grain",
                base_rgb=(74, 96, 66),
                accent_rgb=(98, 124, 88),
                texture_strength=0.15,
                bevel_strength=0.11,
            ),
            cutout_appearance=MaterialAppearance(
                material="powder_coat",
                base_rgb=(224, 220, 206),
                accent_rgb=(198, 194, 178),
                texture_strength=0.13,
                bevel_strength=0.09,
            ),
            emblem_appearance=MaterialAppearance(
                material="matte_enamel",
                base_rgb=(40, 44, 38),
                accent_rgb=(64, 70, 60),
                texture_strength=0.11,
                bevel_strength=0.10,
            ),
        ),
        ColorwayPalette(
            colorway_id="graphite_brass",
            description="Graphite powder-coated plate with machined brass bay and blued islands.",
            parent_appearance=MaterialAppearance(
                material="powder_coat",
                base_rgb=(52, 56, 64),
                accent_rgb=(74, 80, 90),
                texture_strength=0.14,
                bevel_strength=0.11,
            ),
            cutout_appearance=MaterialAppearance(
                material="machined_radial",
                base_rgb=(198, 166, 84),
                accent_rgb=(222, 192, 112),
                texture_strength=0.16,
                bevel_strength=0.10,
            ),
            emblem_appearance=MaterialAppearance(
                material="anodized_grain",
                base_rgb=(34, 48, 72),
                accent_rgb=(54, 74, 108),
                texture_strength=0.14,
                bevel_strength=0.10,
            ),
        ),
    ),
    motif_swap_candidates={
        "key_pentagon": NodeBlueprint(
            slot_id="key_pentagon",
            class_label="key_island",
            parent_slot_id="central_bay",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.DIAMOND,
            center=(-48.0, 0.0),
            angle_deg=0.0,
            radius=28.0,
        ),
        "fiducial_diamond": NodeBlueprint(
            slot_id="fiducial_diamond",
            class_label="fiducial_diamond",
            parent_slot_id="central_bay",
            depth=2,
            polarity="foreground",
            shape_kind=ShapeKind.REGULAR_POLYGON,
            center=(46.0, 32.0),
            angle_deg=-90.0,
            radius=20.0,
            sides=3,
        ),
    },
)

ARCHETYPES: dict[AssemblyType, AssemblyArchetype] = {
    AssemblyType.OCTAGONAL_SIGN: _OCTAGONAL_SIGN,
    AssemblyType.CIRCULAR_BADGE: _CIRCULAR_BADGE,
    AssemblyType.RECTANGULAR_PLATE: _RECTANGULAR_PLATE,
}


def get_archetype(assembly_type: AssemblyType | str) -> AssemblyArchetype:
    """Return the ``AssemblyArchetype`` definition for ``assembly_type``."""
    resolved = AssemblyType(assembly_type)
    return ARCHETYPES[resolved]


def list_archetypes() -> tuple[AssemblyType, ...]:
    """Return all registered synthetic assembly archetypes."""
    return tuple(ARCHETYPES.keys())


def get_colorway(
    archetype: AssemblyArchetype,
    colorway_id: str | None = None,
) -> ColorwayPalette:
    """Return the requested ``ColorwayPalette`` or the archetype's default colorway."""
    if not archetype.colorways:
        msg = f"Archetype '{archetype.assembly_type}' defines no colorways."
        raise ValueError(msg)
    if colorway_id is None:
        return archetype.colorways[0]
    for colorway in archetype.colorways:
        if colorway.colorway_id == colorway_id:
            return colorway
    available = ", ".join(cw.colorway_id for cw in archetype.colorways)
    msg = (
        f"Unknown colorway_id '{colorway_id}' for archetype '{archetype.assembly_type}'. "
        f"Available: {available}."
    )
    raise ValueError(msg)


def get_alternate_colorway(
    archetype: AssemblyArchetype,
    active_colorway_id: str,
) -> ColorwayPalette:
    """Deterministically return a distinct nominal ``ColorwayPalette`` for ``archetype``."""
    if len(archetype.colorways) < 2:
        msg = (
            f"Archetype '{archetype.assembly_type}' requires at least 2 colorways "
            "to select an alternate."
        )
        raise ValueError(msg)
    for idx, colorway in enumerate(archetype.colorways):
        if colorway.colorway_id == active_colorway_id:
            return archetype.colorways[(idx + 1) % len(archetype.colorways)]
    available = ", ".join(cw.colorway_id for cw in archetype.colorways)
    msg = (
        f"Unknown active_colorway_id '{active_colorway_id}' for archetype "
        f"'{archetype.assembly_type}'. Available: {available}."
    )
    raise ValueError(msg)


def list_colorways(assembly_type: AssemblyType | str) -> tuple[str, ...]:
    """Return all nominal ``colorway_id`` strings registered for ``assembly_type``."""
    archetype = get_archetype(assembly_type)
    return tuple(colorway.colorway_id for colorway in archetype.colorways)
