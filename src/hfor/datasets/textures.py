"""Deterministic vectorized RGB procedural textures, backgrounds, and defect injectors."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from hfor.datasets.archetypes import (
    AppearanceDefectKind,
    AssemblyArchetype,
    BackgroundKind,
    ColorwayPalette,
    JepaMismatchKind,
    MaterialAppearance,
    NodeBlueprint,
    SurfaceMaterialKind,
    get_alternate_colorway,
)
from hfor.schema.graph import BoundingBox

_CONTRASTING_MATERIAL: dict[SurfaceMaterialKind, SurfaceMaterialKind] = {
    "matte_enamel": "machined_radial",
    "powder_coat": "brushed_metal",
    "anodized_grain": "machined_radial",
    "brushed_metal": "matte_enamel",
    "machined_radial": "powder_coat",
}


def _validate_dimensions(height: int, width: int) -> None:
    if height <= 0 or width <= 0:
        msg = f"Expected positive height and width, got height={height}, width={width}."
        raise ValueError(msg)


def _validate_rgb_image(image: NDArray[np.uint8], name: str = "image") -> tuple[int, int]:
    if image.ndim != 3 or image.shape[2] != 3:
        msg = f"Expected '{name}' with shape (H, W, 3), got {image.shape}."
        raise ValueError(msg)
    return int(image.shape[0]), int(image.shape[1])


def _smooth_noise_field(
    height: int,
    width: int,
    scale_px: float,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Generate a smooth bicubic noise field normalized to [0.0, 1.0]."""
    grid_h = max(2, round(height / max(1.0, scale_px)))
    grid_w = max(2, round(width / max(1.0, scale_px)))
    coarse = rng.normal(0.0, 1.0, size=(grid_h, grid_w)).astype(np.float32)
    upsampled = np.asarray(
        cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC),
        dtype=np.float32,
    )
    return _normalize_01(upsampled)


def _normalize_01(field: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Normalize an array linearly to [0.0, 1.0], returning 0.5 when constant."""
    lo = float(field.min())
    hi = float(field.max())
    span = hi - lo
    if span < 1e-6:
        return np.full(field.shape, 0.5, dtype=np.float32)
    return np.asarray((field - lo) / span, dtype=np.float32)


def _clip_uint8(arr: NDArray[np.floating[Any]]) -> NDArray[np.uint8]:
    return np.asarray(np.clip(np.rint(arr), 0.0, 255.0), dtype=np.uint8)


def _interp_1d_streaks(
    coord: NDArray[np.float32],
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Sample a 1D multi-frequency streak profile over an arbitrary 2D coordinate projection."""
    c_min = float(coord.min())
    c_max = float(coord.max())
    n_bins = max(16, math.ceil(c_max - c_min) + 6)
    grid = np.linspace(c_min - 2.0, c_max + 2.0, n_bins, dtype=np.float32)

    fine = rng.normal(0.0, 1.0, size=n_bins).astype(np.float32)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    fine = np.convolve(fine, kernel, mode="same").astype(np.float32)

    coarse_bins = max(4, n_bins // 6)
    coarse_x = np.linspace(grid[0], grid[-1], coarse_bins, dtype=np.float32)
    coarse_vals = rng.normal(0.0, 1.0, size=coarse_bins).astype(np.float32)
    coarse = np.interp(grid, coarse_x, coarse_vals).astype(np.float32)

    profile = (0.65 * fine + 0.35 * coarse).astype(np.float32)
    sampled = np.interp(coord.ravel(), grid, profile).reshape(coord.shape).astype(np.float32)
    return _normalize_01(sampled)


def _render_clean_studio(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    base = np.array([28.0, 31.0, 36.0], dtype=np.float32).reshape(1, 1, 3)
    noise = rng.normal(0.0, 1.3, size=(height, width, 3)).astype(np.float32)
    return _clip_uint8(base + noise)


def _render_workbench_wood(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    angle_rad = math.radians(float(rng.uniform(-28.0, 28.0)))
    y_coords = np.arange(height, dtype=np.float32)[:, None]
    x_coords = np.arange(width, dtype=np.float32)[None, :]

    along = x_coords * math.cos(angle_rad) + y_coords * math.sin(angle_rad)
    across = -x_coords * math.sin(angle_rad) + y_coords * math.cos(angle_rad)

    warp = _smooth_noise_field(height, width, max(24.0, min(height, width) * 0.16), rng) - 0.5
    grain_freq = float(rng.uniform(0.12, 0.22))
    bands = 0.5 + 0.5 * np.sin(across * grain_freq + warp * 6.0 + along * 0.004)
    fibers = _interp_1d_streaks(across + warp * 8.0, rng)
    mottle = _smooth_noise_field(height, width, max(36.0, min(height, width) * 0.28), rng)

    pattern = np.clip(0.55 * bands + 0.30 * fibers + 0.15 * mottle, 0.0, 1.0).astype(np.float32)
    tone_shift = rng.uniform(-6.0, 6.0, size=3).astype(np.float32)
    dark_wood = np.array([58.0, 41.0, 28.0], dtype=np.float32) + tone_shift
    light_wood = np.array([106.0, 76.0, 50.0], dtype=np.float32) + tone_shift

    canvas = dark_wood.reshape(1, 1, 3) * (1.0 - pattern[..., None]) + (
        light_wood.reshape(1, 1, 3) * pattern[..., None]
    )
    micro = rng.normal(0.0, 2.2, size=(height, width, 1)).astype(np.float32)
    return _clip_uint8(canvas + micro)


def _render_concrete_speckle(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    coarse = _smooth_noise_field(height, width, max(32.0, min(height, width) * 0.18), rng)
    medium = _smooth_noise_field(height, width, max(10.0, min(height, width) * 0.05), rng)
    fine = rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32)

    base_luma = 62.0 + float(rng.uniform(-6.0, 8.0))
    surface = base_luma + (coarse - 0.5) * 24.0 + (medium - 0.5) * 14.0 + fine * 4.5

    # Mineral speckles: sparse dark and light grains
    speckle_prob = rng.random(size=(height, width))
    dark_mask = speckle_prob < 0.018
    light_mask = speckle_prob > 0.985
    dark_delta = rng.uniform(16.0, 32.0, size=(height, width)).astype(np.float32)
    light_delta = rng.uniform(14.0, 28.0, size=(height, width)).astype(np.float32)
    surface = np.where(dark_mask, surface - dark_delta, surface)
    surface = np.where(light_mask, surface + light_delta, surface)

    tint = np.array([0.0, 1.5, 3.5], dtype=np.float32).reshape(1, 1, 3)
    chroma_jitter = rng.normal(0.0, 1.4, size=(height, width, 3)).astype(np.float32)
    return _clip_uint8(surface[..., None] + tint + chroma_jitter)


def _render_grid_mat(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    mottle = _smooth_noise_field(height, width, max(28.0, min(height, width) * 0.16), rng)
    base = np.array([24.0, 46.0, 50.0], dtype=np.float32).reshape(1, 1, 3)
    surface = base + (mottle[..., None] - 0.5) * 7.0
    surface += rng.normal(0.0, 1.8, size=(height, width, 3)).astype(np.float32)
    canvas = _clip_uint8(surface)

    minor_step = max(12, min(height, width) // 24)
    major_step = minor_step * 4
    minor_color = (34, 66, 72)
    major_color = (56, 102, 110)

    for x in range(0, width, minor_step):
        color = major_color if x % major_step == 0 else minor_color
        cv2.line(canvas, (x, 0), (x, height - 1), color, thickness=1, lineType=cv2.LINE_AA)
    for y in range(0, height, minor_step):
        color = major_color if y % major_step == 0 else minor_color
        cv2.line(canvas, (0, y), (width - 1, y), color, thickness=1, lineType=cv2.LINE_AA)

    return canvas


def _render_cluttered_shapes(
    height: int,
    width: int,
    rng: np.random.Generator,
    distractor_count: int,
) -> NDArray[np.uint8]:
    if distractor_count < 0:
        msg = f"distractor_count must be >= 0, got {distractor_count}."
        raise ValueError(msg)

    canvas = _render_concrete_speckle(height, width, rng)
    min_dim = float(min(height, width))
    palette = (
        (88, 76, 62),
        (56, 72, 82),
        (96, 64, 52),
        (68, 82, 64),
        (106, 94, 72),
        (46, 52, 60),
    )

    for _ in range(distractor_count):
        kind = int(rng.integers(0, 4))
        cx = float(rng.uniform(0.05 * width, 0.95 * width))
        cy = float(rng.uniform(0.05 * height, 0.95 * height))
        base_color = palette[int(rng.integers(0, len(palette)))]
        jitter = rng.integers(-12, 13, size=3)
        color = (
            int(np.clip(base_color[0] + int(jitter[0]), 20, 150)),
            int(np.clip(base_color[1] + int(jitter[1]), 20, 150)),
            int(np.clip(base_color[2] + int(jitter[2]), 20, 150)),
        )
        size = float(rng.uniform(0.03 * min_dim, 0.11 * min_dim))

        if kind == 0:
            sides = int(rng.integers(3, 8))
            rot = float(rng.uniform(0.0, 2.0 * math.pi))
            angles = rot + np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
            radii = rng.uniform(0.65 * size, 1.15 * size, size=sides)
            pts = np.column_stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)])
            cv2.fillPoly(canvas, [np.rint(pts).astype(np.int32)], color, lineType=cv2.LINE_AA)
        elif kind == 1:
            radius = max(3, round(size * 0.75))
            thickness = max(2, round(size * 0.22))
            cv2.circle(
                canvas,
                (round(cx), round(cy)),
                radius,
                color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
        elif kind == 2:
            half_len = max(4.0, size * 1.1)
            half_w = max(2.0, size * 0.25)
            theta = float(rng.uniform(0.0, math.pi))
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)
            local = np.array(
                [
                    [-half_len, -half_w],
                    [half_len, -half_w],
                    [half_len, half_w],
                    [-half_len, half_w],
                ],
                dtype=np.float32,
            )
            rot_mat = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float32)
            bar_pts = local @ rot_mat + np.array([[cx, cy]], dtype=np.float32)
            cv2.fillPoly(canvas, [np.rint(bar_pts).astype(np.int32)], color, lineType=cv2.LINE_AA)
        else:
            n_dots = int(rng.integers(5, 12))
            offsets = rng.normal(0.0, size * 0.55, size=(n_dots, 2))
            for ox, oy in offsets:
                px = int(np.clip(round(cx + float(ox)), 0, width - 1))
                py = int(np.clip(round(cy + float(oy)), 0, height - 1))
                r_dot = int(rng.integers(1, max(2, round(size * 0.16))))
                cv2.circle(canvas, (px, py), r_dot, color, thickness=-1, lineType=cv2.LINE_AA)

    noise = rng.normal(0.0, 1.8, size=(height, width, 3)).astype(np.float32)
    return _clip_uint8(canvas.astype(np.float32) + noise)


def render_background(
    height: int,
    width: int,
    *,
    background_kind: BackgroundKind,
    rng: np.random.Generator,
    distractor_count: int = 8,
) -> NDArray[np.uint8]:
    """Render a deterministic ``(H, W, 3)`` uint8 RGB background canvas."""
    _validate_dimensions(height, width)
    if background_kind == "clean_studio":
        return _render_clean_studio(height, width, rng)
    if background_kind == "workbench_wood":
        return _render_workbench_wood(height, width, rng)
    if background_kind == "concrete_speckle":
        return _render_concrete_speckle(height, width, rng)
    if background_kind == "grid_mat":
        return _render_grid_mat(height, width, rng)
    if background_kind == "cluttered_shapes":
        return _render_cluttered_shapes(height, width, rng, distractor_count)
    msg = f"Unsupported background_kind: {background_kind!r}."
    raise ValueError(msg)


def _material_pattern_field(
    height: int,
    width: int,
    *,
    material: SurfaceMaterialKind,
    center_xy: tuple[float, float],
    angle_deg: float,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Return a material-specific spatial pattern normalized to [0.0, 1.0]."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    y_coords = np.arange(height, dtype=np.float32)[:, None]
    x_coords = np.arange(width, dtype=np.float32)[None, :]

    if material == "brushed_metal":
        theta = math.radians(angle_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        dx = x_coords - cx
        dy = y_coords - cy
        across = -dx * sin_t + dy * cos_t
        streaks = _interp_1d_streaks(across, rng)
        sheen = _smooth_noise_field(height, width, max(24.0, min(height, width) * 0.14), rng)
        micro = _normalize_01(rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32))
        return _normalize_01((0.72 * streaks + 0.18 * sheen + 0.10 * micro).astype(np.float32))

    if material == "anodized_grain":
        fine = rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32)
        beads = np.asarray(cv2.GaussianBlur(fine, (3, 3), sigmaX=0.75), dtype=np.float32)
        macro = _smooth_noise_field(height, width, max(18.0, min(height, width) * 0.08), rng)
        combined = 0.55 * _normalize_01(fine) + 0.30 * _normalize_01(beads) + 0.15 * macro
        return _normalize_01(combined.astype(np.float32))

    if material == "powder_coat":
        stipple_sm = _smooth_noise_field(height, width, 4.5, rng)
        stipple_md = _smooth_noise_field(height, width, 11.0, rng)
        fine = _normalize_01(rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32))
        combined = 0.50 * stipple_sm + 0.38 * stipple_md + 0.12 * fine
        return _normalize_01(combined)

    if material == "matte_enamel":
        satin = _smooth_noise_field(height, width, max(32.0, min(height, width) * 0.22), rng)
        micro = _normalize_01(rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32))
        return _normalize_01((0.78 * satin + 0.22 * micro).astype(np.float32))

    if material == "machined_radial":
        dx = x_coords - cx
        dy = y_coords - cy
        radius = np.hypot(dx, dy).astype(np.float32)
        ring_freq = float(rng.uniform(0.55, 0.95))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        rings = 0.5 + 0.5 * np.sin(radius * ring_freq + phase)
        radial_noise = _interp_1d_streaks(radius, rng)
        theta_grid = np.arctan2(dy, dx)
        aniso = 0.5 + 0.5 * np.cos(2.0 * (theta_grid - math.radians(angle_deg)))
        combined = 0.45 * rings + 0.35 * radial_noise + 0.20 * aniso
        return _normalize_01(combined.astype(np.float32))

    msg = f"Unsupported material kind: {material!r}."
    raise ValueError(msg)


def render_surface_texture(
    height: int,
    width: int,
    *,
    appearance: MaterialAppearance,
    center_xy: tuple[float, float],
    angle_deg: float,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    """Render a full-canvas ``(H, W, 3)`` uint8 RGB surface texture for ``appearance``."""
    _validate_dimensions(height, width)
    strength = max(0.0, float(appearance.texture_strength))
    base = np.array(appearance.base_rgb, dtype=np.float32).reshape(1, 1, 3)
    if strength <= 0.0:
        return np.broadcast_to(_clip_uint8(base), (height, width, 3)).copy()

    pattern = _material_pattern_field(
        height,
        width,
        material=appearance.material,
        center_xy=center_xy,
        angle_deg=angle_deg,
        rng=rng,
    )
    modulation = 1.0 - math.exp(-strength * 5.0)
    alpha = np.clip(pattern * modulation, 0.0, 1.0)[..., None]
    accent = np.array(appearance.accent_rgb, dtype=np.float32).reshape(1, 1, 3)
    blended = base * (1.0 - alpha) + accent * alpha
    return _clip_uint8(blended)


def composite_masked_node(
    canvas: NDArray[np.uint8],
    texture: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    *,
    bevel_strength: float = 0.0,
    anti_alias: bool = True,
) -> NDArray[np.uint8]:
    """Composite ``texture`` onto a copy of ``canvas`` inside ``mask``."""
    height, width = _validate_rgb_image(canvas, "canvas")
    tex_h, tex_w = _validate_rgb_image(texture, "texture")
    if (tex_h, tex_w) != (height, width):
        msg = f"Shape mismatch: canvas={(height, width, 3)}, texture={texture.shape}."
        raise ValueError(msg)
    if mask.shape != (height, width):
        msg = f"Expected mask shape {(height, width)}, got {mask.shape}."
        raise ValueError(msg)

    active = mask > 0
    if not np.any(active):
        return canvas.copy()

    tex_f = texture.astype(np.float32)
    if bevel_strength > 0.0:
        dist = np.asarray(
            cv2.distanceTransform(active.astype(np.uint8), cv2.DIST_L2, 5),
            dtype=np.float32,
        )
        max_dist = float(dist.max())
        if max_dist > 0.5:
            rim_width = max(3.0, min(9.0, max_dist * 0.18))
            rim = np.where(active, np.clip(1.0 - (dist / rim_width), 0.0, 1.0), 0.0)
            grad_x = np.asarray(cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3), dtype=np.float32)
            grad_y = np.asarray(cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3), dtype=np.float32)
            grad_mag = np.maximum(1e-4, np.hypot(grad_x, grad_y))
            dir_dot = (-grad_x * 0.7071 - grad_y * 0.7071) / grad_mag
            bevel_factor = 1.0 + float(bevel_strength) * rim * (0.85 * dir_dot - 0.15)
            tex_f = np.clip(tex_f * bevel_factor[..., None], 0.0, 255.0)

    alpha = (mask.astype(np.float32) / 255.0) if anti_alias else active.astype(np.float32)
    blended = canvas.astype(np.float32) * (1.0 - alpha[..., None]) + tex_f * alpha[..., None]
    out_rgb = _clip_uint8(blended)
    return np.asarray(np.where(active[..., None], out_rgb, canvas), dtype=np.uint8)


def apply_lighting_and_vignette(
    image: NDArray[np.uint8],
    *,
    light_angle_deg: float,
    lighting_strength: float,
    vignette_strength: float,
) -> NDArray[np.uint8]:
    """Apply smooth directional illumination gradient and radial corner vignette."""
    height, width = _validate_rgb_image(image, "image")
    if lighting_strength < 0.0 or vignette_strength < 0.0:
        msg = (
            f"Expected non-negative strengths, got lighting_strength={lighting_strength}, "
            f"vignette_strength={vignette_strength}."
        )
        raise ValueError(msg)
    if lighting_strength == 0.0 and vignette_strength == 0.0:
        return image.copy()

    x_norm = (np.arange(width, dtype=np.float32)[None, :] - (width - 1) * 0.5) / max(
        1.0, width * 0.5
    )
    y_norm = (np.arange(height, dtype=np.float32)[:, None] - (height - 1) * 0.5) / max(
        1.0, height * 0.5
    )

    theta = math.radians(light_angle_deg)
    proj = x_norm * math.cos(theta) + y_norm * math.sin(theta)
    illum = np.clip(1.0 + float(lighting_strength) * 0.35 * proj, 0.25, 1.75)

    r_sq = (x_norm * x_norm + y_norm * y_norm) * 0.5
    vignette = np.clip(1.0 - float(vignette_strength) * 0.45 * r_sq, 0.15, 1.0)

    gain = (illum * vignette).astype(np.float32)[..., None]
    return _clip_uint8(image.astype(np.float32) * gain)


def apply_camera_degradation(
    image: NDArray[np.uint8],
    *,
    blur_sigma: float,
    noise_std: float,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    """Apply Gaussian optical blur and additive sensor noise, clipped to uint8."""
    _validate_rgb_image(image, "image")
    if blur_sigma < 0.0 or noise_std < 0.0:
        msg = (
            f"Expected non-negative parameters, got blur_sigma={blur_sigma}, noise_std={noise_std}."
        )
        raise ValueError(msg)

    out = image.copy()
    if blur_sigma > 0.0:
        out = np.asarray(
            cv2.GaussianBlur(out, (0, 0), sigmaX=float(blur_sigma), sigmaY=float(blur_sigma)),
            dtype=np.uint8,
        )
    if noise_std > 0.0:
        noise = rng.normal(0.0, float(noise_std), size=out.shape).astype(np.float32)
        out = _clip_uint8(out.astype(np.float32) + noise)
    return out


def _choose_interior_anchor(
    dist: NDArray[np.float32],
    rng: np.random.Generator,
) -> tuple[int, int, float]:
    max_dist = float(dist.max())
    cand_y, cand_x = np.nonzero(dist >= 0.75 * max_dist)
    if len(cand_y) == 0:
        cand_y, cand_x = np.nonzero(dist > 0.0)
    idx = int(rng.integers(0, len(cand_y)))
    return int(cand_y[idx]), int(cand_x[idx]), max_dist


def _organic_patch_alpha(
    height: int,
    width: int,
    *,
    anchor_y: int,
    anchor_x: int,
    radius: float,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    y_coords = np.arange(height, dtype=np.float32)[:, None]
    x_coords = np.arange(width, dtype=np.float32)[None, :]

    n_lobes = int(rng.integers(3, 6))
    acc = np.zeros((height, width), dtype=np.float32)
    for lobe_idx in range(n_lobes):
        if lobe_idx == 0:
            lx, ly = float(anchor_x), float(anchor_y)
            sigma_x = max(1.5, radius * 0.52)
            sigma_y = max(1.5, radius * 0.48)
        else:
            offset_r = float(rng.uniform(0.1, 0.45)) * radius
            offset_a = float(rng.uniform(0.0, 2.0 * math.pi))
            lx = float(anchor_x) + offset_r * math.cos(offset_a)
            ly = float(anchor_y) + offset_r * math.sin(offset_a)
            sigma_x = max(1.2, radius * float(rng.uniform(0.28, 0.52)))
            sigma_y = max(1.2, radius * float(rng.uniform(0.28, 0.52)))
        theta = float(rng.uniform(0.0, math.pi))
        dx = x_coords - lx
        dy = y_coords - ly
        rx = dx * math.cos(theta) + dy * math.sin(theta)
        ry = -dx * math.sin(theta) + dy * math.cos(theta)
        lobe = np.exp(-0.5 * ((rx / sigma_x) ** 2 + (ry / sigma_y) ** 2)).astype(np.float32)
        acc = np.maximum(acc, lobe)

    jitter = _smooth_noise_field(height, width, max(4.0, radius * 0.35), rng)
    patch = np.clip(acc * (0.72 + 0.42 * jitter), 0.0, 1.0).astype(np.float32)
    patch[anchor_y, anchor_x] = max(float(patch[anchor_y, anchor_x]), 0.85)
    return np.where(patch >= 0.08, patch, 0.0).astype(np.float32)


def _inject_stain(
    image: NDArray[np.uint8],
    active_mask: NDArray[np.bool_],
    *,
    anchor_y: int,
    anchor_x: int,
    radius: float,
    severity_scale: float,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    height, width = image.shape[:2]
    patch = _organic_patch_alpha(
        height, width, anchor_y=anchor_y, anchor_x=anchor_x, radius=radius, rng=rng
    )
    alpha = np.where(active_mask, patch, 0.0).astype(np.float32)
    strength = min(0.88, 0.45 + 0.28 * severity_scale)
    eff = (alpha * strength)[..., None]

    img_f = image.astype(np.float32)
    anchor_luma = float(img_f[anchor_y, anchor_x].mean())
    if anchor_luma < 45.0:
        stain_target = np.array([112.0, 82.0, 44.0], dtype=np.float32).reshape(1, 1, 3)
    else:
        amber_tint = np.array([86.0, 52.0, 24.0], dtype=np.float32).reshape(1, 1, 3)
        stain_target = img_f * 0.35 + amber_tint * 0.65

    modified = _clip_uint8(img_f * (1.0 - eff) + stain_target * eff)
    return np.asarray(np.where(active_mask[..., None], modified, image), dtype=np.uint8)


def _inject_micro_scratch(
    image: NDArray[np.uint8],
    active_mask: NDArray[np.bool_],
    *,
    anchor_y: int,
    anchor_x: int,
    max_dist: float,
    severity_scale: float,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    height, width = image.shape[:2]
    half_len = max(
        3.5,
        min(max_dist * 1.45, (12.0 + 0.16 * max_dist) * severity_scale),
    )
    theta = float(rng.uniform(0.0, math.pi))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    n_pts = int(rng.integers(3, 6))
    ts = np.linspace(-half_len, half_len, n_pts, dtype=np.float32)
    perp = rng.normal(0.0, max(0.6, min(2.5, half_len * 0.1)), size=n_pts).astype(np.float32)
    perp[n_pts // 2] = 0.0

    xs = anchor_x + ts * cos_t - perp * sin_t
    ys = anchor_y + ts * sin_t + perp * cos_t
    pts = np.column_stack([np.rint(xs), np.rint(ys)]).astype(np.int32)

    scratch_mask = np.zeros((height, width), dtype=np.uint8)
    thickness = 2 if severity_scale >= 1.25 and max_dist >= 8.0 else 1
    cv2.polylines(scratch_mask, [pts], False, 255.0, thickness=thickness, lineType=cv2.LINE_AA)
    scratch_mask[anchor_y, anchor_x] = 255

    alpha = np.where(active_mask, scratch_mask.astype(np.float32) / 255.0, 0.0)
    strength = min(0.92, 0.58 + 0.22 * severity_scale)
    eff = (alpha * strength)[..., None]

    active_pixels = image[active_mask]
    mean_luma = float(active_pixels.mean()) if active_pixels.size > 0 else 128.0
    target_rgb = (
        np.array([22.0, 24.0, 28.0], dtype=np.float32)
        if mean_luma > 135.0
        else np.array([234.0, 240.0, 246.0], dtype=np.float32)
    ).reshape(1, 1, 3)

    modified = _clip_uint8(image.astype(np.float32) * (1.0 - eff) + target_rgb * eff)
    return np.asarray(np.where(active_mask[..., None], modified, image), dtype=np.uint8)


def _inject_discoloration(
    image: NDArray[np.uint8],
    active_mask: NDArray[np.bool_],
    *,
    anchor_y: int,
    anchor_x: int,
    radius: float,
    severity_scale: float,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    height, width = image.shape[:2]
    patch = _organic_patch_alpha(
        height, width, anchor_y=anchor_y, anchor_x=anchor_x, radius=radius, rng=rng
    )
    alpha = np.where(active_mask, patch, 0.0).astype(np.float32)
    strength = min(0.92, 0.50 + 0.26 * severity_scale)
    eff = (alpha * strength)[..., None]

    hsv = np.asarray(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), dtype=np.int32)
    hue_shift = (-48, -36, 36, 48)[int(rng.integers(0, 4))]
    hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180

    anchor_sat = int(hsv[anchor_y, anchor_x, 1])
    anchor_val = int(hsv[anchor_y, anchor_x, 2])
    if anchor_sat < 45:
        hsv[..., 0] = int(rng.integers(15, 165))
        hsv[..., 1] = np.clip(hsv[..., 1] + 115, 95, 210)
    else:
        sat_next = hsv[..., 1] - 40 if anchor_sat > 140 else hsv[..., 1] + 55
        hsv[..., 1] = np.clip(sat_next, 20, 255)

    val_delta = -45 if anchor_val > 130 else 55
    hsv[..., 2] = np.clip(hsv[..., 2] + val_delta, 25, 245)

    shifted_rgb = np.asarray(
        cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB),
        dtype=np.float32,
    )
    modified = _clip_uint8(image.astype(np.float32) * (1.0 - eff) + shifted_rgb * eff)
    return np.asarray(np.where(active_mask[..., None], modified, image), dtype=np.uint8)


def inject_appearance_defect(
    image: NDArray[np.uint8],
    target_mask: NDArray[np.uint8],
    *,
    defect_kind: AppearanceDefectKind,
    severity_scale: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.uint8], BoundingBox]:
    """Inject a localized appearance defect strictly inside ``target_mask > 0``."""
    height, width = _validate_rgb_image(image, "image")
    if target_mask.shape != (height, width):
        msg = f"Expected target_mask shape {(height, width)}, got {target_mask.shape}."
        raise ValueError(msg)
    if not math.isfinite(severity_scale) or severity_scale <= 0.0:
        msg = f"severity_scale must be finite and > 0, got {severity_scale}."
        raise ValueError(msg)

    active_mask = target_mask > 0
    if not np.any(active_mask):
        msg = "target_mask contains no active pixels (> 0)."
        raise ValueError(msg)

    dist = np.asarray(
        cv2.distanceTransform(active_mask.astype(np.uint8), cv2.DIST_L2, 5),
        dtype=np.float32,
    )
    anchor_y, anchor_x, max_dist = _choose_interior_anchor(dist, rng)
    radius = min(
        max(3.0, max_dist * min(0.88, 0.55 + 0.15 * severity_scale)),
        max(3.5, (10.0 + 0.14 * max_dist) * severity_scale),
    )

    if defect_kind == "stain":
        modified = _inject_stain(
            image,
            active_mask,
            anchor_y=anchor_y,
            anchor_x=anchor_x,
            radius=radius,
            severity_scale=severity_scale,
            rng=rng,
        )
    elif defect_kind == "micro_scratch":
        modified = _inject_micro_scratch(
            image,
            active_mask,
            anchor_y=anchor_y,
            anchor_x=anchor_x,
            max_dist=max_dist,
            severity_scale=severity_scale,
            rng=rng,
        )
    elif defect_kind == "discoloration":
        modified = _inject_discoloration(
            image,
            active_mask,
            anchor_y=anchor_y,
            anchor_x=anchor_x,
            radius=radius,
            severity_scale=severity_scale,
            rng=rng,
        )
    else:
        msg = f"Unsupported defect_kind: {defect_kind!r}."
        raise ValueError(msg)

    changed = active_mask & np.any(modified != image, axis=-1)
    if not np.any(changed):
        modified = modified.copy()
        px = image[anchor_y, anchor_x].astype(np.int16)
        delta = -32 if int(px.mean()) > 128 else 32
        modified[anchor_y, anchor_x] = np.clip(px + delta, 0, 255).astype(np.uint8)
        changed = active_mask & np.any(modified != image, axis=-1)

    ys, xs = np.nonzero(changed)
    x_min = int(xs.min())
    y_min = int(ys.min())
    x_max = int(xs.max())
    y_max = int(ys.max())
    bbox = BoundingBox(
        x=float(x_min),
        y=float(y_min),
        width=float(x_max - x_min + 1),
        height=float(y_max - y_min + 1),
    )
    return modified, bbox


def resolve_jepa_mismatch_appearance(
    archetype: AssemblyArchetype,
    active_colorway: ColorwayPalette,
    target_blueprint: NodeBlueprint,
    *,
    mismatch_kind: JepaMismatchKind,
) -> MaterialAppearance:
    """Resolve child ``MaterialAppearance`` for a ``JEPA_CONTEXT_MISMATCH`` anomaly."""
    if mismatch_kind == "colorway_mismatch":
        alternate = get_alternate_colorway(archetype, active_colorway.colorway_id)
        return alternate.appearance_for_slot(target_blueprint)

    nominal = active_colorway.appearance_for_slot(target_blueprint)
    if mismatch_kind == "motif_swap":
        return nominal

    if mismatch_kind == "material_mismatch":
        contrasting_material = _CONTRASTING_MATERIAL[nominal.material]
        mean_luma = sum(nominal.base_rgb) / 3.0
        shift = -68 if mean_luma > 128.0 else 68
        shifted_accent = (
            int(max(0, min(255, nominal.base_rgb[0] + shift))),
            int(max(0, min(255, nominal.base_rgb[1] + shift))),
            int(max(0, min(255, nominal.base_rgb[2] + shift))),
        )
        if shifted_accent == nominal.accent_rgb:
            alt_shift = -shift // 2
            shifted_accent = (
                int(max(0, min(255, shifted_accent[0] + alt_shift))),
                int(max(0, min(255, shifted_accent[1] + alt_shift))),
                int(max(0, min(255, shifted_accent[2] + alt_shift))),
            )
        return MaterialAppearance(
            material=contrasting_material,
            base_rgb=nominal.base_rgb,
            accent_rgb=shifted_accent,
            texture_strength=min(0.65, max(0.32, nominal.texture_strength * 2.2)),
            bevel_strength=min(0.30, max(0.14, nominal.bevel_strength * 1.4)),
        )

    msg = f"Unsupported mismatch_kind: {mismatch_kind!r}."
    raise ValueError(msg)
