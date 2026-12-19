"""Offline-trainable PyTorch Encoder-FPN localizer for hierarchical parent/child masks."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as func
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.datasets.generator import GeneratedSample
from hfor.datasets.loader import render_node_masks
from hfor.localization.hierarchy import mask_to_contour_and_pose
from hfor.localization.types import DetectedRegion, LocalizationBackend, RegionRole
from hfor.runtime import detect_device
from hfor.schema.graph import HierarchyGraph

ARCHETYPE_LABELS: Final[tuple[str, ...]] = (
    "octagonal_sign",
    "circular_badge",
    "rectangular_plate",
)
MASK_CHANNELS: Final[tuple[str, ...]] = (
    "parent_fg",
    "depth1_cutout",
    "depth2_emblem",
    "boundary_edge",
)


def resolve_torch_device(device: str) -> torch.device:
    """Resolve ``'auto'``, ``'cpu'``, or ``'cuda...'`` into a valid ``torch.device``."""
    if device == "auto":
        return torch.device(detect_device(prefer_cuda=True).selected_device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        msg = f"Requested CUDA device {device!r}, but torch.cuda.is_available() is False."
        raise RuntimeError(msg)
    return torch.device(device)


class NeuralFpnConfig(BaseModel):
    """Inference and architecture configuration for ``NeuralFpnDetector``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_size: int = Field(default=256, ge=64, le=1024)
    base_channels: int = Field(default=24, ge=8, le=64)
    parent_threshold: float = Field(default=0.50, gt=0.05, lt=0.95, allow_inf_nan=False)
    child_threshold: float = Field(default=0.45, gt=0.05, lt=0.95, allow_inf_nan=False)
    boundary_suppress_weight: float = Field(default=0.65, ge=0.0, le=2.0, allow_inf_nan=False)
    min_parent_area: float = Field(default=128.0, ge=16.0, allow_inf_nan=False)
    min_child_area: float = Field(default=24.0, ge=4.0, allow_inf_nan=False)
    device: str = "auto"
    use_amp_on_cuda: bool = True
    weights_path: Path | None = None
    refine_parent_crops: bool = True
    min_parent_crop_area_ratio: float = Field(default=0.22, gt=0.01, le=1.0, allow_inf_nan=False)
    crop_padding_ratio: float = Field(default=0.25, ge=0.05, le=1.0, allow_inf_nan=False)


class NeuralFpnTrainConfig(BaseModel):
    """Training hyperparameters for ``HierarchicalMaskNet``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    epochs: int = Field(default=8, ge=1, le=500)
    batch_size: int = Field(default=4, ge=1, le=64)
    learning_rate: float = Field(default=2e-3, gt=0.0, le=1.0, allow_inf_nan=False)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=1.0, allow_inf_nan=False)
    input_size: int = Field(default=256, ge=64, le=1024)
    base_channels: int = Field(default=24, ge=8, le=64)
    seed: int = 42
    device: str = "auto"
    use_amp_on_cuda: bool = True
    use_cosine_lr: bool = True
    augment_scale_jitter: bool = True


class NeuralFpnTrainMetrics(BaseModel):
    """Structured training diagnostics returned by ``train_neural_localizer``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    epochs: int = Field(ge=1)
    sample_count: int = Field(ge=1)
    device: str = Field(min_length=1)
    initial_loss: float = Field(ge=0.0, allow_inf_nan=False)
    final_loss: float = Field(ge=0.0, allow_inf_nan=False)
    mean_parent_iou: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    train_seconds: float = Field(ge=0.0, allow_inf_nan=False)


class _ConvBlock(nn.Module):
    """Two-layer Conv-BatchNorm-SiLU residual-friendly feature block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class HierarchicalMaskNet(nn.Module):
    """Compact multi-scale Encoder-FPN predicting 4 structural masks + archetype logits."""

    def __init__(
        self,
        *,
        base_channels: int = 24,
        num_mask_channels: int = len(MASK_CHANNELS),
        num_archetypes: int = len(ARCHETYPE_LABELS),
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        fpn_dim = max(32, base_channels * 2)

        self.stem = _ConvBlock(3, c1, stride=1)
        self.enc1 = _ConvBlock(c1, c1, stride=2)
        self.enc2 = _ConvBlock(c1, c2, stride=2)
        self.enc3 = _ConvBlock(c2, c3, stride=2)
        self.bottleneck = _ConvBlock(c3, c3, stride=2)

        self.lat4 = nn.Conv2d(c3, fpn_dim, kernel_size=1)
        self.lat3 = nn.Conv2d(c3, fpn_dim, kernel_size=1)
        self.lat2 = nn.Conv2d(c2, fpn_dim, kernel_size=1)
        self.lat1 = nn.Conv2d(c1, fpn_dim, kernel_size=1)
        self.lat0 = nn.Conv2d(c1, fpn_dim, kernel_size=1)

        self.smooth3 = nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1)
        self.smooth2 = nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1)
        self.smooth1 = nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1)
        self.smooth0 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )

        self.seg_head = nn.Conv2d(fpn_dim, num_mask_channels, kernel_size=1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c3, num_archetypes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(seg_logits (B, 4, H, W), cls_logits (B, 3))``."""
        f0 = self.stem(x)
        f1 = self.enc1(f0)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.bottleneck(f3)

        p4 = self.lat4(f4)
        p3 = self.smooth3(
            self.lat3(f3)
            + func.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth2(
            self.lat2(f2)
            + func.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.smooth1(
            self.lat1(f1)
            + func.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        )
        p0 = self.smooth0(
            self.lat0(f0)
            + func.interpolate(p1, size=f0.shape[-2:], mode="bilinear", align_corners=False)
        )

        seg_logits = self.seg_head(p0)
        cls_logits = self.cls_head(f4)
        return (seg_logits, cls_logits)


def _preprocess_rgb(image_rgb: NDArray[np.uint8], target_size: int) -> torch.Tensor:
    """Resize RGB ``uint8`` image to ``(3, target_size, target_size)`` float32 in ``[-1, 1]``."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        msg = f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}."
        raise ValueError(msg)
    if image_rgb.shape[0] != target_size or image_rgb.shape[1] != target_size:
        interp = cv2.INTER_AREA if image_rgb.shape[0] > target_size else cv2.INTER_LINEAR
        resized = cv2.resize(image_rgb, (target_size, target_size), interpolation=interp)
    else:
        resized = image_rgb
    arr = np.transpose(resized.astype(np.float32) / 127.5 - 1.0, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(arr))


def build_training_targets(
    graph: HierarchyGraph,
    *,
    target_size: int,
) -> tuple[NDArray[np.float32], int]:
    """Convert ``HierarchyGraph`` ground truth into ``(4, target_size, target_size)`` targets."""
    raw_masks = render_node_masks(graph)
    targets = np.zeros((len(MASK_CHANNELS), target_size, target_size), dtype=np.float32)
    kernel = np.ones((3, 3), dtype=np.uint8)

    for node in graph.nodes:
        mask = raw_masks[node.node_id]
        if mask.shape != (target_size, target_size):
            resized = cv2.resize(
                mask,
                (target_size, target_size),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            resized = mask
        fg = (resized > 127).astype(np.float32)
        if node.depth == 0:
            targets[0] = np.maximum(targets[0], fg)
        elif node.depth == 1:
            targets[1] = np.maximum(targets[1], fg)
        else:
            targets[2] = np.maximum(targets[2], fg)

        edge = cv2.morphologyEx(
            (fg * 255.0).astype(np.uint8),
            cv2.MORPH_GRADIENT,
            kernel,
        )
        if node.depth == 0:
            targets[3] = np.maximum(targets[3], (edge > 0).astype(np.float32))

    cls_idx = (
        ARCHETYPE_LABELS.index(graph.object_class) if graph.object_class in ARCHETYPE_LABELS else 0
    )
    return (targets, cls_idx)


def _compute_fpn_loss(
    seg_logits: torch.Tensor,
    cls_logits: torch.Tensor,
    seg_targets: torch.Tensor,
    cls_targets: torch.Tensor,
) -> torch.Tensor:
    bce = func.binary_cross_entropy_with_logits(seg_logits, seg_targets)
    probs = torch.sigmoid(seg_logits)
    intersection = (probs * seg_targets).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + seg_targets.sum(dim=(0, 2, 3))
    dice = 1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)
    ce = func.cross_entropy(cls_logits, cls_targets)
    return bce + dice.mean() + 0.25 * ce


def train_neural_localizer(
    samples: Sequence[GeneratedSample],
    *,
    config: NeuralFpnTrainConfig | None = None,
) -> tuple[HierarchicalMaskNet, NeuralFpnTrainMetrics]:
    """Train ``HierarchicalMaskNet`` deterministically on Pass 1/2 ``GeneratedSample`` data."""
    if not samples:
        msg = "train_neural_localizer requires at least one GeneratedSample."
        raise ValueError(msg)

    cfg = config if config is not None else NeuralFpnTrainConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    target_device = resolve_torch_device(cfg.device)
    use_amp = cfg.use_amp_on_cuda and target_device.type == "cuda"

    img_tensors: list[torch.Tensor] = []
    mask_targets: list[NDArray[np.float32]] = []
    cls_targets: list[int] = []
    for sample in samples:
        img_tensors.append(_preprocess_rgb(sample.image, cfg.input_size))
        t_mask, t_cls = build_training_targets(
            sample.record.expected_graph,
            target_size=cfg.input_size,
        )
        mask_targets.append(t_mask)
        cls_targets.append(t_cls)

    x_all = torch.stack(img_tensors, dim=0)
    y_mask_all = torch.from_numpy(np.stack(mask_targets, axis=0))
    y_cls_all = torch.tensor(cls_targets, dtype=torch.long)

    model = HierarchicalMaskNet(base_channels=cfg.base_channels).to(target_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(cfg.epochs, 1),
            eta_min=cfg.learning_rate * 0.05,
        )
        if cfg.use_cosine_lr and cfg.epochs >= 20
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_time = time.perf_counter()
    num_samples = len(samples)
    batch_size = min(cfg.batch_size, num_samples)
    initial_loss = 0.0
    final_loss = 0.0

    model.train()
    for epoch in range(cfg.epochs):
        perm = rng.permutation(num_samples)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, num_samples, batch_size):
            batch_idx = torch.from_numpy(perm[start : start + batch_size]).long()
            xb = x_all[batch_idx].to(target_device)
            yb_mask = y_mask_all[batch_idx].to(target_device)
            yb_cls = y_cls_all[batch_idx].to(target_device)

            if cfg.augment_scale_jitter and cfg.epochs >= 20 and float(rng.random()) < 0.35:
                scale_f = float(rng.uniform(0.55, 0.92))
                h_in, w_in = xb.shape[-2:]
                nh = max(16, round(h_in * scale_f))
                nw = max(16, round(w_in * scale_f))
                xb_small = func.interpolate(xb, size=(nh, nw), mode="bilinear", align_corners=False)
                ym_small = func.interpolate(yb_mask, size=(nh, nw), mode="nearest")
                pad_y = h_in - nh
                pad_x = w_in - nw
                top = int(rng.integers(0, pad_y + 1)) if pad_y > 0 else 0
                left = int(rng.integers(0, pad_x + 1)) if pad_x > 0 else 0
                xb = func.pad(xb_small, (left, pad_x - left, top, pad_y - top), mode="replicate")
                yb_mask = func.pad(
                    ym_small, (left, pad_x - left, top, pad_y - top), mode="constant", value=0.0
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                seg_logits, cls_logits = model(xb)
                loss = _compute_fpn_loss(seg_logits, cls_logits, yb_mask, yb_cls)
            scaled_loss: Any = scaler.scale(loss)
            scaled_loss.backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.item())
            steps += 1

        if scheduler is not None:
            scheduler.step()

        mean_epoch_loss = epoch_loss / float(max(steps, 1))
        if epoch == 0:
            initial_loss = mean_epoch_loss
        final_loss = mean_epoch_loss

    model.eval()
    ious: list[float] = []
    with torch.inference_mode():
        for start in range(0, num_samples, batch_size):
            xb = x_all[start : start + batch_size].to(target_device)
            yb_mask = y_mask_all[start : start + batch_size].to(target_device)
            seg_logits, _ = model(xb)
            pred_parent = torch.sigmoid(seg_logits[:, 0]) >= 0.5
            true_parent = yb_mask[:, 0] >= 0.5
            inter = (pred_parent & true_parent).sum(dim=(1, 2)).float()
            union = (pred_parent | true_parent).sum(dim=(1, 2)).float().clamp_min(1.0)
            ious.extend((inter / union).cpu().tolist())

    elapsed = time.perf_counter() - start_time
    metrics = NeuralFpnTrainMetrics(
        epochs=cfg.epochs,
        sample_count=num_samples,
        device=str(target_device),
        initial_loss=initial_loss,
        final_loss=final_loss,
        mean_parent_iou=float(sum(ious) / float(max(len(ious), 1))),
        train_seconds=elapsed,
    )
    return (model, metrics)


def save_checkpoint(
    model: HierarchicalMaskNet,
    path: Path,
    *,
    config: NeuralFpnConfig,
    metrics: NeuralFpnTrainMetrics | None = None,
) -> Path:
    """Save model weights and plain-dict config cleanly for ``weights_only=True`` loads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: dict[str, object] = {
        "state_dict": cpu_state,
        "config": {
            "input_size": config.input_size,
            "base_channels": config.base_channels,
            "parent_threshold": config.parent_threshold,
            "child_threshold": config.child_threshold,
            "boundary_suppress_weight": config.boundary_suppress_weight,
            "min_parent_area": config.min_parent_area,
            "min_child_area": config.min_child_area,
            "use_amp_on_cuda": config.use_amp_on_cuda,
            "refine_parent_crops": config.refine_parent_crops,
            "min_parent_crop_area_ratio": config.min_parent_crop_area_ratio,
            "crop_padding_ratio": config.crop_padding_ratio,
        },
    }
    if metrics is not None:
        payload["metrics"] = metrics.model_dump()
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: Path,
    *,
    device: str = "auto",
) -> tuple[HierarchicalMaskNet, NeuralFpnConfig]:
    """Load a ``HierarchicalMaskNet`` checkpoint using ``weights_only=True``."""
    if not path.is_file():
        msg = f"NeuralFpn checkpoint not found: '{path}'."
        raise FileNotFoundError(msg)
    target_device = resolve_torch_device(device)
    checkpoint = torch.load(path, map_location=target_device, weights_only=True)
    raw_cfg = checkpoint["config"]
    cfg = NeuralFpnConfig(
        input_size=int(raw_cfg["input_size"]),
        base_channels=int(raw_cfg["base_channels"]),
        parent_threshold=float(raw_cfg["parent_threshold"]),
        child_threshold=float(raw_cfg["child_threshold"]),
        boundary_suppress_weight=float(raw_cfg["boundary_suppress_weight"]),
        min_parent_area=float(raw_cfg["min_parent_area"]),
        min_child_area=float(raw_cfg["min_child_area"]),
        device=device,
        use_amp_on_cuda=bool(raw_cfg.get("use_amp_on_cuda", True)),
        weights_path=path,
        refine_parent_crops=bool(raw_cfg.get("refine_parent_crops", True)),
        min_parent_crop_area_ratio=float(raw_cfg.get("min_parent_crop_area_ratio", 0.22)),
        crop_padding_ratio=float(raw_cfg.get("crop_padding_ratio", 0.25)),
    )
    model = HierarchicalMaskNet(base_channels=cfg.base_channels).to(target_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return (model, cfg)


def _extract_components(
    prob_map: NDArray[np.float32],
    boundary_map: NDArray[np.float32],
    *,
    threshold: float,
    boundary_weight: float,
    min_area: float,
    role: RegionRole,
    class_label: str,
    prefix: str,
) -> list[DetectedRegion]:
    """Split a foreground probability map into ``DetectedRegion`` instances."""
    fg_mask = prob_map >= threshold
    fg_area = int(np.count_nonzero(fg_mask))
    if fg_area < min_area:
        return []
    sharp_boundary = np.maximum(boundary_map - 0.25, 0.0)
    core_mask = (prob_map - boundary_weight * sharp_boundary) >= (threshold * 0.65)
    seed_mask = np.logical_and(fg_mask, core_mask)
    if np.count_nonzero(seed_mask) < max(min_area, 0.65 * fg_area):
        seed_mask = fg_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        seed_mask.astype(np.uint8),
        connectivity=8,
    )
    kernel = np.ones((3, 3), dtype=np.uint8)
    regions: list[DetectedRegion] = []
    idx_out = 0
    for comp_idx in range(1, num_labels):
        comp_area = float(stats[comp_idx, cv2.CC_STAT_AREA])
        if comp_area < min_area * 0.45:
            continue
        comp_mask = (labels == comp_idx).astype(np.uint8) * 255
        if seed_mask is not fg_mask:
            dilated = cv2.dilate(comp_mask, kernel, iterations=2)
            other_cores = (labels > 0) & (labels != comp_idx)
            comp_mask = np.where((dilated > 0) & fg_mask & (~other_cores), 255, 0).astype(np.uint8)

        final_area = float(np.count_nonzero(comp_mask))
        if final_area < min_area:
            continue
        try:
            contour_pts, bbox, pose, _ = mask_to_contour_and_pose(comp_mask, min_area=min_area)
        except ValueError:
            continue

        conf = float(np.mean(prob_map[comp_mask > 0]))
        regions.append(
            DetectedRegion(
                region_id=f"{prefix}_{idx_out}",
                class_label=class_label,
                role=role,
                confidence=min(1.0, max(0.0, conf)),
                bbox=bbox,
                mask=comp_mask,
                contour_points=contour_pts,
                pose=pose,
            )
        )
        idx_out += 1
    return regions


class NeuralFpnDetector:
    """Offline-trainable ``RegionDetector`` backed by ``HierarchicalMaskNet``."""

    backend: LocalizationBackend = LocalizationBackend.NEURAL_FPN

    def __init__(
        self,
        *,
        config: NeuralFpnConfig | None = None,
        model: HierarchicalMaskNet | None = None,
    ) -> None:
        self.config = config if config is not None else NeuralFpnConfig()
        self.device = resolve_torch_device(self.config.device)

        if model is not None:
            self.model = model.to(self.device)
            self.model.eval()
        elif self.config.weights_path is not None:
            loaded_model, loaded_cfg = load_checkpoint(
                self.config.weights_path,
                device=self.config.device,
            )
            self.model = loaded_model
            self.config = loaded_cfg
        else:
            self.model = HierarchicalMaskNet(base_channels=self.config.base_channels).to(
                self.device
            )
            self.model.eval()

    def detect_regions(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        prompts: Sequence[str] | None = None,
    ) -> list[DetectedRegion]:
        """Predict parent and nested child ``DetectedRegion`` instances for ``image_rgb``."""
        _ = prompts
        height, width = image_rgb.shape[:2]
        inp = _preprocess_rgb(image_rgb, self.config.input_size).unsqueeze(0).to(self.device)
        use_amp = self.config.use_amp_on_cuda and self.device.type == "cuda"

        with torch.inference_mode():
            with torch.amp.autocast("cuda", enabled=use_amp):
                seg_logits, cls_logits = self.model(inp)
            probs = torch.sigmoid(seg_logits)
            if probs.shape[-2:] != (height, width):
                probs = func.interpolate(
                    probs,
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )

        probs_np = probs[0].detach().cpu().numpy().astype(np.float32)
        cls_idx = int(torch.argmax(cls_logits[0]).item())
        predicted_archetype = (
            ARCHETYPE_LABELS[cls_idx] if cls_idx < len(ARCHETYPE_LABELS) else "assembly"
        )

        boundary_map = probs_np[3]
        parents = _extract_components(
            probs_np[0],
            boundary_map,
            threshold=self.config.parent_threshold,
            boundary_weight=self.config.boundary_suppress_weight,
            min_area=self.config.min_parent_area,
            role="parent",
            class_label=predicted_archetype,
            prefix="fpn_parent",
        )
        if not parents:
            return []

        image_area = float(max(height * width, 1))
        needs_refine = self.config.refine_parent_crops and (
            len(parents) > 1
            or any(
                float(np.count_nonzero(p.mask > 0)) / image_area
                < self.config.min_parent_crop_area_ratio
                for p in parents
            )
        )
        if not needs_refine:
            parent_union = np.zeros((height, width), dtype=bool)
            for p in parents:
                parent_union |= p.mask > 0

            depth1_prob = np.where(parent_union, probs_np[1], 0.0).astype(np.float32)
            depth2_prob = np.where(parent_union, probs_np[2], 0.0).astype(np.float32)

            children_d1 = _extract_components(
                depth1_prob,
                boundary_map,
                threshold=self.config.child_threshold,
                boundary_weight=self.config.boundary_suppress_weight * 0.6,
                min_area=self.config.min_child_area,
                role="child",
                class_label="depth1_part",
                prefix="fpn_d1",
            )
            children_d2 = _extract_components(
                depth2_prob,
                boundary_map,
                threshold=self.config.child_threshold,
                boundary_weight=self.config.boundary_suppress_weight * 0.6,
                min_area=self.config.min_child_area,
                role="child",
                class_label="depth2_part",
                prefix="fpn_d2",
            )
            return [*parents, *children_d1, *children_d2]

        # Pass 2: batched square padded crop refinement per parent
        crop_windows: list[tuple[int, int, int, int]] = []
        crop_tensors: list[torch.Tensor] = []
        for p in parents:
            bw = p.bbox.width
            bh = p.bbox.height
            side = max(32, round(max(bw, bh) * (1.0 + 2.0 * self.config.crop_padding_ratio)))
            cx = p.bbox.x + 0.5 * bw
            cy = p.bbox.y + 0.5 * bh
            half = 0.5 * float(side)
            rx0 = max(0, round(cx - half))
            ry0 = max(0, round(cy - half))
            rx1 = min(width, rx0 + side)
            ry1 = min(height, ry0 + side)
            rx0 = max(0, rx1 - side)
            ry0 = max(0, ry1 - side)
            crop_windows.append((rx0, ry0, rx1, ry1))
            crop_tensors.append(
                _preprocess_rgb(image_rgb[ry0:ry1, rx0:rx1], self.config.input_size)
            )

        crop_batch = torch.stack(crop_tensors, dim=0).to(self.device)
        with torch.inference_mode():
            with torch.amp.autocast("cuda", enabled=use_amp):
                c_seg_logits, c_cls_logits = self.model(crop_batch)
            c_probs_all = torch.sigmoid(c_seg_logits).float()

        refined_parents: list[DetectedRegion] = []
        all_children_d1: list[DetectedRegion] = []
        all_children_d2: list[DetectedRegion] = []
        for idx, (p, (rx0, ry0, rx1, ry1)) in enumerate(zip(parents, crop_windows, strict=True)):
            ch_px = max(1, ry1 - ry0)
            cw_px = max(1, rx1 - rx0)
            c_probs = (
                func.interpolate(
                    c_probs_all[idx : idx + 1],
                    size=(ch_px, cw_px),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            p_cls_idx = int(torch.argmax(c_cls_logits[idx]).item())
            p_arch = (
                ARCHETYPE_LABELS[p_cls_idx] if p_cls_idx < len(ARCHETYPE_LABELS) else p.class_label
            )

            # Refine parent mask inside crop when valid; fall back to Pass 1 parent mask.
            refined_parent = DetectedRegion(
                region_id=p.region_id,
                class_label=p_arch,
                role="parent",
                confidence=p.confidence,
                bbox=p.bbox,
                mask=p.mask,
                contour_points=p.contour_points,
                pose=p.pose,
            )
            full_p_mask = p.mask
            local_p_candidates = _extract_components(
                c_probs[0],
                c_probs[3],
                threshold=self.config.parent_threshold,
                boundary_weight=self.config.boundary_suppress_weight,
                min_area=max(32.0, self.config.min_parent_area * 0.5),
                role="parent",
                class_label=p_arch,
                prefix=f"fpn_rp_{idx}",
            )
            if local_p_candidates:
                pass1_crop_bool = p.mask[ry0:ry1, rx0:rx1] > 0
                best_cand = max(
                    local_p_candidates,
                    key=lambda c: int(np.count_nonzero((c.mask > 0) & pass1_crop_bool)),
                )
                inter = int(np.count_nonzero((best_cand.mask > 0) & pass1_crop_bool))
                if inter >= 0.50 * max(int(np.count_nonzero(pass1_crop_bool)), 1):
                    canvas_p = np.zeros((height, width), dtype=np.uint8)
                    canvas_p[ry0:ry1, rx0:rx1] = best_cand.mask
                    try:
                        c_pts, c_bbox, c_pose, _ = mask_to_contour_and_pose(
                            canvas_p,
                            min_area=self.config.min_parent_area,
                        )
                        refined_parent = DetectedRegion(
                            region_id=p.region_id,
                            class_label=p_arch,
                            role="parent",
                            confidence=best_cand.confidence,
                            bbox=c_bbox,
                            mask=canvas_p,
                            contour_points=c_pts,
                            pose=c_pose,
                        )
                        full_p_mask = canvas_p
                    except ValueError:
                        pass
            refined_parents.append(refined_parent)

            p_bool = full_p_mask > 0
            d1_canvas = np.zeros((height, width), dtype=np.float32)
            d2_canvas = np.zeros((height, width), dtype=np.float32)
            edge_canvas = np.zeros((height, width), dtype=np.float32)
            d1_canvas[ry0:ry1, rx0:rx1] = c_probs[1]
            d2_canvas[ry0:ry1, rx0:rx1] = c_probs[2]
            edge_canvas[ry0:ry1, rx0:rx1] = c_probs[3]
            d1_canvas[~p_bool] = 0.0
            d2_canvas[~p_bool] = 0.0

            all_children_d1.extend(
                _extract_components(
                    d1_canvas,
                    edge_canvas,
                    threshold=self.config.child_threshold,
                    boundary_weight=self.config.boundary_suppress_weight * 0.6,
                    min_area=self.config.min_child_area,
                    role="child",
                    class_label="depth1_part",
                    prefix=f"fpn_p{idx}_d1",
                )
            )
            all_children_d2.extend(
                _extract_components(
                    d2_canvas,
                    edge_canvas,
                    threshold=self.config.child_threshold,
                    boundary_weight=self.config.boundary_suppress_weight * 0.6,
                    min_area=self.config.min_child_area,
                    role="child",
                    class_label="depth2_part",
                    prefix=f"fpn_p{idx}_d2",
                )
            )

        return [*refined_parents, *all_children_d1, *all_children_d2]
