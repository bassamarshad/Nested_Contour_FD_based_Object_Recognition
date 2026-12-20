"""Ultralytics YOLO + optional SAM 2 parent/child localization adapter."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from hfor.localization.hierarchy import mask_to_contour_and_pose
from hfor.localization.neural_localizer import resolve_torch_device
from hfor.localization.types import DetectedRegion, LocalizationBackend, RegionRole
from hfor.schema.graph import BoundingBox


@dataclass(frozen=True)
class YoloRawDetection:
    """Normalized detection output from Ultralytics YOLO or an offline test stub."""

    bbox: BoundingBox
    label: str
    confidence: float
    mask: NDArray[np.uint8] | None = None


YoloRunnerFn: TypeAlias = Callable[[NDArray[np.uint8]], list[YoloRawDetection]]
Sam2RunnerFn: TypeAlias = Callable[
    [NDArray[np.uint8], Sequence[BoundingBox]],
    list[NDArray[np.uint8]],
]


class YoloSam2Config(BaseModel):
    """Configuration for Ultralytics YOLO detection/seg with optional SAM 2 refinement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    yolo_weights: Path | str = Path("/models/yolo11n-seg.pt")
    sam2_weights: Path | str | None = None
    parent_class_names: tuple[str, ...] = (
        "octagonal_sign",
        "circular_badge",
        "rectangular_plate",
        "assembly",
        "parent",
    )
    child_class_names: tuple[str, ...] = ()
    conf_threshold: float = Field(default=0.25, gt=0.0, lt=1.0, allow_inf_nan=False)
    iou_threshold: float = Field(default=0.45, gt=0.0, lt=1.0, allow_inf_nan=False)
    imgsz: int = Field(default=640, ge=64, le=2048)
    device: str = "auto"
    use_fp16_on_cuda: bool = True
    local_files_only: bool = True
    min_region_area: float = Field(default=24.0, ge=4.0, allow_inf_nan=False)


def cache_yolo_weights(
    model_dir: Path,
    *,
    yolo_model: str = "yolo11n-seg.pt",
    sam2_model: str | None = None,
) -> tuple[Path, Path | None]:
    """Download and persist Ultralytics YOLO (and optional SAM 2) weights into ``model_dir``."""
    import ultralytics

    model_dir.mkdir(parents=True, exist_ok=True)
    ultralytics_mod: Any = ultralytics

    yolo_target = model_dir / Path(yolo_model).name
    if not yolo_target.is_file():
        yolo_obj = ultralytics_mod.YOLO(str(yolo_target))
        ckpt_path = Path(str(getattr(yolo_obj, "ckpt_path", yolo_target)))
        cwd_fallback = Path.cwd() / Path(yolo_model).name
        if ckpt_path.is_file() and ckpt_path.resolve() != yolo_target.resolve():
            shutil.copy2(ckpt_path, yolo_target)
        elif cwd_fallback.is_file() and cwd_fallback.resolve() != yolo_target.resolve():
            shutil.copy2(cwd_fallback, yolo_target)

    sam_target: Path | None = None
    if sam2_model is not None:
        sam_target = model_dir / Path(sam2_model).name
        if not sam_target.is_file():
            sam_obj = ultralytics_mod.SAM(str(sam_target))
            sam_ckpt = Path(str(getattr(sam_obj, "ckpt_path", sam_target)))
            sam_cwd_fallback = Path.cwd() / Path(sam2_model).name
            if sam_ckpt.is_file() and sam_ckpt.resolve() != sam_target.resolve():
                shutil.copy2(sam_ckpt, sam_target)
            elif sam_cwd_fallback.is_file() and sam_cwd_fallback.resolve() != sam_target.resolve():
                shutil.copy2(sam_cwd_fallback, sam_target)
    return yolo_target, sam_target


def _box_to_mask(height: int, width: int, bbox: BoundingBox) -> NDArray[np.uint8]:
    mask = np.zeros((height, width), dtype=np.uint8)
    x0 = max(0, min(width - 1, round(bbox.x_min)))
    y0 = max(0, min(height - 1, round(bbox.y_min)))
    x1 = max(x0 + 1, min(width, round(bbox.x_max)))
    y1 = max(y0 + 1, min(height, round(bbox.y_max)))
    mask[y0:y1, x0:x1] = 255
    return mask


class YoloSam2Detector:
    """``RegionDetector`` combining Ultralytics YOLO with optional SAM 2 mask refinement."""

    backend: LocalizationBackend = LocalizationBackend.YOLO_SAM2

    def __init__(
        self,
        *,
        config: YoloSam2Config | None = None,
        yolo_runner: YoloRunnerFn | None = None,
        sam2_runner: Sam2RunnerFn | None = None,
    ) -> None:
        self.config = config if config is not None else YoloSam2Config()
        self.device = resolve_torch_device(self.config.device)
        self._yolo_runner = yolo_runner
        self._sam2_runner = sam2_runner
        self._yolo_model: Any = None
        self._sam2_model: Any = None

    def _ensure_yolo(self) -> Any:
        if self._yolo_model is not None:
            return self._yolo_model
        weights_path = Path(self.config.yolo_weights)
        if self.config.local_files_only and not weights_path.is_file():
            msg = (
                f"YOLO weights not found at '{weights_path}' with local_files_only=True. "
                "Mount weights under '/models:ro' or pass a valid checkpoint path."
            )
            raise FileNotFoundError(msg)
        import ultralytics

        ultralytics_mod: Any = ultralytics
        self._yolo_model = ultralytics_mod.YOLO(str(self.config.yolo_weights))
        return self._yolo_model

    def _ensure_sam2(self) -> Any:
        if self._sam2_model is not None:
            return self._sam2_model
        if self.config.sam2_weights is None:
            msg = "sam2_weights must be set when running Ultralytics SAM 2 refinement."
            raise ValueError(msg)
        weights_path = Path(self.config.sam2_weights)
        if self.config.local_files_only and not weights_path.is_file():
            msg = (
                f"SAM 2 weights not found at '{weights_path}' with local_files_only=True. "
                "Mount weights under '/models:ro' or pass a valid checkpoint path."
            )
            raise FileNotFoundError(msg)
        import ultralytics

        ultralytics_mod: Any = ultralytics
        self._sam2_model = ultralytics_mod.SAM(str(self.config.sam2_weights))
        return self._sam2_model

    def _run_yolo(self, image_rgb: NDArray[np.uint8]) -> list[YoloRawDetection]:
        if self._yolo_runner is not None:
            return self._yolo_runner(image_rgb)

        model = self._ensure_yolo()
        half = self.config.use_fp16_on_cuda and self.device.type == "cuda"
        results = model.predict(
            source=image_rgb,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            imgsz=self.config.imgsz,
            device=str(self.device),
            half=half,
            verbose=False,
        )
        detections: list[YoloRawDetection] = []
        if not results:
            return detections
        res = results[0]
        names: dict[int, str] = getattr(res, "names", {})
        boxes = getattr(res, "boxes", None)
        masks_obj = getattr(res, "masks", None)
        masks_data = masks_obj.data.detach().cpu().numpy() if masks_obj is not None else None
        masks_xy = getattr(masks_obj, "xy", None) if masks_obj is not None else None
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        height, width = image_rgb.shape[:2]

        for idx in range(len(xyxy)):
            x0, y0, x1, y1 = (float(v) for v in xyxy[idx])
            cls_id = int(clss[idx])
            label = str(names.get(cls_id, f"class_{cls_id}"))
            mask: NDArray[np.uint8] | None = None
            if masks_xy is not None and idx < len(masks_xy) and len(masks_xy[idx]) >= 3:
                poly_mask = np.zeros((height, width), dtype=np.uint8)
                pts = np.rint(np.asarray(masks_xy[idx], dtype=np.float64)).astype(np.int32)
                cv2.fillPoly(poly_mask, [pts], 255.0, lineType=cv2.LINE_8)
                if np.any(poly_mask):
                    mask = poly_mask
            if mask is None and masks_data is not None and idx < len(masks_data):
                raw = (masks_data[idx] > 0.5).astype(np.uint8) * 255
                if raw.shape != (height, width):
                    raw = np.asarray(
                        cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST),
                        dtype=np.uint8,
                    )
                mask = raw
            detections.append(
                YoloRawDetection(
                    bbox=BoundingBox(
                        x=x0,
                        y=y0,
                        width=max(1.0, x1 - x0),
                        height=max(1.0, y1 - y0),
                    ),
                    label=label,
                    confidence=float(confs[idx]),
                    mask=mask,
                )
            )
        return detections

    def _run_sam2(
        self,
        image_rgb: NDArray[np.uint8],
        boxes: Sequence[BoundingBox],
    ) -> list[NDArray[np.uint8]]:
        if not boxes:
            return []
        if self._sam2_runner is not None:
            return self._sam2_runner(image_rgb, boxes)

        model = self._ensure_sam2()
        bboxes = [[b.x_min, b.y_min, b.x_max, b.y_max] for b in boxes]
        results = model.predict(
            source=image_rgb,
            bboxes=bboxes,
            device=str(self.device),
            verbose=False,
        )
        height, width = image_rgb.shape[:2]
        if not results or getattr(results[0], "masks", None) is None:
            return [_box_to_mask(height, width, b) for b in boxes]
        masks_data = results[0].masks.data.detach().cpu().numpy()
        out: list[NDArray[np.uint8]] = []
        for idx, b in enumerate(boxes):
            if idx < len(masks_data):
                raw = (masks_data[idx] > 0.5).astype(np.uint8) * 255
                out.append(raw if raw.shape == (height, width) else _box_to_mask(height, width, b))
            else:
                out.append(_box_to_mask(height, width, b))
        return out

    def _resolve_role(self, label: str) -> RegionRole:
        if label in self.config.parent_class_names:
            return "parent"
        if self.config.child_class_names:
            return "child" if label in self.config.child_class_names else "unknown"
        if self.config.parent_class_names:
            return "child"
        return "unknown"

    def detect_regions(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        prompts: Sequence[str] | None = None,
    ) -> list[DetectedRegion]:
        """Run YOLO detection/segmentation with optional SAM 2 mask refinement."""
        _ = prompts
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            msg = f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}."
            raise ValueError(msg)
        height, width = image_rgb.shape[:2]
        raw_dets = self._run_yolo(image_rgb)
        if not raw_dets:
            return []

        missing_indices = [idx for idx, det in enumerate(raw_dets) if det.mask is None]
        refined_masks: dict[int, NDArray[np.uint8]] = {}
        if missing_indices:
            missing_boxes = [raw_dets[idx].bbox for idx in missing_indices]
            if self._sam2_runner is not None or self.config.sam2_weights is not None:
                sam_masks = self._run_sam2(image_rgb, missing_boxes)
                for idx, mask in zip(missing_indices, sam_masks, strict=True):
                    refined_masks[idx] = mask
            else:
                for idx, box in zip(missing_indices, missing_boxes, strict=True):
                    refined_masks[idx] = _box_to_mask(height, width, box)

        regions: list[DetectedRegion] = []
        for idx, det in enumerate(raw_dets):
            raw_mask = det.mask if det.mask is not None else refined_masks[idx]
            mask = np.where(raw_mask > 0, 255, 0).astype(np.uint8)
            try:
                contour_pts, bbox, pose, _ = mask_to_contour_and_pose(
                    mask,
                    min_area=self.config.min_region_area,
                )
            except ValueError:
                continue
            regions.append(
                DetectedRegion(
                    region_id=f"yolo_{idx}",
                    class_label=det.label,
                    role=self._resolve_role(det.label),
                    confidence=float(det.confidence),
                    bbox=bbox,
                    mask=mask,
                    contour_points=contour_pts,
                    pose=pose,
                )
            )
        return regions
