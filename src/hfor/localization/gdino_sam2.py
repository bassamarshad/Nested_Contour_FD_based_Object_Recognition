"""Two-stage Grounding DINO + SAM 2 parent/child localization adapter."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from hfor.localization.hierarchy import mask_to_contour_and_pose
from hfor.localization.neural_localizer import resolve_torch_device
from hfor.localization.types import DetectedRegion, LocalizationBackend
from hfor.schema.graph import BoundingBox


@dataclass(frozen=True)
class BoxProposal:
    """Single promptable box detection returned by Grounding DINO or a test stub."""

    bbox: BoundingBox
    label: str
    confidence: float


BoxDetectorFn: TypeAlias = Callable[[NDArray[np.uint8], Sequence[str]], list[BoxProposal]]
MaskGeneratorFn: TypeAlias = Callable[
    [NDArray[np.uint8], Sequence[BoxProposal]],
    list[NDArray[np.uint8]],
]


class GroundingDinoSam2Config(BaseModel):
    """Configuration for Hugging Face Grounding DINO + SAM 2 localization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    detector_model_id: str = "IDEA-Research/grounding-dino-tiny"
    sam_model_id: str = "facebook/sam2.1-hiera-tiny"
    parent_prompts: tuple[str, ...] = ("assembly", "sign", "badge", "plate")
    child_prompts: tuple[str, ...] = ("emblem", "hole", "bolt", "cutout", "symbol", "bar")
    box_threshold: float = Field(default=0.30, gt=0.0, lt=1.0, allow_inf_nan=False)
    text_threshold: float = Field(default=0.25, gt=0.0, lt=1.0, allow_inf_nan=False)
    device: str = "auto"
    use_fp16_on_cuda: bool = True
    model_dir: Path = Path("/models")
    local_files_only: bool = True
    crop_padding_px: int = Field(default=12, ge=0, le=128)
    min_region_area: float = Field(default=24.0, ge=4.0, allow_inf_nan=False)


def _resolve_model_source(model_id: str, model_dir: Path) -> str:
    """Prefer a pre-mounted directory inside ``model_dir`` when available."""
    candidate_nested = model_dir / model_id
    if candidate_nested.exists():
        return str(candidate_nested)
    candidate_short = model_dir / model_id.split("/")[-1]
    if candidate_short.exists():
        return str(candidate_short)
    return model_id


def _call_post_process_grounded(
    processor: Any,
    outputs: Any,
    input_ids: Any,
    *,
    box_threshold: float,
    text_threshold: float,
    target_sizes: list[tuple[int, int]],
) -> Any:
    """Call Grounding DINO post-processing cleanly across ``transformers`` 4.x and 5.x."""
    fn = processor.post_process_grounded_object_detection
    params: dict[str, inspect.Parameter]
    try:
        params = dict(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        params = {}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {"target_sizes": target_sizes}
    if "threshold" in params and "box_threshold" not in params:
        kwargs["threshold"] = box_threshold
    elif "box_threshold" in params or has_var_kw:
        kwargs["box_threshold"] = box_threshold
    else:
        kwargs["threshold"] = box_threshold
    if "text_threshold" in params or has_var_kw:
        kwargs["text_threshold"] = text_threshold
    return fn(outputs, input_ids, **kwargs)


def _call_post_process_masks(
    processor: Any,
    pred_masks: Any,
    inputs: Any,
) -> Any:
    """Call SAM / SAM 2 mask post-processing cleanly across ``transformers`` 4.x and 5.x."""
    fn = processor.post_process_masks
    params: dict[str, inspect.Parameter]
    try:
        params = dict(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        params = {}
    orig_sizes = inputs["original_sizes"].cpu()
    if "reshaped_input_sizes" in inputs and "reshaped_input_sizes" in params:
        return fn(pred_masks.cpu(), orig_sizes, inputs["reshaped_input_sizes"].cpu())
    if "reshaped_input_sizes" in inputs and not params:
        return fn(pred_masks.cpu(), orig_sizes, inputs["reshaped_input_sizes"].cpu())
    return fn(pred_masks.cpu(), orig_sizes)


def _to_binary_mask_u8(
    selected: Any,
    *,
    height: int,
    width: int,
) -> NDArray[np.uint8]:
    arr = selected.detach().cpu().numpy() if hasattr(selected, "detach") else np.asarray(selected)
    if arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])[0]
    if arr.dtype == np.bool_:
        mask_u8 = arr.astype(np.uint8) * 255
    else:
        mask_u8 = (arr > 0).astype(np.uint8) * 255
    if mask_u8.shape != (height, width):
        mask_u8 = np.asarray(
            cv2.resize(mask_u8, (width, height), interpolation=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )
    return mask_u8


def cache_gdino_sam2_weights(
    model_dir: Path,
    *,
    detector_model_id: str = "IDEA-Research/grounding-dino-tiny",
    sam_model_id: str = "facebook/sam2.1-hiera-tiny",
) -> tuple[Path, Path]:
    """Download and persist Grounding DINO + SAM 2 weights into ``model_dir`` for ``:ro`` use."""
    from transformers import (
        AutoModelForMaskGeneration,
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    proc_cls: Any = AutoProcessor
    det_cls: Any = AutoModelForZeroShotObjectDetection
    sam_cls: Any = AutoModelForMaskGeneration

    det_target = model_dir / detector_model_id.split("/")[-1]
    det_target.mkdir(parents=True, exist_ok=True)
    det_proc = proc_cls.from_pretrained(detector_model_id, local_files_only=False)
    det_model = det_cls.from_pretrained(detector_model_id, local_files_only=False)
    det_proc.save_pretrained(det_target)
    det_model.save_pretrained(det_target)

    sam_target = model_dir / sam_model_id.split("/")[-1]
    sam_target.mkdir(parents=True, exist_ok=True)
    sam_proc = proc_cls.from_pretrained(sam_model_id, local_files_only=False)
    sam_model = sam_cls.from_pretrained(sam_model_id, local_files_only=False)
    sam_proc.save_pretrained(sam_target)
    sam_model.save_pretrained(sam_target)
    return det_target, sam_target


def _box_fallback_mask(
    height: int,
    width: int,
    bbox: BoundingBox,
) -> NDArray[np.uint8]:
    mask = np.zeros((height, width), dtype=np.uint8)
    x0 = max(0, min(width - 1, round(bbox.x_min)))
    y0 = max(0, min(height - 1, round(bbox.y_min)))
    x1 = max(x0 + 1, min(width, round(bbox.x_max)))
    y1 = max(y0 + 1, min(height, round(bbox.y_max)))
    mask[y0:y1, x0:x1] = 255
    return mask


class GroundingDinoSam2Detector:
    """Two-stage promptable ``RegionDetector`` using Grounding DINO + SAM 2."""

    backend: LocalizationBackend = LocalizationBackend.GDINO_SAM2

    def __init__(
        self,
        *,
        config: GroundingDinoSam2Config | None = None,
        box_detector_fn: BoxDetectorFn | None = None,
        mask_generator_fn: MaskGeneratorFn | None = None,
    ) -> None:
        self.config = config if config is not None else GroundingDinoSam2Config()
        self.device = resolve_torch_device(self.config.device)
        self._box_detector_fn = box_detector_fn
        self._mask_generator_fn = mask_generator_fn
        self._gdino_processor: Any = None
        self._gdino_model: Any = None
        self._sam_processor: Any = None
        self._sam_model: Any = None

    def _ensure_gdino(self) -> tuple[Any, Any]:
        if self._gdino_processor is not None and self._gdino_model is not None:
            return (self._gdino_processor, self._gdino_model)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        processor_cls: Any = AutoProcessor
        detector_cls: Any = AutoModelForZeroShotObjectDetection
        source = _resolve_model_source(self.config.detector_model_id, self.config.model_dir)
        try:
            processor = processor_cls.from_pretrained(
                source,
                local_files_only=self.config.local_files_only,
            )
            model = detector_cls.from_pretrained(
                source,
                local_files_only=self.config.local_files_only,
            )
        except (OSError, ValueError) as exc:
            msg = (
                f"Failed to load Grounding DINO model '{self.config.detector_model_id}' "
                f"(resolved source='{source}', local_files_only={self.config.local_files_only}). "
                f"Mount local Hugging Face weights under '{self.config.model_dir}' (:ro) or "
                "set local_files_only=False."
            )
            raise FileNotFoundError(msg) from exc

        model = model.to(self.device)
        model.eval()
        self._gdino_processor = processor
        self._gdino_model = model
        return (processor, model)

    def _ensure_sam2(self) -> tuple[Any, Any]:
        if self._sam_processor is not None and self._sam_model is not None:
            return (self._sam_processor, self._sam_model)
        from transformers import AutoModelForMaskGeneration, AutoProcessor

        processor_cls: Any = AutoProcessor
        sam_cls: Any = AutoModelForMaskGeneration
        source = _resolve_model_source(self.config.sam_model_id, self.config.model_dir)
        try:
            processor = processor_cls.from_pretrained(
                source,
                local_files_only=self.config.local_files_only,
            )
            model = sam_cls.from_pretrained(
                source,
                local_files_only=self.config.local_files_only,
            )
        except (OSError, ValueError) as exc:
            msg = (
                f"Failed to load SAM 2 model '{self.config.sam_model_id}' "
                f"(resolved source='{source}', local_files_only={self.config.local_files_only}). "
                f"Mount local Hugging Face weights under '{self.config.model_dir}' (:ro) or "
                "set local_files_only=False."
            )
            raise FileNotFoundError(msg) from exc

        model = model.to(self.device)
        model.eval()
        self._sam_processor = processor
        self._sam_model = model
        return (processor, model)

    def _detect_boxes(
        self,
        image_rgb: NDArray[np.uint8],
        prompts: Sequence[str],
    ) -> list[BoxProposal]:
        if self._box_detector_fn is not None:
            return self._box_detector_fn(image_rgb, prompts)

        processor, model = self._ensure_gdino()
        pil_img = Image.fromarray(image_rgb)
        text_prompt = ". ".join(p.strip() for p in prompts if p.strip())
        if text_prompt and not text_prompt.endswith("."):
            text_prompt += "."

        inputs = processor(images=pil_img, text=text_prompt, return_tensors="pt").to(self.device)
        use_fp16 = self.config.use_fp16_on_cuda and self.device.type == "cuda"
        with (
            torch.inference_mode(),
            torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16),
        ):
            outputs = model(**inputs)

        height, width = image_rgb.shape[:2]
        results = _call_post_process_grounded(
            processor,
            outputs,
            inputs.input_ids,
            box_threshold=self.config.box_threshold,
            text_threshold=self.config.text_threshold,
            target_sizes=[(height, width)],
        )
        proposals: list[BoxProposal] = []
        if not results:
            return proposals
        res = results[0]
        boxes = res["boxes"].detach().cpu().numpy()
        scores = res["scores"].detach().cpu().numpy()
        labels = res.get("text_labels", res.get("labels", ()))
        for idx, box in enumerate(boxes):
            x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            w = max(1.0, x1 - x0)
            h = max(1.0, y1 - y0)
            label = str(labels[idx]) if idx < len(labels) else "object"
            proposals.append(
                BoxProposal(
                    bbox=BoundingBox(x=x0, y=y0, width=w, height=h),
                    label=label,
                    confidence=float(scores[idx]),
                )
            )
        return proposals

    def _generate_masks(
        self,
        image_rgb: NDArray[np.uint8],
        proposals: Sequence[BoxProposal],
    ) -> list[NDArray[np.uint8]]:
        if not proposals:
            return []
        if self._mask_generator_fn is not None:
            return self._mask_generator_fn(image_rgb, proposals)

        processor, model = self._ensure_sam2()
        pil_img = Image.fromarray(image_rgb)
        input_boxes = [
            [[p.bbox.x_min, p.bbox.y_min, p.bbox.x_max, p.bbox.y_max] for p in proposals]
        ]
        inputs = processor(images=pil_img, input_boxes=input_boxes, return_tensors="pt").to(
            self.device
        )
        use_fp16 = self.config.use_fp16_on_cuda and self.device.type == "cuda"
        with (
            torch.inference_mode(),
            torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16),
        ):
            outputs = model(**inputs)

        post_masks = _call_post_process_masks(processor, outputs.pred_masks, inputs)
        height, width = image_rgb.shape[:2]
        masks: list[NDArray[np.uint8]] = []
        if not post_masks:
            return [_box_fallback_mask(height, width, p.bbox) for p in proposals]

        batch_masks = post_masks[0]
        iou_scores = getattr(outputs, "iou_scores", None)
        for idx, proposal in enumerate(proposals):
            if idx >= len(batch_masks):
                masks.append(_box_fallback_mask(height, width, proposal.bbox))
                continue
            cand = batch_masks[idx]
            if cand.ndim == 3 and cand.shape[0] > 1:
                best_k = 0
                if iou_scores is not None:
                    score_slice = iou_scores[0, idx] if iou_scores.ndim >= 3 else iou_scores[idx]
                    best_k = int(torch.argmax(score_slice).item())
                selected = cand[best_k]
            elif cand.ndim == 3:
                selected = cand[0]
            else:
                selected = cand
            mask_u8 = _to_binary_mask_u8(selected, height=height, width=width)
            if int(np.count_nonzero(mask_u8)) == 0:
                masks.append(_box_fallback_mask(height, width, proposal.bbox))
            else:
                masks.append(mask_u8)
        return masks

    def detect_regions(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        prompts: Sequence[str] | None = None,
    ) -> list[DetectedRegion]:
        """Run 2-stage parent detection + cropped child detection with SAM 2 segmentation."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            msg = f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}."
            raise ValueError(msg)
        height, width = image_rgb.shape[:2]
        active_parent_prompts = (
            tuple(prompts) if prompts is not None else self.config.parent_prompts
        )
        parent_boxes = self._detect_boxes(image_rgb, active_parent_prompts)
        if not parent_boxes:
            return []

        parent_masks = self._generate_masks(image_rgb, parent_boxes)
        regions: list[DetectedRegion] = []
        child_counter = 0

        for p_idx, (proposal, raw_mask) in enumerate(zip(parent_boxes, parent_masks, strict=True)):
            mask = np.where(raw_mask > 0, 255, 0).astype(np.uint8)
            try:
                contour_pts, bbox, pose, _ = mask_to_contour_and_pose(
                    mask,
                    min_area=self.config.min_region_area,
                )
            except ValueError:
                continue
            parent_region = DetectedRegion(
                region_id=f"gdino_parent_{p_idx}",
                class_label=proposal.label,
                role="parent",
                confidence=float(proposal.confidence),
                bbox=bbox,
                mask=mask,
                contour_points=contour_pts,
                pose=pose,
            )
            regions.append(parent_region)

            pad = self.config.crop_padding_px
            x0 = max(0, round(bbox.x_min) - pad)
            y0 = max(0, round(bbox.y_min) - pad)
            x1 = min(width, round(bbox.x_max) + pad)
            y1 = min(height, round(bbox.y_max) + pad)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue

            crop_rgb = np.ascontiguousarray(image_rgb[y0:y1, x0:x1])
            child_boxes = self._detect_boxes(crop_rgb, self.config.child_prompts)
            if not child_boxes:
                continue
            child_masks = self._generate_masks(crop_rgb, child_boxes)
            for c_prop, c_crop_mask in zip(child_boxes, child_masks, strict=True):
                full_mask = np.zeros((height, width), dtype=np.uint8)
                full_mask[y0:y1, x0:x1] = np.where(c_crop_mask > 0, 255, 0).astype(np.uint8)
                try:
                    c_pts, c_bbox, c_pose, _ = mask_to_contour_and_pose(
                        full_mask,
                        min_area=self.config.min_region_area,
                    )
                except ValueError:
                    continue
                regions.append(
                    DetectedRegion(
                        region_id=f"gdino_child_{child_counter}",
                        class_label=c_prop.label,
                        role="child",
                        confidence=float(c_prop.confidence),
                        bbox=c_bbox,
                        mask=full_mask,
                        contour_points=c_pts,
                        pose=c_pose,
                    )
                )
                child_counter += 1

        return regions
