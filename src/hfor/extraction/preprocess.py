"""Image preprocessing and segmentation for RETR_TREE contour extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

ThresholdMethod: TypeAlias = Literal["otsu", "adaptive", "fixed", "canny"]


class PreprocessConfig(BaseModel):
    """Configuration for grayscale normalization, denoising, and binarization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: ThresholdMethod = "otsu"
    fixed_threshold: int = Field(default=127, ge=0, le=255)
    adaptive_block_size: int = Field(default=31, ge=3, le=255)
    adaptive_c: float = Field(default=5.0, allow_inf_nan=False)
    canny_low: float = Field(default=50.0, ge=0.0, le=255.0, allow_inf_nan=False)
    canny_high: float = Field(default=150.0, ge=1.0, le=255.0, allow_inf_nan=False)
    blur_sigma: float = Field(default=0.5, ge=0.0, le=5.0, allow_inf_nan=False)
    morph_close_kernel: int = Field(default=0, ge=0, le=15)
    morph_open_kernel: int = Field(default=0, ge=0, le=15)
    invert: bool | None = None

    @model_validator(mode="after")
    def _validate_preprocess_params(self) -> PreprocessConfig:
        if self.adaptive_block_size % 2 == 0:
            msg = f"adaptive_block_size must be odd, got {self.adaptive_block_size}."
            raise ValueError(msg)
        if self.canny_high <= self.canny_low:
            msg = f"canny_high ({self.canny_high}) must exceed canny_low ({self.canny_low})."
            raise ValueError(msg)
        if self.morph_close_kernel != 0 and self.morph_close_kernel % 2 == 0:
            msg = f"morph_close_kernel must be 0 or odd, got {self.morph_close_kernel}."
            raise ValueError(msg)
        if self.morph_open_kernel != 0 and self.morph_open_kernel % 2 == 0:
            msg = f"morph_open_kernel must be 0 or odd, got {self.morph_open_kernel}."
            raise ValueError(msg)
        return self


@dataclass(frozen=True)
class PreprocessResult:
    """Output of image preprocessing prior to contour tree extraction."""

    grayscale: NDArray[np.uint8]
    binary: NDArray[np.uint8]
    method: ThresholdMethod
    threshold_value: float | None
    inverted: bool


def to_grayscale_uint8(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Validate and convert an image array into 2D contiguous ``uint8`` grayscale."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        msg = f"Expected uint8 image array, got dtype={arr.dtype}."
        raise ValueError(msg)
    if arr.size == 0:
        msg = "Input image must not be empty."
        raise ValueError(msg)

    if arr.ndim == 2:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.ascontiguousarray(arr[:, :, 0], dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        return np.ascontiguousarray(gray, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        return np.ascontiguousarray(gray, dtype=np.uint8)

    msg = f"Expected image shape (H, W) or (H, W, 1|3|4), got {arr.shape}."
    raise ValueError(msg)


def _border_is_foreground(binary: NDArray[np.uint8]) -> bool:
    """Return True if the 1-pixel outer border of ``binary`` is predominantly white."""
    top = binary[0, :]
    bottom = binary[-1, :]
    left = binary[:, 0]
    right = binary[:, -1]
    border = np.concatenate((top, bottom, left, right))
    return float(np.mean(border > 0)) > 0.5


def preprocess_image(
    image: NDArray[np.uint8],
    config: PreprocessConfig | None = None,
) -> PreprocessResult:
    """Convert ``image`` to grayscale, denoise, segment, and normalize binary polarity."""
    cfg = config if config is not None else PreprocessConfig()
    grayscale = to_grayscale_uint8(image)

    if cfg.blur_sigma > 0.0:
        blurred = cv2.GaussianBlur(
            grayscale,
            (0, 0),
            sigmaX=cfg.blur_sigma,
            sigmaY=cfg.blur_sigma,
        )
        work = np.asarray(blurred, dtype=np.uint8)
    else:
        work = grayscale

    threshold_value: float | None = None
    if cfg.method == "otsu":
        thresh_val, raw_bin = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold_value = float(thresh_val)
        binary = np.asarray(raw_bin, dtype=np.uint8)
    elif cfg.method == "fixed":
        thresh_val, raw_bin = cv2.threshold(
            work,
            cfg.fixed_threshold,
            255,
            cv2.THRESH_BINARY,
        )
        threshold_value = float(thresh_val)
        binary = np.asarray(raw_bin, dtype=np.uint8)
    elif cfg.method == "adaptive":
        raw_bin = cv2.adaptiveThreshold(
            work,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            cfg.adaptive_block_size,
            cfg.adaptive_c,
        )
        binary = np.asarray(raw_bin, dtype=np.uint8)
    elif cfg.method == "canny":
        edges = cv2.Canny(work, cfg.canny_low, cfg.canny_high)
        close_k = cfg.morph_close_kernel if cfg.morph_close_kernel > 0 else 3
        kernel = np.ones((close_k, close_k), dtype=np.uint8)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        binary = np.asarray(closed, dtype=np.uint8)
    else:
        msg = f"Unsupported thresholding method: {cfg.method}"
        raise ValueError(msg)

    should_invert = cfg.invert is True or (
        cfg.invert is None and cfg.method != "canny" and _border_is_foreground(binary)
    )
    inverted = False
    if should_invert:
        binary = np.asarray(cv2.bitwise_not(binary), dtype=np.uint8)
        inverted = True

    if cfg.morph_open_kernel > 0:
        open_kernel = np.ones((cfg.morph_open_kernel, cfg.morph_open_kernel), dtype=np.uint8)
        binary = np.asarray(cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel), dtype=np.uint8)

    if cfg.morph_close_kernel > 0 and cfg.method != "canny":
        close_kernel = np.ones((cfg.morph_close_kernel, cfg.morph_close_kernel), dtype=np.uint8)
        binary = np.asarray(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel), dtype=np.uint8)

    return PreprocessResult(
        grayscale=grayscale,
        binary=np.ascontiguousarray(binary, dtype=np.uint8),
        method=cfg.method,
        threshold_value=threshold_value,
        inverted=inverted,
    )
