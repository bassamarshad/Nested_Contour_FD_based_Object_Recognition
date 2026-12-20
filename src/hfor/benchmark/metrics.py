"""Pure-NumPy/OpenCV industrial evaluation metrics (AUROC, AUPRO, mask Dice/IoU)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


def compute_roc_auc(
    y_true: NDArray[np.bool_] | NDArray[np.integer[Any]] | Sequence[int] | Sequence[bool],
    y_score: NDArray[np.floating[Any]] | Sequence[float],
) -> float:
    """Compute exact trapezoidal ROC AUC with proper tie handling (no scikit-learn needed).

    Matches ``sklearn.metrics.roc_auc_score`` to floating-point precision, including tied scores.
    Raises ``ValueError`` if ``y_true`` and ``y_score`` differ in length or contain only one class.
    """
    labels = np.asarray(y_true, dtype=np.bool_).reshape(-1)
    scores = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if labels.shape[0] != scores.shape[0]:
        msg = (
            f"y_true and y_score must have equal length, got {labels.shape[0]} vs "
            f"{scores.shape[0]}."
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(scores)):
        msg = "y_score must contain only finite values."
        raise ValueError(msg)

    n_pos = int(np.count_nonzero(labels))
    n_neg = int(labels.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        msg = f"ROC AUC requires both positive and negative samples (got pos={n_pos}, neg={n_neg})."
        raise ValueError(msg)

    # Sort descending by score; group identical scores so ties form diagonal ROC segments.
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]

    distinct_value_indices = np.where(np.diff(sorted_scores) != 0)[0]
    threshold_idxs = np.r_[distinct_value_indices, sorted_labels.size - 1]

    tps = np.cumsum(sorted_labels, dtype=np.float64)[threshold_idxs]
    fps = (1.0 + threshold_idxs.astype(np.float64)) - tps

    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]

    tpr = tps / float(n_pos)
    fpr = fps / float(n_neg)
    auc = float(np.trapezoid(tpr, fpr))
    return float(np.clip(auc, 0.0, 1.0))


def _downsample_pair(
    mask: NDArray[np.uint8],
    score_map: NDArray[np.float32],
    max_side: int | None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    h, w = mask.shape
    if max_side is None or max(h, w) <= max_side:
        return mask, score_map
    scale = float(max_side) / float(max(h, w))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    small_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    small_score = cv2.resize(score_map, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return np.asarray(small_mask, dtype=np.uint8), np.asarray(small_score, dtype=np.float32)


def compute_pixel_aupro(
    gt_masks: Sequence[NDArray[np.uint8]],
    score_maps: Sequence[NDArray[np.float32]],
    *,
    max_fpr: float = 0.30,
    num_thresholds: int = 200,
    max_side: int | None = 512,
) -> float:
    """Compute MVTec-AD Per-Region Overlap AUC integrated up to ``FPR <= max_fpr``.

    Vectorized using sorted background scores and per-connected-component sorted foreground
    scores so high-resolution inspection datasets evaluate in milliseconds with zero SciPy deps.
    """
    if len(gt_masks) != len(score_maps):
        msg = (
            f"gt_masks and score_maps must have equal length, got {len(gt_masks)} vs "
            f"{len(score_maps)}."
        )
        raise ValueError(msg)
    if not (0.0 < max_fpr <= 1.0):
        msg = f"max_fpr must be in (0.0, 1.0], got {max_fpr}."
        raise ValueError(msg)
    if num_thresholds < 2:
        msg = f"num_thresholds must be >= 2, got {num_thresholds}."
        raise ValueError(msg)

    region_scores_list: list[NDArray[np.float32]] = []
    bg_chunks: list[NDArray[np.float32]] = []

    for raw_mask, raw_map in zip(gt_masks, score_maps, strict=True):
        if raw_mask.ndim != 2 or raw_map.ndim != 2:
            msg = "gt_masks and score_maps entries must be 2D arrays."
            raise ValueError(msg)
        mask_u8 = np.asarray((raw_mask > 0).astype(np.uint8), dtype=np.uint8)
        s_map = np.asarray(raw_map, dtype=np.float32)
        if s_map.shape != mask_u8.shape:
            s_map = np.asarray(
                cv2.resize(
                    s_map,
                    (mask_u8.shape[1], mask_u8.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                ),
                dtype=np.float32,
            )
        mask_u8, s_map = _downsample_pair(mask_u8, s_map, max_side)

        bg_vals = s_map[mask_u8 == 0]
        if bg_vals.size > 0:
            bg_chunks.append(bg_vals)

        if np.any(mask_u8):
            num_labels, labels = cv2.connectedComponents(mask_u8, connectivity=8)
            for label_idx in range(1, num_labels):
                comp_vals = s_map[labels == label_idx]
                if comp_vals.size > 0:
                    region_scores_list.append(np.sort(comp_vals))

    if not region_scores_list:
        msg = "compute_pixel_aupro requires at least one non-empty ground-truth defect region."
        raise ValueError(msg)
    if not bg_chunks:
        msg = "compute_pixel_aupro requires background pixels to evaluate FPR."
        raise ValueError(msg)

    bg_all = np.concatenate(bg_chunks, axis=0)
    bg_sorted = np.sort(bg_all)
    n_bg = float(bg_sorted.size)

    # Sample quantile thresholds spanning the top ``max_fpr`` of background scores plus
    # foreground quantiles and an upper sentinel so constant-value step maps (e.g., 0 outside
    # mask, >0 inside defect) evaluate accurately at FPR=0 instead of skipping to FPR=1.
    q_low = max(0.0, 1.0 - max_fpr)
    quantiles = np.linspace(1.0, q_low, num=num_thresholds, dtype=np.float64)
    bg_thresholds = np.quantile(bg_sorted, quantiles)
    fg_min = min(float(reg[0]) for reg in region_scores_list)
    fg_max = max(float(reg[-1]) for reg in region_scores_list)
    fg_thresholds = np.linspace(fg_min, fg_max, num=min(num_thresholds, 64), dtype=np.float64)
    global_max = max(float(bg_sorted[-1]), fg_max)
    # Include the threshold just above the highest background value when foreground exceeds it.
    step_above_bg = np.array(
        [np.nextafter(float(bg_sorted[-1]), np.float64(np.inf))],
        dtype=np.float64,
    )
    thresholds = np.unique(np.r_[bg_thresholds, fg_thresholds, step_above_bg, global_max + 1e-6])[
        ::-1
    ]

    # FPR(t) = count(bg >= t) / n_bg
    bg_pos = np.searchsorted(bg_sorted, thresholds, side="left")
    fprs = (n_bg - bg_pos.astype(np.float64)) / n_bg

    # Mean Per-Region Overlap(t) = mean_r(count(region_r >= t) / len(region_r))
    pro_sum = np.zeros_like(thresholds, dtype=np.float64)
    for reg_sorted in region_scores_list:
        pos = np.searchsorted(reg_sorted, thresholds, side="left")
        pro_sum += (float(reg_sorted.size) - pos.astype(np.float64)) / float(reg_sorted.size)
    pros = pro_sum / float(len(region_scores_list))

    # Sort ascending by FPR, then ascending by PRO so vertical jumps at fixed FPR have dx=0
    # and the segment entering FPR=1.0 lands at the lowest PRO for that FPR (exact step integral).
    order = np.lexsort((pros, fprs))
    fprs_s = fprs[order]
    pros_s = pros[order]

    # Anchor at (0, 0) if the first sample already has FPR > 0.
    if fprs_s[0] > 0.0:
        fprs_s = np.r_[0.0, fprs_s]
        pros_s = np.r_[0.0, pros_s]

    # Integrate exact segments up to max_fpr, linearly interpolating across the straddling segment.
    f_eval_list: list[float] = []
    p_eval_list: list[float] = []
    for idx in range(fprs_s.size):
        f_cur = float(fprs_s[idx])
        p_cur = float(pros_s[idx])
        if f_cur <= max_fpr:
            f_eval_list.append(f_cur)
            p_eval_list.append(p_cur)
        else:
            if f_eval_list and f_eval_list[-1] < max_fpr:
                f_prev = f_eval_list[-1]
                p_prev = p_eval_list[-1]
                frac = (max_fpr - f_prev) / max(f_cur - f_prev, 1e-12)
                f_eval_list.append(max_fpr)
                p_eval_list.append(p_prev + frac * (p_cur - p_prev))
            break

    if len(f_eval_list) < 2:
        return 0.0

    aupro = float(np.trapezoid(np.asarray(p_eval_list), np.asarray(f_eval_list)) / max_fpr)
    return float(np.clip(aupro, 0.0, 1.0))


def compute_mask_dice_iou(
    gt_masks: Sequence[NDArray[np.uint8]],
    score_maps: Sequence[NDArray[np.float32]],
    *,
    threshold: float = 1.0,
) -> tuple[float, float]:
    """Compute mean Dice and mean IoU over samples with non-empty ground-truth masks."""
    if len(gt_masks) != len(score_maps):
        msg = (
            f"gt_masks and score_maps must have equal length, got {len(gt_masks)} vs "
            f"{len(score_maps)}."
        )
        raise ValueError(msg)

    dices: list[float] = []
    ious: list[float] = []
    for raw_mask, raw_map in zip(gt_masks, score_maps, strict=True):
        gt_bin = raw_mask > 0
        gt_area = int(np.count_nonzero(gt_bin))
        if gt_area == 0:
            continue
        s_map = np.asarray(raw_map, dtype=np.float32)
        if s_map.shape != gt_bin.shape:
            s_map = np.asarray(
                cv2.resize(
                    s_map,
                    (gt_bin.shape[1], gt_bin.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                ),
                dtype=np.float32,
            )
        pred_bin = s_map >= threshold
        pred_area = int(np.count_nonzero(pred_bin))
        inter = int(np.count_nonzero(gt_bin & pred_bin))
        union = gt_area + pred_area - inter
        denom_dice = gt_area + pred_area
        dices.append((2.0 * float(inter)) / float(denom_dice) if denom_dice > 0 else 0.0)
        ious.append(float(inter) / float(union) if union > 0 else 0.0)

    if not dices:
        return (0.0, 0.0)
    return (float(np.mean(dices)), float(np.mean(ious)))
