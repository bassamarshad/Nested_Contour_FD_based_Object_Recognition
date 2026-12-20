"""Adaptive per-category operating-point calibration for Pass 2 anomaly scoring."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hfor.anomaly.types import (
    CategoryOperatingThreshold,
    FusedScorerConfig,
    ObjectFusedAnomalyResult,
)


class OperatingCalibrationConfig(BaseModel):
    """Configuration controlling nominal operating-point threshold calibration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_fpr: float = Field(default=0.05, gt=0.0, lt=0.5, allow_inf_nan=False)
    margin: float = Field(default=1.08, ge=1.0, le=3.0, allow_inf_nan=False)
    min_samples: int = Field(default=2, ge=1, le=1000)
    min_mem_trigger: float = Field(default=0.45, gt=0.0, le=10.0, allow_inf_nan=False)
    max_mem_trigger: float = Field(default=1.25, gt=0.0, le=10.0, allow_inf_nan=False)
    min_slot_mem_trigger: float = Field(default=0.45, gt=0.0, le=10.0, allow_inf_nan=False)
    max_slot_mem_trigger: float = Field(default=1.08, gt=0.0, le=10.0, allow_inf_nan=False)
    min_fused_threshold: float = Field(default=0.40, gt=0.0, le=10.0, allow_inf_nan=False)
    max_fused_threshold: float = Field(default=1.0, gt=0.0, le=10.0, allow_inf_nan=False)
    clamp_to_default_upper: bool = True


def _clamp_threshold(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def calibrate_operating_thresholds(
    nominal_results: Sequence[ObjectFusedAnomalyResult],
    *,
    base_config: FusedScorerConfig | None = None,
    cal_config: OperatingCalibrationConfig | None = None,
) -> dict[str, CategoryOperatingThreshold]:
    """Calibrate per-category operating thresholds from held-out nominal inspection results."""
    base = base_config if base_config is not None else FusedScorerConfig()
    cal = cal_config if cal_config is not None else OperatingCalibrationConfig()

    grouped: dict[str, list[ObjectFusedAnomalyResult]] = {}
    for res in nominal_results:
        grouped.setdefault(res.graph.object_class, []).append(res)

    mem_upper = (
        min(cal.max_mem_trigger, base.mem_trigger)
        if cal.clamp_to_default_upper
        else cal.max_mem_trigger
    )
    slot_upper = (
        min(cal.max_slot_mem_trigger, base.slot_mem_trigger)
        if cal.clamp_to_default_upper
        else cal.max_slot_mem_trigger
    )
    fused_upper = (
        min(cal.max_fused_threshold, base.fused_threshold)
        if cal.clamp_to_default_upper
        else cal.max_fused_threshold
    )
    q_level = float(max(0.0, min(1.0, 1.0 - cal.target_fpr)))

    calibrated: dict[str, CategoryOperatingThreshold] = {}
    for category, group in sorted(grouped.items()):
        if len(group) < cal.min_samples:
            continue

        mem_arr = np.asarray([float(r.max_memory_score) for r in group], dtype=np.float64)
        fused_arr = np.asarray([float(r.max_fused_score) for r in group], dtype=np.float64)

        slot_vals: list[float] = []
        for r in group:
            root_id = r.graph.root_node_id
            for nid, nscore in r.node_scores.items():
                if nid != root_id:
                    slot_vals.append(float(nscore.memory_bank_score))

        mem_q = float(np.quantile(mem_arr, q_level))
        mem_trig = _clamp_threshold(
            mem_q * cal.margin,
            cal.min_mem_trigger,
            max(cal.min_mem_trigger, mem_upper),
        )

        if slot_vals:
            slot_arr = np.asarray(slot_vals, dtype=np.float64)
            slot_q = float(np.quantile(slot_arr, q_level))
            slot_trig = _clamp_threshold(
                slot_q * cal.margin,
                cal.min_slot_mem_trigger,
                max(cal.min_slot_mem_trigger, slot_upper),
            )
        else:
            slot_trig = float(base.slot_mem_trigger)

        fused_q = float(np.quantile(fused_arr, q_level))
        fused_thr = _clamp_threshold(
            fused_q * cal.margin,
            cal.min_fused_threshold,
            max(cal.min_fused_threshold, fused_upper),
        )

        calibrated[category] = CategoryOperatingThreshold(
            mem_trigger=mem_trig,
            slot_mem_trigger=slot_trig,
            fused_threshold=fused_thr,
            target_fpr=cal.target_fpr,
            calibration_sample_count=len(group),
            nominal_p99=float(np.quantile(mem_arr, 0.99)),
            nominal_max=float(np.max(mem_arr)),
        )

    return calibrated
