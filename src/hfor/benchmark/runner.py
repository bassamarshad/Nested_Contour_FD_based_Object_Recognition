"""Pass 2 vs. Pass 1 cross-host evaluation runner and JSON/Markdown report exporter."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from hfor import __version__
from hfor.anomaly.calibration import OperatingCalibrationConfig
from hfor.anomaly.pipeline import Pass2AnomalyPipeline
from hfor.anomaly.scorer import collect_predicted_anomaly_bboxes
from hfor.anomaly.types import FusedScorerConfig, ObjectFusedAnomalyResult
from hfor.benchmark.metrics import (
    compute_mask_dice_iou,
    compute_pixel_aupro,
    compute_roc_auc,
)
from hfor.benchmark.types import (
    BenchmarkConfig,
    BenchmarkMode,
    BenchmarkReport,
    CategoryBenchmarkMetrics,
    ComparativeBenchmarkEntry,
    ComparativeBenchmarkReport,
    LatencyTelemetry,
    ModalityAblationRow,
    MultiObjectBenchmarkResult,
    PerAnomalyMetrics,
    SplitBenchmarkResult,
)
from hfor.datasets import (
    ALL_SYNTHETIC_ANOMALY_TYPES,
    DEFAULT_APPEARANCE_DEFECT_KINDS,
    DEFAULT_JEPA_MISMATCH_KINDS,
    PASS1_ANOMALY_TYPES,
    AssemblyType,
    GeneratedSample,
    RenderConfig,
    generate_multi_object_scene,
    generate_sample,
    get_archetype,
    iter_dataset,
    list_archetypes,
    load_sample_defect_mask,
    make_default_anomaly_spec,
)
from hfor.embeddings.types import Dinov2Config, EmbeddingConfig, MultiScalePatchConfig
from hfor.jepa.types import JepaTrainConfig
from hfor.localization import (
    CanonicalizeConfig,
    GroundingDinoSam2Config,
    GroundingDinoSam2Detector,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    LocalizedObjectResult,
    NeuralFpnConfig,
    NeuralFpnDetector,
    NeuralFpnTrainConfig,
    OracleMaskDetector,
    RegionDetector,
    TilingConfig,
    YoloSam2Config,
    YoloSam2Detector,
    train_neural_localizer,
)
from hfor.runtime import detect_device
from hfor.schema.dataset import AnomalySpec
from hfor.schema.graph import AnomalyType, BoundingBox
from hfor.viz import (
    render_canonical_diagnostic_panel,
    render_object_overlay,
    save_overlay_rgb,
)


@dataclass(frozen=True)
class _EvalRecord:
    sample: GeneratedSample
    result: ObjectFusedAnomalyResult | None
    loc_ms: float
    overlay_ms: float


def _bbox_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    ix0 = max(box_a.x_min, box_b.x_min)
    iy0 = max(box_a.y_min, box_b.y_min)
    ix1 = min(box_a.x_max, box_b.x_max)
    iy1 = min(box_a.y_max, box_b.y_max)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = box_a.area + box_b.area - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def _point_in_box(px: float, py: float, box: BoundingBox) -> bool:
    return box.x_min <= px <= box.x_max and box.y_min <= py <= box.y_max


def _evaluate_localization_hit(
    pred_boxes: Sequence[BoundingBox],
    gt_boxes: Sequence[BoundingBox],
) -> tuple[bool, bool, float]:
    if not pred_boxes or not gt_boxes:
        return False, False, 0.0
    best_iou = 0.0
    center_hit = False
    for p_box in pred_boxes:
        p_c = p_box.center
        for g_box in gt_boxes:
            best_iou = max(best_iou, _bbox_iou(p_box, g_box))
            g_c = g_box.center
            if _point_in_box(p_c.x, p_c.y, g_box) or _point_in_box(g_c.x, g_c.y, p_box):
                center_hit = True
    return best_iou >= 0.25, center_hit, best_iou


def _build_embedding_config(config: BenchmarkConfig, resolved_device: str) -> EmbeddingConfig:
    return EmbeddingConfig(
        backend=config.encoder,
        dinov2=Dinov2Config(
            model_name=config.dinov2_model,
            input_size=config.dinov2_input_size,
            feature_layers=config.dinov2_feature_layers,
            pretrained=config.dinov2_pretrained,
            checkpoint_path=config.dinov2_checkpoint,
            local_files_only=config.dinov2_local_files_only,
            model_dir=config.model_dir,
            cuda_precision=config.cuda_precision,
            compile_model=config.compile_model,
            device=resolved_device,
        ),
        multiscale_patch=MultiScalePatchConfig(device=resolved_device),
    )


def _build_fused_config(config: BenchmarkConfig) -> FusedScorerConfig:
    if config.mem_trigger_override is not None:
        return FusedScorerConfig(mem_trigger=config.mem_trigger_override)
    return FusedScorerConfig()


def _split_golden_for_calibration(
    localized_list: Sequence[LocalizedObjectResult],
    *,
    min_per_category: int,
) -> tuple[list[LocalizedObjectResult], list[LocalizedObjectResult]]:
    """Deterministically split golden objects into ``(fit_items, cal_items)`` per category."""
    by_class: dict[str, list[LocalizedObjectResult]] = {}
    for loc in localized_list:
        by_class.setdefault(loc.graph.object_class, []).append(loc)

    fit_items: list[LocalizedObjectResult] = []
    cal_items: list[LocalizedObjectResult] = []
    for _, items in sorted(by_class.items()):
        if len(items) < min_per_category:
            fit_items.extend(items)
            continue
        cal_count = max(2, min(len(items) - 3, round(0.25 * len(items))))
        if cal_count <= 0 or len(items) - cal_count < 2:
            fit_items.extend(items)
            continue
        fit_items.extend(items[:-cal_count])
        cal_items.extend(items[-cal_count:])
    return fit_items, cal_items


def _generate_nominal_split(
    *,
    per_archetype: int,
    seed_base: int,
    render_config: RenderConfig,
    prefix: str,
) -> list[GeneratedSample]:
    samples: list[GeneratedSample] = []
    idx = 0
    for assembly_type in list_archetypes():
        arch = get_archetype(assembly_type)
        n_cw = len(arch.colorways)
        for rep in range(per_archetype):
            # Explicitly cycle nominal colorways so every nominal colorway is covered
            cw_id = arch.colorways[rep % n_cw].colorway_id
            cfg = render_config.model_copy(
                update={"colorway_id": cw_id, "randomize_colorway": False}
            )
            samples.append(
                generate_sample(
                    assembly_type,
                    seed=seed_base + idx,
                    sample_id=f"{prefix}_{assembly_type.value}_{rep}",
                    render_config=cfg,
                )
            )
            idx += 1
    return samples


def _generate_eval_samples(
    *,
    nominal_per_archetype: int,
    anomalies_per_type: int,
    seed_base: int,
    render_config: RenderConfig,
    prefix: str,
) -> list[GeneratedSample]:
    samples = _generate_nominal_split(
        per_archetype=nominal_per_archetype,
        seed_base=seed_base,
        render_config=render_config,
        prefix=f"{prefix}_nom",
    )
    idx = 1000
    for assembly_type in list_archetypes():
        for atype in ALL_SYNTHETIC_ANOMALY_TYPES:
            for rep in range(anomalies_per_type):
                spec: AnomalySpec
                if atype == AnomalyType.APPEARANCE_DEFECT:
                    app_kind = DEFAULT_APPEARANCE_DEFECT_KINDS[
                        rep % len(DEFAULT_APPEARANCE_DEFECT_KINDS)
                    ]
                    spec = make_default_anomaly_spec(
                        assembly_type,
                        atype,
                        parameters={"defect_kind": app_kind},
                    )
                elif atype == AnomalyType.JEPA_CONTEXT_MISMATCH:
                    jepa_kind = DEFAULT_JEPA_MISMATCH_KINDS[rep % len(DEFAULT_JEPA_MISMATCH_KINDS)]
                    spec = make_default_anomaly_spec(
                        assembly_type,
                        atype,
                        parameters={"mismatch_kind": jepa_kind},
                    )
                else:
                    spec = make_default_anomaly_spec(assembly_type, atype)
                samples.append(
                    generate_sample(
                        assembly_type,
                        seed=seed_base + idx,
                        sample_id=f"{prefix}_anom_{assembly_type.value}_{atype.value}_{rep}",
                        anomaly_spec=spec,
                        render_config=render_config,
                    )
                )
                idx += 1
    return samples


def _localize_sample(
    sample: GeneratedSample,
    *,
    backend: LocalizationBackend,
    shared_detector: RegionDetector | None,
    pipeline_cfg: LocalizationPipelineConfig,
) -> tuple[LocalizedObjectResult | None, float]:
    t0 = time.perf_counter()
    if backend == LocalizationBackend.ORACLE:
        detector = OracleMaskDetector.from_graph(sample.record.expected_graph)
        localizer = HierarchicalLocalizer(detector, config=pipeline_cfg)
        loc = localizer.localize_single(sample.image, source_image_id=sample.record.sample_id)
        return loc, (time.perf_counter() - t0) * 1000.0

    assert shared_detector is not None
    localizer = HierarchicalLocalizer(shared_detector, config=pipeline_cfg)
    scene = localizer.localize_scene(sample.image, source_image_id=sample.record.sample_id)
    elapsed = (time.perf_counter() - t0) * 1000.0
    if not scene.objects:
        return None, elapsed
    best = max(scene.objects, key=lambda o: o.confidence)
    return best, elapsed


def _image_anomaly_score(rec: _EvalRecord) -> float:
    if rec.result is None:
        return 0.0
    res = rec.result
    # For root-only objects (no JEPA or structural model active), tile/patch memory peak
    # captures localized defects better than the whole-root pooled fused weight.
    if len(res.graph.nodes) == 1 and res.max_jepa_score == 0.0 and res.max_structural_score == 0.0:
        return float(max(res.max_fused_score, res.max_memory_score))
    return float(res.max_fused_score)


def _compute_image_and_pixel_metrics(
    records: Sequence[_EvalRecord],
    *,
    dataset_dir: Path | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, int]:
    y_true = [rec.sample.record.is_anomalous for rec in records]
    y_score = [_image_anomaly_score(rec) for rec in records]
    image_auroc: float | None = None
    if any(y_true) and not all(y_true):
        image_auroc = compute_roc_auc(y_true, y_score)

    if dataset_dir is None:
        return (image_auroc, None, None, None, None, 0)

    gt_masks: list[NDArray[np.uint8]] = []
    score_maps: list[NDArray[np.float32]] = []
    mask_sample_count = 0
    has_any_defect_mask = False

    for rec in records:
        loaded = load_sample_defect_mask(dataset_dir, rec.sample.record)
        h, w = rec.sample.image.shape[:2]
        if loaded is not None:
            mask_sample_count += 1
            if np.any(loaded > 0):
                has_any_defect_mask = True
            gt_mask = loaded
        elif not rec.sample.record.is_anomalous:
            gt_mask = np.zeros((h, w), dtype=np.uint8)
        else:
            continue

        if rec.result is not None and rec.result.image_fused_map is not None:
            s_map = np.asarray(rec.result.image_fused_map, dtype=np.float32)
        else:
            s_map = np.zeros((h, w), dtype=np.float32)
        gt_masks.append(gt_mask)
        score_maps.append(s_map)

    if not has_any_defect_mask or not gt_masks:
        return (image_auroc, None, None, None, None, mask_sample_count)

    # Pixel AUROC across all evaluated frames with valid masks (downsampled cleanly for speed).
    flat_labels_list: list[np.ndarray] = []
    flat_scores_list: list[np.ndarray] = []
    for gt_mask, s_map in zip(gt_masks, score_maps, strict=True):
        m_u8 = np.asarray((gt_mask > 0).astype(np.uint8), dtype=np.uint8)
        if s_map.shape != m_u8.shape:
            s_resized = np.asarray(
                cv2.resize(s_map, (m_u8.shape[1], m_u8.shape[0]), interpolation=cv2.INTER_LINEAR),
                dtype=np.float32,
            )
        else:
            s_resized = s_map
        max_side = max(m_u8.shape[0], m_u8.shape[1])
        if max_side > 256:
            scale = 256.0 / float(max_side)
            nw = max(1, round(m_u8.shape[1] * scale))
            nh = max(1, round(m_u8.shape[0] * scale))
            m_u8 = np.asarray(
                cv2.resize(m_u8, (nw, nh), interpolation=cv2.INTER_NEAREST), dtype=np.uint8
            )
            s_resized = np.asarray(
                cv2.resize(s_resized, (nw, nh), interpolation=cv2.INTER_LINEAR), dtype=np.float32
            )
        flat_labels_list.append(m_u8.reshape(-1) > 0)
        flat_scores_list.append(s_resized.reshape(-1))

    all_px_labels = np.concatenate(flat_labels_list, axis=0)
    all_px_scores = np.concatenate(flat_scores_list, axis=0)
    pixel_auroc: float | None = None
    if np.any(all_px_labels) and not np.all(all_px_labels):
        pixel_auroc = compute_roc_auc(all_px_labels, all_px_scores)

    pixel_aupro = compute_pixel_aupro(gt_masks, score_maps, max_fpr=0.30)
    mask_dice, mask_iou = compute_mask_dice_iou(gt_masks, score_maps, threshold=0.85)
    return (image_auroc, pixel_auroc, pixel_aupro, mask_dice, mask_iou, mask_sample_count)


def _compute_per_category_metrics(
    records: Sequence[_EvalRecord],
    *,
    dataset_dir: Path | None,
) -> tuple[CategoryBenchmarkMetrics, ...]:
    by_cat: dict[str, list[_EvalRecord]] = {}
    for rec in records:
        cat = rec.sample.record.expected_graph.object_class
        by_cat.setdefault(cat, []).append(rec)

    rows: list[CategoryBenchmarkMetrics] = []
    for cat in sorted(by_cat.keys()):
        group = by_cat[cat]
        nom = [r for r in group if not r.sample.record.is_anomalous]
        anom = [r for r in group if r.sample.record.is_anomalous]
        tp = sum(1 for r in anom if r.result is not None and r.result.is_anomalous)
        fp = sum(1 for r in nom if r.result is not None and r.result.is_anomalous)
        tpr = float(tp) / float(max(len(anom), 1))
        fpr = float(fp) / float(max(len(nom), 1))
        prec = float(tp) / float(max(tp + fp, 1)) if (tp + fp) > 0 else 1.0
        f1 = 2.0 * prec * tpr / (prec + tpr) if (prec + tpr) > 0.0 else 0.0
        img_auc, px_auc, px_aupro, m_dice, m_iou, _ = _compute_image_and_pixel_metrics(
            group,
            dataset_dir=dataset_dir,
        )
        rows.append(
            CategoryBenchmarkMetrics(
                category=cat,
                nominal_count=len(nom),
                anomalous_count=len(anom),
                tpr=tpr,
                fpr=fpr,
                f1=f1,
                image_auroc=img_auc,
                pixel_auroc=px_auc,
                pixel_aupro=px_aupro,
                mask_dice=m_dice,
                mask_iou=m_iou,
            )
        )
    return tuple(rows)


def _evaluate_split(
    split_name: str,
    samples: Sequence[GeneratedSample],
    *,
    pipeline: Pass2AnomalyPipeline,
    backend: LocalizationBackend,
    shared_detector: RegionDetector | None,
    loc_cfg: LocalizationPipelineConfig,
    render_overlays: bool,
    device: str,
    dataset_dir: Path | None = None,
    save_overlays_dir: Path | None = None,
    include_per_category: bool = False,
) -> tuple[SplitBenchmarkResult, list[_EvalRecord]]:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(device))

    if save_overlays_dir is not None:
        save_overlays_dir.mkdir(parents=True, exist_ok=True)

    records: list[_EvalRecord] = []
    for sample in samples:
        loc, loc_ms = _localize_sample(
            sample,
            backend=backend,
            shared_detector=shared_detector,
            pipeline_cfg=loc_cfg,
        )
        if loc is None:
            records.append(_EvalRecord(sample=sample, result=None, loc_ms=loc_ms, overlay_ms=0.0))
            continue
        res = pipeline.inspect_localized(loc)
        overlay_ms = 0.0
        if render_overlays or save_overlays_dir is not None:
            t_ov = time.perf_counter()
            overlay_rgb = render_object_overlay(sample.image, res, parent_mask=loc.parent_mask)
            if save_overlays_dir is not None:
                sid = sample.record.sample_id
                save_overlay_rgb(overlay_rgb, save_overlays_dir / f"{sid}_overlay.png")
                panel_rgb = render_canonical_diagnostic_panel(loc, res)
                save_overlay_rgb(panel_rgb, save_overlays_dir / f"{sid}_panel.png")
            overlay_ms = (time.perf_counter() - t_ov) * 1000.0
        records.append(_EvalRecord(sample=sample, result=res, loc_ms=loc_ms, overlay_ms=overlay_ms))

    nominal_recs = [r for r in records if not r.sample.record.is_anomalous]
    anom_recs = [r for r in records if r.sample.record.is_anomalous]

    tp = sum(1 for r in anom_recs if r.result is not None and r.result.is_anomalous)
    fp = sum(1 for r in nominal_recs if r.result is not None and r.result.is_anomalous)

    tpr = float(tp) / float(max(len(anom_recs), 1))
    fpr = float(fp) / float(max(len(nominal_recs), 1))
    precision = float(tp) / float(max(tp + fp, 1)) if (tp + fp) > 0 else 1.0
    f1 = 2.0 * precision * tpr / (precision + tpr) if (precision + tpr) > 0.0 else 0.0

    arch_correct = sum(
        1
        for r in records
        if r.result is not None
        and r.result.graph.object_class == r.sample.record.expected_graph.object_class
    )
    archetype_accuracy = float(arch_correct) / float(max(len(records), 1))

    slot_recalls: list[float] = []
    for r in nominal_recs:
        expected_children = len(r.sample.record.expected_graph.nodes) - 1
        if expected_children <= 0:
            continue
        if r.result is None:
            slot_recalls.append(0.0)
            continue
        matched = sum(
            1
            for nid, ns in r.result.node_scores.items()
            if nid != r.result.graph.root_node_id and ns.matched_slot_id is not None
        )
        slot_recalls.append(min(1.0, float(matched) / float(expected_children)))
    nominal_slot_recall = float(np.mean(slot_recalls)) if slot_recalls else 1.0

    by_type: dict[AnomalyType, list[_EvalRecord]] = {}
    for r in anom_recs:
        gt_type = (
            r.sample.record.injected_anomalies[0].anomaly_type
            if r.sample.record.injected_anomalies
            else AnomalyType.APPEARANCE_DEFECT
        )
        by_type.setdefault(gt_type, []).append(r)

    per_anomaly: list[PerAnomalyMetrics] = []
    for atype in sorted(by_type.keys(), key=lambda t: t.value):
        group = by_type[atype]
        det_hits = 0
        exact_hits = 0
        iou_hits = 0
        center_hits = 0
        ious: list[float] = []
        for r in group:
            if r.result is None or not r.result.is_anomalous:
                ious.append(0.0)
                continue
            det_hits += 1
            emitted_types = {fl.anomaly_type for fl in r.result.graph.anomaly_summary}
            if atype in emitted_types or r.result.primary_anomaly_type == atype:
                exact_hits += 1
            pred_boxes = collect_predicted_anomaly_bboxes(r.result)
            iou_ok, ctr_ok, best_iou = _evaluate_localization_hit(
                pred_boxes,
                r.sample.record.anomaly_regions,
            )
            if iou_ok:
                iou_hits += 1
            if ctr_ok:
                center_hits += 1
            ious.append(best_iou)

        n_g = max(len(group), 1)
        per_anomaly.append(
            PerAnomalyMetrics(
                anomaly_type=atype,
                sample_count=len(group),
                detection_rate=float(det_hits) / float(n_g),
                exact_type_rate=float(exact_hits) / float(n_g),
                iou_hit_rate=float(iou_hits) / float(n_g),
                center_hit_rate=float(center_hits) / float(n_g),
                mean_iou=float(np.mean(ious)) if ious else 0.0,
            )
        )

    totals: list[float] = []
    emb_ms: list[float] = []
    mem_ms: list[float] = []
    jepa_ms: list[float] = []
    struct_ms: list[float] = []
    loc_times = [r.loc_ms for r in records]
    ov_times = [r.overlay_ms for r in records]
    for r in records:
        if r.result is None:
            totals.append(r.loc_ms + r.overlay_ms)
            continue
        t_st = r.result.timing_ms
        stage_sum = (
            r.loc_ms
            + t_st.embedding_ms
            + t_st.memory_bank_ms
            + t_st.jepa_ms
            + t_st.structural_ms
            + t_st.fusion_ms
            + r.overlay_ms
        )
        totals.append(stage_sum)
        emb_ms.append(t_st.embedding_ms)
        mem_ms.append(t_st.memory_bank_ms)
        jepa_ms.append(t_st.jepa_ms)
        struct_ms.append(t_st.structural_ms)

    mean_total = float(np.mean(totals)) if totals else 0.0
    p95_total = float(np.quantile(totals, 0.95)) if totals else 0.0
    peak_vram: float | None = None
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_vram = float(torch.cuda.max_memory_allocated(torch.device(device))) / (1024.0 * 1024.0)

    latency = LatencyTelemetry(
        mean_total_ms=mean_total,
        p95_total_ms=p95_total,
        fps=1000.0 / max(mean_total, 1e-6) if mean_total > 0.0 else 0.0,
        localization_ms=float(np.mean(loc_times)) if loc_times else 0.0,
        embedding_ms=float(np.mean(emb_ms)) if emb_ms else 0.0,
        memory_bank_ms=float(np.mean(mem_ms)) if mem_ms else 0.0,
        jepa_ms=float(np.mean(jepa_ms)) if jepa_ms else 0.0,
        structural_ms=float(np.mean(struct_ms)) if struct_ms else 0.0,
        overlay_ms=float(np.mean(ov_times)) if ov_times else 0.0,
        peak_vram_mb=peak_vram,
    )

    img_auc, px_auc, px_aupro, m_dice, m_iou, mask_cnt = _compute_image_and_pixel_metrics(
        records,
        dataset_dir=dataset_dir,
    )
    per_cat = (
        _compute_per_category_metrics(records, dataset_dir=dataset_dir)
        if include_per_category
        else ()
    )

    return (
        SplitBenchmarkResult(
            split_name=split_name,
            nominal_count=len(nominal_recs),
            anomalous_count=len(anom_recs),
            tpr=tpr,
            fpr=fpr,
            precision=precision,
            f1=f1,
            archetype_accuracy=archetype_accuracy,
            nominal_slot_recall=nominal_slot_recall,
            per_anomaly=tuple(per_anomaly),
            latency=latency,
            image_auroc=img_auc,
            pixel_auroc=px_auc,
            pixel_aupro=px_aupro,
            mask_dice=m_dice,
            mask_iou=m_iou,
            mask_sample_count=mask_cnt,
            per_category=per_cat,
        ),
        records,
    )


def _compute_modality_ablation(
    records: Sequence[_EvalRecord],
    *,
    mem_trigger: float = 1.25,
    slot_mem_trigger: float = 1.08,
    jepa_trigger: float = 1.0,
    struct_trigger: float = 1.0,
) -> tuple[ModalityAblationRow, ...]:
    modes = ("S_mem only", "S_JEPA only", "S_struct only", "Fused (S_mem + S_JEPA + S_struct)")
    rows: list[ModalityAblationRow] = []

    nominal_recs = [r for r in records if not r.sample.record.is_anomalous]
    anom_recs = [r for r in records if r.sample.record.is_anomalous]

    def _is_flagged(rec: _EvalRecord, modality: str) -> bool:
        if rec.result is None:
            return False
        if modality == "S_mem only":
            root_id = rec.result.graph.root_node_id
            return rec.result.max_memory_score >= mem_trigger or any(
                nid != root_id
                and ns.primary_modality == "memory_bank"
                and ns.memory_bank_score >= slot_mem_trigger
                for nid, ns in rec.result.node_scores.items()
            )
        if modality == "S_JEPA only":
            return rec.result.max_jepa_score >= jepa_trigger
        if modality == "S_struct only":
            return rec.result.max_structural_score >= struct_trigger
        return rec.result.is_anomalous

    for modality in modes:
        tp = sum(1 for r in anom_recs if _is_flagged(r, modality))
        fp = sum(1 for r in nominal_recs if _is_flagged(r, modality))
        tpr = float(tp) / float(max(len(anom_recs), 1))
        fpr = float(fp) / float(max(len(nominal_recs), 1))
        prec = float(tp) / float(max(tp + fp, 1)) if (tp + fp) > 0 else 1.0
        f1 = 2.0 * prec * tpr / (prec + tpr) if (prec + tpr) > 0.0 else 0.0

        p1_group = [
            r
            for r in anom_recs
            if r.sample.record.injected_anomalies
            and r.sample.record.injected_anomalies[0].anomaly_type in PASS1_ANOMALY_TYPES
        ]
        app_group = [
            r
            for r in anom_recs
            if r.sample.record.injected_anomalies
            and r.sample.record.injected_anomalies[0].anomaly_type == AnomalyType.APPEARANCE_DEFECT
        ]
        jepa_group = [
            r
            for r in anom_recs
            if r.sample.record.injected_anomalies
            and r.sample.record.injected_anomalies[0].anomaly_type
            == AnomalyType.JEPA_CONTEXT_MISMATCH
        ]

        rows.append(
            ModalityAblationRow(
                modality=modality,
                tpr=tpr,
                fpr=fpr,
                f1=f1,
                pass1_geom_tpr=(
                    float(sum(1 for r in p1_group if _is_flagged(r, modality)))
                    / float(max(len(p1_group), 1))
                ),
                appearance_tpr=(
                    float(sum(1 for r in app_group if _is_flagged(r, modality)))
                    / float(max(len(app_group), 1))
                ),
                jepa_mismatch_tpr=(
                    float(sum(1 for r in jepa_group if _is_flagged(r, modality)))
                    / float(max(len(jepa_group), 1))
                ),
            )
        )
    return tuple(rows)


def _evaluate_multi_object(
    *,
    pipeline: Pass2AnomalyPipeline,
    backend: LocalizationBackend,
    shared_detector: RegionDetector | None,
    loc_cfg: LocalizationPipelineConfig,
    image_size: int,
    eval_seed: int,
) -> MultiObjectBenchmarkResult:
    scene_specs: list[tuple[str, tuple[tuple[AssemblyType, AnomalySpec | None], ...]]] = [
        (
            "scene_nominal_triple",
            (
                (AssemblyType.OCTAGONAL_SIGN, None),
                (AssemblyType.CIRCULAR_BADGE, None),
                (AssemblyType.RECTANGULAR_PLATE, None),
            ),
        ),
        (
            "scene_mixed_pass1",
            (
                (
                    AssemblyType.OCTAGONAL_SIGN,
                    make_default_anomaly_spec(
                        AssemblyType.OCTAGONAL_SIGN, AnomalyType.SPATIAL_DRIFT
                    ),
                ),
                (AssemblyType.CIRCULAR_BADGE, None),
                (
                    AssemblyType.RECTANGULAR_PLATE,
                    make_default_anomaly_spec(
                        AssemblyType.RECTANGULAR_PLATE, AnomalyType.MISSING_CHILD
                    ),
                ),
            ),
        ),
        (
            "scene_mixed_pass2",
            (
                (
                    AssemblyType.OCTAGONAL_SIGN,
                    make_default_anomaly_spec(
                        AssemblyType.OCTAGONAL_SIGN,
                        AnomalyType.APPEARANCE_DEFECT,
                        parameters={"defect_kind": "stain"},
                    ),
                ),
                (
                    AssemblyType.CIRCULAR_BADGE,
                    make_default_anomaly_spec(
                        AssemblyType.CIRCULAR_BADGE,
                        AnomalyType.JEPA_CONTEXT_MISMATCH,
                        parameters={"mismatch_kind": "colorway_mismatch"},
                    ),
                ),
                (AssemblyType.RECTANGULAR_PLATE, None),
            ),
        ),
    ]

    scene_times: list[float] = []
    count_ok = 0
    class_ok = 0
    anom_ok = 0
    total_gt_objs = 0

    scene_size = max(image_size, 768)
    scene_render_cfg = RenderConfig.nominal_textured(image_size=scene_size).model_copy(
        update={
            "background_kind": "cluttered_shapes",
            "background_pool": None,
            "distractor_count": 14,
        }
    )
    for idx, (scene_id, placements_spec) in enumerate(scene_specs):
        scene = generate_multi_object_scene(
            placements_spec,
            seed=eval_seed + 5000 + idx,
            scene_size=scene_size,
            render_config=scene_render_cfg,
            scene_id=scene_id,
        )
        total_gt_objs += len(scene.objects)

        t0 = time.perf_counter()
        if backend == LocalizationBackend.ORACLE:
            preds: list[ObjectFusedAnomalyResult] = []
            for rec in scene.objects:
                oracle = OracleMaskDetector.from_graph(rec.expected_graph)
                localizer = HierarchicalLocalizer(oracle, config=loc_cfg)
                loc = localizer.localize_single(scene.image, source_image_id=rec.sample_id)
                preds.append(pipeline.inspect_localized(loc))
        else:
            assert shared_detector is not None
            localizer = HierarchicalLocalizer(shared_detector, config=loc_cfg)
            _, preds = pipeline.inspect_scene(scene.image, localizer, source_image_id=scene_id)
        scene_times.append((time.perf_counter() - t0) * 1000.0)

        if len(preds) == len(scene.objects):
            count_ok += 1

        # Greedy nearest-centroid matching between predicted objects and GT objects
        used_preds: set[int] = set()
        for gt_rec in scene.objects:
            gt_root = gt_rec.expected_graph.get_node(gt_rec.expected_graph.root_node_id)
            best_pi: int | None = None
            best_dist = float("inf")
            for pi, pred_res in enumerate(preds):
                if pi in used_preds:
                    continue
                p_root = pred_res.graph.get_node(pred_res.graph.root_node_id)
                dist = float(
                    np.hypot(
                        p_root.pose.center.x - gt_root.pose.center.x,
                        p_root.pose.center.y - gt_root.pose.center.y,
                    )
                )
                if dist < best_dist:
                    best_dist = dist
                    best_pi = pi
            if best_pi is not None:
                used_preds.add(best_pi)
                pred_res = preds[best_pi]
                if pred_res.graph.object_class == gt_rec.expected_graph.object_class:
                    class_ok += 1
                if pred_res.is_anomalous == gt_rec.is_anomalous:
                    anom_ok += 1

    mean_scene = float(np.mean(scene_times)) if scene_times else 0.0
    mean_obj = float(np.sum(scene_times)) / float(max(total_gt_objs, 1)) if scene_times else 0.0
    return MultiObjectBenchmarkResult(
        scene_count=len(scene_specs),
        total_objects=total_gt_objs,
        count_accuracy=float(count_ok) / float(max(len(scene_specs), 1)),
        class_accuracy=float(class_ok) / float(max(total_gt_objs, 1)),
        anomaly_accuracy=float(anom_ok) / float(max(total_gt_objs, 1)),
        mean_scene_ms=mean_scene,
        mean_object_ms=mean_obj,
    )


def run_benchmark(
    config: BenchmarkConfig | None = None,
    *,
    data_dir: Path | None = None,
    detector: RegionDetector | None = None,
) -> BenchmarkReport:
    """Execute Pass 2 vs. Pass 1 benchmarks across synthetic, stress, multi-object, and dataset."""
    cfg = config if config is not None else BenchmarkConfig()
    device_info = detect_device(prefer_cuda=cfg.device != "cpu")
    resolved_device = device_info.selected_device if cfg.device == "auto" else cfg.device

    loc_cfg = LocalizationPipelineConfig(
        backend=cfg.backend,
        canonicalize=CanonicalizeConfig(canvas_size=cfg.canvas_size),
        tiling=TilingConfig(scales=cfg.tile_scales),
    )
    emb_cfg = _build_embedding_config(cfg, resolved_device)

    dataset_only = (
        cfg.mode == BenchmarkMode.DATASET
        and data_dir is not None
        and (data_dir / "manifest.json").is_file()
    )

    train_samples: list[GeneratedSample] = []
    val_samples: list[GeneratedSample] = []
    if not dataset_only:
        train_render = RenderConfig.nominal_textured(image_size=cfg.image_size)
        train_samples = _generate_nominal_split(
            per_archetype=cfg.train_per_archetype,
            seed_base=cfg.train_seed,
            render_config=train_render,
            prefix="bench_train",
        )
        val_samples = _generate_nominal_split(
            per_archetype=cfg.val_per_archetype,
            seed_base=cfg.train_seed + 500,
            render_config=train_render,
            prefix="bench_val",
        )

    t_fit_start = time.perf_counter()
    shared_detector: RegionDetector | None = detector
    if shared_detector is None:
        if cfg.backend == LocalizationBackend.NEURAL_FPN:
            if cfg.fpn_weights is not None:
                shared_detector = NeuralFpnDetector(
                    config=NeuralFpnConfig(
                        weights_path=cfg.fpn_weights,
                        device=resolved_device,
                    )
                )
            elif dataset_only and data_dir is not None:
                ds_fit_source = [
                    s
                    for s in iter_dataset(data_dir, assembly_type=cfg.category, mode="rgb")
                    if s.record.split == "golden"
                ]
                fpn_model, _ = train_neural_localizer(
                    ds_fit_source,
                    config=NeuralFpnTrainConfig(
                        epochs=cfg.fpn_epochs,
                        input_size=min(cfg.image_size, 256),
                        seed=cfg.train_seed,
                        device=resolved_device,
                    ),
                )
                shared_detector = NeuralFpnDetector(
                    model=fpn_model,
                    config=NeuralFpnConfig(
                        input_size=min(cfg.image_size, 256),
                        device=resolved_device,
                    ),
                )
            else:
                fpn_model, _ = train_neural_localizer(
                    train_samples,
                    config=NeuralFpnTrainConfig(
                        epochs=cfg.fpn_epochs,
                        input_size=min(cfg.image_size, 256),
                        seed=cfg.train_seed,
                        device=resolved_device,
                    ),
                )
                shared_detector = NeuralFpnDetector(
                    model=fpn_model,
                    config=NeuralFpnConfig(
                        input_size=min(cfg.image_size, 256),
                        device=resolved_device,
                    ),
                )
        elif cfg.backend == LocalizationBackend.GDINO_SAM2:
            gdino_cfg_kwargs: dict[str, object] = {
                "model_dir": cfg.model_dir,
                "local_files_only": cfg.dinov2_local_files_only,
                "device": resolved_device,
            }
            if cfg.parent_prompts is not None:
                gdino_cfg_kwargs["parent_prompts"] = cfg.parent_prompts
            if cfg.child_prompts is not None:
                gdino_cfg_kwargs["child_prompts"] = cfg.child_prompts
            shared_detector = GroundingDinoSam2Detector(
                config=GroundingDinoSam2Config.model_validate(gdino_cfg_kwargs)
            )
        elif cfg.backend == LocalizationBackend.YOLO_SAM2:
            shared_detector = YoloSam2Detector(
                config=YoloSam2Config(
                    yolo_weights=cfg.yolo_weights or (cfg.model_dir / "yolo11n-seg.pt"),
                    sam2_weights=cfg.sam_weights,
                    local_files_only=cfg.dinov2_local_files_only,
                    device=resolved_device,
                )
            )
        elif cfg.backend != LocalizationBackend.ORACLE:
            msg = f"Unsupported benchmark backend: {cfg.backend.value!r}."
            raise ValueError(msg)

    pipeline: Pass2AnomalyPipeline | None = None
    fused_cfg = _build_fused_config(cfg)
    cal_cfg = OperatingCalibrationConfig(target_fpr=cfg.calibration_target_fpr)
    fit_time_ms = 0.0
    if not dataset_only:
        train_localized: list[LocalizedObjectResult] = []
        for sample in train_samples:
            loc, _ = _localize_sample(
                sample,
                backend=cfg.backend,
                shared_detector=shared_detector,
                pipeline_cfg=loc_cfg,
            )
            if loc is not None:
                train_localized.append(loc)

        val_localized: list[LocalizedObjectResult] = []
        for sample in val_samples:
            loc, _ = _localize_sample(
                sample,
                backend=cfg.backend,
                shared_detector=shared_detector,
                pipeline_cfg=loc_cfg,
            )
            if loc is not None:
                val_localized.append(loc)

        pipeline, _ = Pass2AnomalyPipeline.fit_from_localized(
            train_localized,
            val_localized=val_localized if val_localized else None,
            embedding_config=emb_cfg,
            jepa_train_config=JepaTrainConfig(
                epochs=cfg.jepa_epochs,
                seed=cfg.train_seed,
                device=resolved_device,
            ),
            fused_config=fused_cfg,
            calibrate_thresholds=cfg.calibrate_thresholds,
            calibration_config=cal_cfg,
        )
        fit_time_ms = (time.perf_counter() - t_fit_start) * 1000.0

    synthetic_res: SplitBenchmarkResult | None = None
    ablation_rows: tuple[ModalityAblationRow, ...] = ()
    if cfg.mode in (BenchmarkMode.SYNTHETIC, BenchmarkMode.ALL):
        assert pipeline is not None
        synth_samples = _generate_eval_samples(
            nominal_per_archetype=cfg.eval_nominal_per_archetype,
            anomalies_per_type=cfg.anomalies_per_type,
            seed_base=cfg.eval_seed,
            render_config=RenderConfig.nominal_textured(image_size=cfg.image_size),
            prefix="synth",
        )
        synthetic_res, synth_recs = _evaluate_split(
            "synthetic_nominal_textured",
            synth_samples,
            pipeline=pipeline,
            backend=cfg.backend,
            shared_detector=shared_detector,
            loc_cfg=loc_cfg,
            render_overlays=cfg.render_overlays,
            device=resolved_device,
            save_overlays_dir=(
                cfg.save_overlays_dir / "synthetic" if cfg.save_overlays_dir is not None else None
            ),
        )
        if cfg.run_ablation:
            ablation_rows = _compute_modality_ablation(
                synth_recs,
                mem_trigger=pipeline.fused_scorer.config.mem_trigger,
                slot_mem_trigger=pipeline.fused_scorer.config.slot_mem_trigger,
                jepa_trigger=pipeline.fused_scorer.config.jepa_trigger,
                struct_trigger=pipeline.fused_scorer.config.struct_trigger,
            )

    stress_res: SplitBenchmarkResult | None = None
    if cfg.mode in (BenchmarkMode.STRESS, BenchmarkMode.ALL):
        stress_render = RenderConfig.cluttered_stress(image_size=cfg.image_size)
        stress_train_samples = _generate_nominal_split(
            per_archetype=cfg.train_per_archetype,
            seed_base=cfg.train_seed + 3000,
            render_config=stress_render,
            prefix="stress_train",
        )
        stress_val_samples = _generate_nominal_split(
            per_archetype=cfg.val_per_archetype,
            seed_base=cfg.train_seed + 3500,
            render_config=stress_render,
            prefix="stress_val",
        )
        stress_detector: RegionDetector | None = shared_detector
        if (
            cfg.backend == LocalizationBackend.NEURAL_FPN
            and detector is None
            and cfg.fpn_weights is None
        ):
            stress_fpn_model, _ = train_neural_localizer(
                stress_train_samples,
                config=NeuralFpnTrainConfig(
                    epochs=cfg.fpn_epochs,
                    input_size=min(cfg.image_size, 256),
                    seed=cfg.train_seed + 3000,
                    device=resolved_device,
                ),
            )
            stress_detector = NeuralFpnDetector(
                model=stress_fpn_model,
                config=NeuralFpnConfig(
                    input_size=min(cfg.image_size, 256),
                    device=resolved_device,
                ),
            )
        stress_train_locs: list[LocalizedObjectResult] = []
        for s in stress_train_samples:
            loc, _ = _localize_sample(
                s,
                backend=cfg.backend,
                shared_detector=stress_detector,
                pipeline_cfg=loc_cfg,
            )
            if loc is not None:
                stress_train_locs.append(loc)
        stress_val_locs: list[LocalizedObjectResult] = []
        for s in stress_val_samples:
            loc, _ = _localize_sample(
                s,
                backend=cfg.backend,
                shared_detector=stress_detector,
                pipeline_cfg=loc_cfg,
            )
            if loc is not None:
                stress_val_locs.append(loc)

        stress_pipeline, _ = Pass2AnomalyPipeline.fit_from_localized(
            stress_train_locs,
            val_localized=stress_val_locs if stress_val_locs else None,
            embedding_config=emb_cfg,
            jepa_train_config=JepaTrainConfig(
                epochs=cfg.jepa_epochs,
                seed=cfg.train_seed,
                device=resolved_device,
            ),
        )
        stress_samples = _generate_eval_samples(
            nominal_per_archetype=max(3, cfg.eval_nominal_per_archetype // 2),
            anomalies_per_type=max(1, cfg.anomalies_per_type // 2),
            seed_base=cfg.eval_seed + 2000,
            render_config=stress_render,
            prefix="stress",
        )
        stress_res, _ = _evaluate_split(
            "cluttered_stress",
            stress_samples,
            pipeline=stress_pipeline,
            backend=cfg.backend,
            shared_detector=stress_detector,
            loc_cfg=loc_cfg,
            render_overlays=cfg.render_overlays,
            device=resolved_device,
        )

    multi_res: MultiObjectBenchmarkResult | None = None
    if cfg.mode in (BenchmarkMode.MULTI_OBJECT, BenchmarkMode.ALL):
        assert pipeline is not None
        multi_res = _evaluate_multi_object(
            pipeline=pipeline,
            backend=cfg.backend,
            shared_detector=shared_detector,
            loc_cfg=loc_cfg,
            image_size=cfg.image_size,
            eval_seed=cfg.eval_seed,
        )

    dataset_res: SplitBenchmarkResult | None = None
    if (
        cfg.mode in (BenchmarkMode.DATASET, BenchmarkMode.ALL)
        and data_dir is not None
        and (data_dir / "manifest.json").is_file()
    ):
        ds_samples = list(iter_dataset(data_dir, assembly_type=cfg.category, mode="rgb"))
        if ds_samples:
            # Strict leak-free split: fit on golden only, evaluate on held-out nominal_val + test.
            golden_samples = [s for s in ds_samples if s.record.split == "golden"]
            held_out_samples = [s for s in ds_samples if s.record.split != "golden"]
            fit_source = (
                golden_samples
                if golden_samples
                else [s for s in ds_samples if not s.record.is_anomalous]
            )
            eval_source = held_out_samples if held_out_samples else ds_samples

            eval_pipeline = pipeline
            if fit_source and (dataset_only or eval_pipeline is None):
                t_ds_fit = time.perf_counter()
                ds_fit_locs: list[LocalizedObjectResult] = []
                for s in fit_source:
                    loc, _ = _localize_sample(
                        s,
                        backend=cfg.backend,
                        shared_detector=shared_detector,
                        pipeline_cfg=loc_cfg,
                    )
                    if loc is not None:
                        ds_fit_locs.append(loc)
                if ds_fit_locs:
                    if cfg.calibrate_thresholds:
                        fit_locs, cal_locs = _split_golden_for_calibration(
                            ds_fit_locs,
                            min_per_category=cfg.min_golden_for_calibration,
                        )
                    else:
                        fit_locs, cal_locs = ds_fit_locs, []
                    eval_pipeline, _ = Pass2AnomalyPipeline.fit_from_localized(
                        fit_locs,
                        embedding_config=emb_cfg,
                        jepa_train_config=JepaTrainConfig(
                            epochs=cfg.jepa_epochs,
                            seed=cfg.train_seed,
                            device=resolved_device,
                        ),
                        fused_config=fused_cfg,
                    )
                    if cfg.calibrate_thresholds and cal_locs:
                        eval_pipeline.calibrate_from_localized(cal_locs, cal_config=cal_cfg)
                    fit_time_ms = (time.perf_counter() - t_ds_fit) * 1000.0
            elif fit_source and cfg.mode == BenchmarkMode.ALL:
                # Re-fit leak-free on dataset golden split so dataset metrics match dataset domain.
                ds_fit_locs_all: list[LocalizedObjectResult] = []
                for s in fit_source:
                    loc, _ = _localize_sample(
                        s,
                        backend=cfg.backend,
                        shared_detector=shared_detector,
                        pipeline_cfg=loc_cfg,
                    )
                    if loc is not None:
                        ds_fit_locs_all.append(loc)
                if ds_fit_locs_all:
                    if cfg.calibrate_thresholds:
                        fit_locs_all, cal_locs_all = _split_golden_for_calibration(
                            ds_fit_locs_all,
                            min_per_category=cfg.min_golden_for_calibration,
                        )
                    else:
                        fit_locs_all, cal_locs_all = ds_fit_locs_all, []
                    eval_pipeline, _ = Pass2AnomalyPipeline.fit_from_localized(
                        fit_locs_all,
                        embedding_config=emb_cfg,
                        jepa_train_config=JepaTrainConfig(
                            epochs=cfg.jepa_epochs,
                            seed=cfg.train_seed,
                            device=resolved_device,
                        ),
                        fused_config=fused_cfg,
                    )
                    if cfg.calibrate_thresholds and cal_locs_all:
                        eval_pipeline.calibrate_from_localized(cal_locs_all, cal_config=cal_cfg)

            if eval_pipeline is not None:
                split_label = f"dataset:{data_dir.name or 'data'}"
                if cfg.category:
                    split_label = f"{split_label}:{cfg.category}"
                dataset_res, _ = _evaluate_split(
                    split_label,
                    eval_source,
                    pipeline=eval_pipeline,
                    backend=cfg.backend,
                    shared_detector=shared_detector,
                    loc_cfg=loc_cfg,
                    render_overlays=cfg.render_overlays,
                    device=resolved_device,
                    dataset_dir=data_dir,
                    save_overlays_dir=(
                        cfg.save_overlays_dir / "dataset"
                        if cfg.save_overlays_dir is not None and cfg.mode != BenchmarkMode.DATASET
                        else cfg.save_overlays_dir
                    ),
                    include_per_category=True,
                )

    return BenchmarkReport(
        package_version=__version__,
        device_info=device_info,
        config=cfg,
        fit_time_ms=fit_time_ms,
        synthetic=synthetic_res,
        stress=stress_res,
        multi_object=multi_res,
        dataset=dataset_res,
        modality_ablation=ablation_rows,
    )


def format_benchmark_markdown(report: BenchmarkReport) -> str:
    """Format a ``BenchmarkReport`` as a clean Markdown comparison report."""
    lines: list[str] = [
        "# Pass 2 (`secondpass`) vs. Pass 1 (`firstpass`) Benchmark Report",
        "",
        f"- **Device**: `{report.device_info.selected_device}` "
        f"({report.device_info.device_name or 'CPU'})",
        f"- **Backend**: `{report.config.backend.value}` | "
        f"**Encoder**: `{report.config.encoder.value}`",
        f"- **Fit Time**: `{report.fit_time_ms:.1f} ms`",
        "",
    ]

    for split in (report.synthetic, report.stress, report.dataset):
        if split is None:
            continue
        lines.extend(
            [
                f"## Split: `{split.split_name}`",
                "",
                "| Metric | Value |",
                "| :--- | :---: |",
                (
                    f"| Samples (Nominal / Anomalous) | "
                    f"{split.nominal_count} / {split.anomalous_count} |"
                ),
                f"| TPR | `{split.tpr * 100.0:.2f}%` |",
                f"| FPR | `{split.fpr * 100.0:.2f}%` |",
                (
                    f"| Precision / F1 | "
                    f"`{split.precision * 100.0:.2f}%` / `{split.f1 * 100.0:.2f}%` |"
                ),
                f"| Archetype Accuracy | `{split.archetype_accuracy * 100.0:.2f}%` |",
                f"| Nominal Slot Recall | `{split.nominal_slot_recall * 100.0:.2f}%` |",
                (
                    f"| Mean Total Latency | "
                    f"`{split.latency.mean_total_ms:.2f} ms` (`{split.latency.fps:.1f} FPS`) |"
                ),
            ]
        )
        if split.image_auroc is not None:
            lines.append(f"| Image AUROC | `{split.image_auroc:.4f}` |")
        if split.pixel_auroc is not None:
            lines.append(f"| Pixel AUROC | `{split.pixel_auroc:.4f}` |")
        if split.pixel_aupro is not None:
            lines.append(f"| Pixel AUPRO (`@FPR<=0.30`) | `{split.pixel_aupro:.4f}` |")
        if split.mask_dice is not None and split.mask_iou is not None:
            lines.append(
                f"| Mask Dice / IoU (`n={split.mask_sample_count}`) | "
                f"`{split.mask_dice:.4f}` / `{split.mask_iou:.4f}` |"
            )
        lines.extend(
            [
                "",
                (
                    "| Anomaly Type | N | Detection | Exact Type | "
                    "IoU Hit (>=0.25) | Center Hit | Mean IoU |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in split.per_anomaly:
            lines.append(
                f"| `{row.anomaly_type.value}` | {row.sample_count} | "
                f"`{row.detection_rate * 100.0:.1f}%` | "
                f"`{row.exact_type_rate * 100.0:.1f}%` | "
                f"`{row.iou_hit_rate * 100.0:.1f}%` | "
                f"`{row.center_hit_rate * 100.0:.1f}%` | "
                f"`{row.mean_iou:.3f}` |"
            )
        if split.per_category:
            lines.extend(
                [
                    "",
                    "| Category | Nom / Anom | TPR | FPR | F1 | Img AUROC | "
                    "Px AUROC | Px AUPRO | Dice | IoU |",
                    "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for cat in split.per_category:
                img_s = f"`{cat.image_auroc:.4f}`" if cat.image_auroc is not None else "—"
                px_s = f"`{cat.pixel_auroc:.4f}`" if cat.pixel_auroc is not None else "—"
                pro_s = f"`{cat.pixel_aupro:.4f}`" if cat.pixel_aupro is not None else "—"
                dice_s = f"`{cat.mask_dice:.4f}`" if cat.mask_dice is not None else "—"
                iou_s = f"`{cat.mask_iou:.4f}`" if cat.mask_iou is not None else "—"
                lines.append(
                    f"| `{cat.category}` | {cat.nominal_count} / {cat.anomalous_count} | "
                    f"`{cat.tpr * 100.0:.1f}%` | `{cat.fpr * 100.0:.1f}%` | "
                    f"`{cat.f1 * 100.0:.1f}%` | {img_s} | {px_s} | {pro_s} | "
                    f"{dice_s} | {iou_s} |"
                )
        lines.append("")

    if report.modality_ablation:
        lines.extend(
            [
                "## Modality Ablation (`S_mem` vs. `S_JEPA` vs. `S_struct` vs. `Fused`)",
                "",
                (
                    "| Modality | Overall TPR | FPR | F1 | Pass 1 Geom TPR | "
                    "Appearance TPR | JEPA Mismatch TPR |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ab in report.modality_ablation:
            lines.append(
                f"| {ab.modality} | `{ab.tpr * 100.0:.1f}%` | `{ab.fpr * 100.0:.1f}%` | "
                f"`{ab.f1 * 100.0:.1f}%` | `{ab.pass1_geom_tpr * 100.0:.1f}%` | "
                f"`{ab.appearance_tpr * 100.0:.1f}%` | `{ab.jepa_mismatch_tpr * 100.0:.1f}%` |"
            )
        lines.append("")

    if report.multi_object is not None:
        mo = report.multi_object
        lines.extend(
            [
                "## Multi-Object Cluttered Scenes",
                "",
                f"- Scenes / Objects: `{mo.scene_count}` / `{mo.total_objects}`",
                f"- Count / Class / Anomaly Accuracy: "
                f"`{mo.count_accuracy * 100.0:.1f}%` / "
                f"`{mo.class_accuracy * 100.0:.1f}%` / "
                f"`{mo.anomaly_accuracy * 100.0:.1f}%`",
                f"- Mean Latency: `{mo.mean_scene_ms:.2f} ms`/scene "
                f"(`{mo.mean_object_ms:.2f} ms`/obj)",
                "",
            ]
        )

    p1 = report.pass1_reference
    lines.extend(
        [
            "## Verified Pass 1 Baseline Reference",
            "",
            f"- WSL2 CPU: TPR `{p1.wsl2_tpr * 100.0:.2f}%`, FPR `{p1.wsl2_fpr * 100.0:.2f}%`, "
            f"F1 `{p1.wsl2_f1 * 100.0:.2f}%`, Warm `{p1.wsl2_warm_ms:.2f} ms` "
            f"(`{p1.wsl2_fps:.1f} FPS`)",
            f"- Pop!_OS CPU: TPR `{p1.gpu_host_tpr * 100.0:.2f}%`, "
            f"FPR `{p1.gpu_host_fpr * 100.0:.2f}%`, "
            f"F1 `{p1.gpu_host_f1 * 100.0:.2f}%`, Warm `{p1.gpu_host_warm_ms:.2f} ms` "
            f"(`{p1.gpu_host_fps:.1f} FPS`)",
            f"- Note: {p1.note}",
            "",
        ]
    )
    return "\n".join(lines)


def save_benchmark_report(report: BenchmarkReport, output_dir: Path) -> tuple[Path, Path]:
    """Write ``benchmark_report.json`` and ``benchmark_report.md`` into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_report.json"
    md_path = output_dir / "benchmark_report.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_benchmark_markdown(report), encoding="utf-8")
    return json_path, md_path


def run_comparative_benchmark(
    configs: Sequence[tuple[str, BenchmarkConfig]],
    *,
    data_dir: Path | None = None,
    detectors: dict[str, RegionDetector] | None = None,
) -> ComparativeBenchmarkReport:
    """Execute a labeled matrix of benchmark configs and aggregate into one report."""
    if not configs:
        msg = "run_comparative_benchmark requires at least one (label, BenchmarkConfig) entry."
        raise ValueError(msg)
    entries: list[ComparativeBenchmarkEntry] = []
    for label, cfg in configs:
        det = detectors.get(label) if detectors is not None else None
        report = run_benchmark(cfg, data_dir=data_dir, detector=det)
        entries.append(
            ComparativeBenchmarkEntry(
                label=label,
                backend=cfg.backend,
                encoder=cfg.encoder,
                dinov2_model=cfg.dinov2_model,
                dinov2_pretrained=cfg.dinov2_pretrained,
                report=report,
            )
        )
    device_info = entries[0].report.device_info
    return ComparativeBenchmarkReport(
        package_version=__version__,
        device_info=device_info,
        entries=tuple(entries),
    )


def _find_anomaly_metric(
    split: SplitBenchmarkResult | None,
    atype: AnomalyType,
) -> PerAnomalyMetrics | None:
    if split is None:
        return None
    for row in split.per_anomaly:
        if row.anomaly_type == atype:
            return row
    return None


def format_comparative_markdown(report: ComparativeBenchmarkReport) -> str:
    """Format a ``ComparativeBenchmarkReport`` matrix as Markdown comparison tables."""
    lines: list[str] = [
        "# Pass 2 Comparative Benchmark Matrix (`secondpass` Phase 5)",
        "",
        f"- **Device**: `{report.device_info.selected_device}` "
        f"({report.device_info.device_name or 'CPU'})",
        f"- **Package**: `hfor {report.package_version}`",
        "",
        "## `synthetic_nominal_textured` Comparison",
        "",
        (
            "| Config | Backend | Encoder | TPR | FPR | F1 | App Det | App IoU | "
            "JEPA Det | Mean ms | FPS | Peak VRAM |"
        ),
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in report.entries:
        syn = entry.report.synthetic
        if syn is None:
            continue
        app = _find_anomaly_metric(syn, AnomalyType.APPEARANCE_DEFECT)
        jepa = _find_anomaly_metric(syn, AnomalyType.JEPA_CONTEXT_MISMATCH)
        app_det = f"`{app.detection_rate * 100.0:.1f}%`" if app is not None else "—"
        app_iou = f"`{app.mean_iou:.3f}`" if app is not None else "—"
        jepa_det = f"`{jepa.detection_rate * 100.0:.1f}%`" if jepa is not None else "—"
        vram = (
            f"`{syn.latency.peak_vram_mb:.1f} MB`" if syn.latency.peak_vram_mb is not None else "—"
        )
        enc_label = (
            f"{entry.encoder.value}{'*' if entry.dinov2_pretrained else ''}"
            if entry.encoder.value == "dinov2"
            else entry.encoder.value
        )
        lines.append(
            f"| `{entry.label}` | `{entry.backend.value}` | `{enc_label}` | "
            f"`{syn.tpr * 100.0:.1f}%` | `{syn.fpr * 100.0:.1f}%` | `{syn.f1 * 100.0:.1f}%` | "
            f"{app_det} | {app_iou} | {jepa_det} | "
            f"`{syn.latency.mean_total_ms:.1f}` | `{syn.latency.fps:.2f}` | {vram} |"
        )

    has_stress = any(e.report.stress is not None for e in report.entries)
    if has_stress:
        lines.extend(
            [
                "",
                "## `cluttered_stress` Comparison",
                "",
                ("| Config | TPR | FPR | F1 | App Det | App IoU | Mean ms | FPS | Peak VRAM |"),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for entry in report.entries:
            st = entry.report.stress
            if st is None:
                continue
            app = _find_anomaly_metric(st, AnomalyType.APPEARANCE_DEFECT)
            app_det = f"`{app.detection_rate * 100.0:.1f}%`" if app is not None else "—"
            app_iou = f"`{app.mean_iou:.3f}`" if app is not None else "—"
            vram = (
                f"`{st.latency.peak_vram_mb:.1f} MB`"
                if st.latency.peak_vram_mb is not None
                else "—"
            )
            lines.append(
                f"| `{entry.label}` | `{st.tpr * 100.0:.1f}%` | `{st.fpr * 100.0:.1f}%` | "
                f"`{st.f1 * 100.0:.1f}%` | {app_det} | {app_iou} | "
                f"`{st.latency.mean_total_ms:.1f}` | `{st.latency.fps:.2f}` | {vram} |"
            )

    has_multi = any(e.report.multi_object is not None for e in report.entries)
    if has_multi:
        lines.extend(
            [
                "",
                "## `multi_object` Comparison",
                "",
                "| Config | Count Acc | Class Acc | Anomaly Acc | Scene ms | Obj ms |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for entry in report.entries:
            mo = entry.report.multi_object
            if mo is None:
                continue
            lines.append(
                f"| `{entry.label}` | `{mo.count_accuracy * 100.0:.1f}%` | "
                f"`{mo.class_accuracy * 100.0:.1f}%` | `{mo.anomaly_accuracy * 100.0:.1f}%` | "
                f"`{mo.mean_scene_ms:.1f}` | `{mo.mean_object_ms:.1f}` |"
            )

    has_dataset = any(e.report.dataset is not None for e in report.entries)
    if has_dataset:
        lines.extend(
            [
                "",
                "## `dataset` Comparison",
                "",
                (
                    "| Config | TPR | FPR | F1 | Img AUROC | Px AUROC | Px AUPRO | "
                    "Dice | IoU | Mean ms | Peak VRAM |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for entry in report.entries:
            ds = entry.report.dataset
            if ds is None:
                continue
            img_s = f"`{ds.image_auroc:.4f}`" if ds.image_auroc is not None else "—"
            px_s = f"`{ds.pixel_auroc:.4f}`" if ds.pixel_auroc is not None else "—"
            pro_s = f"`{ds.pixel_aupro:.4f}`" if ds.pixel_aupro is not None else "—"
            dice_s = f"`{ds.mask_dice:.4f}`" if ds.mask_dice is not None else "—"
            iou_s = f"`{ds.mask_iou:.4f}`" if ds.mask_iou is not None else "—"
            vram = (
                f"`{ds.latency.peak_vram_mb:.1f} MB`"
                if ds.latency.peak_vram_mb is not None
                else "—"
            )
            lines.append(
                f"| `{entry.label}` | `{ds.tpr * 100.0:.1f}%` | `{ds.fpr * 100.0:.1f}%` | "
                f"`{ds.f1 * 100.0:.1f}%` | {img_s} | {px_s} | {pro_s} | "
                f"{dice_s} | {iou_s} | `{ds.latency.mean_total_ms:.1f}` | {vram} |"
            )

    lines.append("")
    lines.append("*`dinov2*` denotes pretrained weights loaded from `/models`.*")
    lines.append("")
    return "\n".join(lines)


def save_comparative_report(
    report: ComparativeBenchmarkReport,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write ``comparative_report.json`` and ``comparative_report.md`` into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "comparative_report.json"
    md_path = output_dir / "comparative_report.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_comparative_markdown(report), encoding="utf-8")
    return json_path, md_path
