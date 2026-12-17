"""End-to-end synthetic, multi-object, and mounted `/data` benchmark runners."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hfor.anomaly.scorer import BankInspector, InspectionReport, inspect_graph
from hfor.benchmark.metrics import (
    AnomalyTypeMetrics,
    BenchmarkReport,
    DataDirBenchmarkResult,
    DataFixtureSampleSummary,
    MultiObjectBenchmarkResult,
    PipelineLatencyBreakdown,
    SyntheticBenchmarkResult,
    collect_benchmark_environment,
    evaluate_localization_match,
    summarize_latencies,
)
from hfor.datasets.archetypes import AssemblyType, list_archetypes
from hfor.datasets.generator import (
    PASS1_ANOMALY_TYPES,
    GeneratedSample,
    RenderConfig,
    generate_dataset,
    generate_sample,
    make_default_anomaly_spec,
)
from hfor.datasets.loader import iter_dataset, load_image_file, load_manifest
from hfor.extraction.pipeline import ExtractionConfig, extract_hierarchy_graph
from hfor.models.reference_bank import (
    NominalReferenceBank,
    fit_reference_bank_from_dataset,
    fit_reference_bank_from_graphs,
)
from hfor.schema.graph import BoundingBox, HierarchyGraph
from hfor.viz.overlay import render_anomaly_overlay

SUPPORTED_IMAGE_EXTENSIONS: Final[tuple[str, ...]] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
)


class SyntheticBenchmarkConfig(BaseModel):
    """Configuration for disjoint-seed synthetic accuracy and latency benchmarking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_seed: int = 42
    eval_seed: int = 1042
    golden_per_archetype: int = Field(default=3, ge=1, le=20)
    train_nominal_per_archetype: int = Field(default=4, ge=1, le=20)
    eval_clean_per_archetype: int = Field(default=2, ge=0, le=20)
    eval_nominal_per_archetype: int = Field(default=4, ge=1, le=20)
    eval_anomalies_per_type: int = Field(default=1, ge=1, le=10)
    include_jitter_anomalies: bool = True
    include_overlay: bool = True
    iou_threshold: float = Field(default=0.25, gt=0.0, le=1.0, allow_inf_nan=False)
    cold_subset_limit: int = Field(default=9, ge=1, le=50)

    @model_validator(mode="after")
    def _validate_disjoint_seeds(self) -> SyntheticBenchmarkConfig:
        if self.train_seed == self.eval_seed:
            msg = (
                f"train_seed ({self.train_seed}) and eval_seed ({self.eval_seed}) "
                "must be distinct to prevent evaluation data leakage."
            )
            raise ValueError(msg)
        return self


def build_default_synthetic_bank(
    *,
    base_seed: int = 42,
    golden_per_archetype: int = 3,
    nominal_per_archetype: int = 4,
    extraction_config: ExtractionConfig | None = None,
) -> NominalReferenceBank:
    """Fit a deterministic multi-archetype ``NominalReferenceBank`` in memory."""
    e_cfg = extraction_config if extraction_config is not None else ExtractionConfig()
    _, train_samples = generate_dataset(
        output_dir=None,
        base_seed=base_seed,
        golden_per_archetype=golden_per_archetype,
        nominal_per_archetype=nominal_per_archetype,
        anomalies_per_type=0,
    )
    graphs_by_class: dict[str, list[HierarchyGraph]] = {}
    templates_by_class: dict[str, HierarchyGraph] = {}
    golden_classes: set[str] = set()

    for sample in train_samples:
        obj_class = sample.record.assembly_type
        extracted = extract_hierarchy_graph(
            sample.image,
            source_image_id=sample.record.sample_id,
            object_class=obj_class,
            config=e_cfg,
        )
        graphs_by_class.setdefault(obj_class, []).append(extracted)
        if obj_class not in templates_by_class or (
            sample.record.split == "golden" and obj_class not in golden_classes
        ):
            templates_by_class[obj_class] = sample.record.expected_graph
            if sample.record.split == "golden":
                golden_classes.add(obj_class)

    return fit_reference_bank_from_graphs(
        graphs_by_class,
        templates_by_class=templates_by_class,
        extraction_config=e_cfg,
    )


def _generate_eval_samples(cfg: SyntheticBenchmarkConfig) -> list[GeneratedSample]:
    """Generate disjoint-seed synthetic evaluation samples (clean, jitter, anomalies)."""
    archetypes = list_archetypes()
    clean_cfg = RenderConfig.clean()
    jitter_cfg = RenderConfig.nominal_jitter()

    samples: list[GeneratedSample] = []
    next_seed = cfg.eval_seed

    for atype in archetypes:
        for idx in range(cfg.eval_clean_per_archetype):
            samples.append(
                generate_sample(
                    atype,
                    seed=next_seed,
                    split="golden",
                    render_config=clean_cfg,
                    sample_id=f"eval_{atype.value}_clean_{idx:03d}",
                )
            )
            next_seed += 1

        for idx in range(cfg.eval_nominal_per_archetype):
            samples.append(
                generate_sample(
                    atype,
                    seed=next_seed,
                    split="nominal_val",
                    render_config=jitter_cfg,
                    sample_id=f"eval_{atype.value}_nominal_{idx:03d}",
                )
            )
            next_seed += 1

        for anomaly_type in PASS1_ANOMALY_TYPES:
            for idx in range(cfg.eval_anomalies_per_type):
                spec = make_default_anomaly_spec(atype, anomaly_type)
                samples.append(
                    generate_sample(
                        atype,
                        seed=next_seed,
                        split="anomaly_test",
                        anomaly_spec=spec,
                        render_config=clean_cfg,
                        sample_id=f"eval_{atype.value}_anom_{anomaly_type.value}_clean_{idx:03d}",
                    )
                )
                next_seed += 1

                if cfg.include_jitter_anomalies:
                    samples.append(
                        generate_sample(
                            atype,
                            seed=next_seed,
                            split="anomaly_test",
                            anomaly_spec=spec,
                            render_config=jitter_cfg,
                            sample_id=(
                                f"eval_{atype.value}_anom_{anomaly_type.value}_jitter_{idx:03d}"
                            ),
                        )
                    )
                    next_seed += 1

    return samples


def run_synthetic_benchmark(
    config: SyntheticBenchmarkConfig | None = None,
    *,
    bank: NominalReferenceBank | None = None,
) -> tuple[SyntheticBenchmarkResult, BankInspector]:
    """Run disjoint-seed synthetic accuracy, localization, and latency benchmarks."""
    cfg = config if config is not None else SyntheticBenchmarkConfig()
    resolved_bank = (
        bank
        if bank is not None
        else build_default_synthetic_bank(
            base_seed=cfg.train_seed,
            golden_per_archetype=cfg.golden_per_archetype,
            nominal_per_archetype=cfg.train_nominal_per_archetype,
        )
    )
    inspector = BankInspector(resolved_bank)
    eval_samples = _generate_eval_samples(cfg)

    extract_times: list[float] = []
    match_score_times: list[float] = []
    overlay_times: list[float] = []
    warm_total_times: list[float] = []
    extracted_graphs: list[HierarchyGraph] = []

    tp = 0
    fp = 0
    tn = 0
    fn = 0
    class_correct = 0
    nominal_count = 0
    anomalous_count = 0
    nominal_matched_slots = 0
    nominal_expected_slots = 0

    per_type_stats: dict[str, dict[str, float]] = {
        atype.value: {
            "count": 0.0,
            "detected": 0.0,
            "exact_type": 0.0,
            "iou_hit": 0.0,
            "center_hit": 0.0,
            "iou_sum": 0.0,
        }
        for atype in PASS1_ANOMALY_TYPES
    }

    for sample in eval_samples:
        t0 = time.perf_counter()
        graph = extract_hierarchy_graph(
            sample.image,
            source_image_id=sample.record.sample_id,
            config=resolved_bank.extraction_config,
        )
        t1 = time.perf_counter()
        report = inspector.inspect_graph(graph)
        t2 = time.perf_counter()
        if cfg.include_overlay:
            _ = render_anomaly_overlay(sample.image, report)
            t3 = time.perf_counter()
            overlay_ms = (t3 - t2) * 1000.0
            overlay_times.append(overlay_ms)
        else:
            overlay_ms = 0.0

        extract_ms = (t1 - t0) * 1000.0
        match_score_ms = (t2 - t1) * 1000.0
        extract_times.append(extract_ms)
        match_score_times.append(match_score_ms)
        warm_total_times.append(extract_ms + match_score_ms + overlay_ms)
        extracted_graphs.append(graph)

        if report.object_class == sample.record.assembly_type:
            class_correct += 1

        if sample.record.is_anomalous:
            anomalous_count += 1
            if report.is_anomalous:
                tp += 1
            else:
                fn += 1

            injected_type = sample.record.injected_anomalies[0].anomaly_type
            bucket = per_type_stats[injected_type.value]
            bucket["count"] += 1.0
            if report.is_anomalous:
                bucket["detected"] += 1.0
            pred_types = {flag.anomaly_type for flag in report.scored_graph.anomaly_summary}
            if injected_type in pred_types:
                bucket["exact_type"] += 1.0

            iou_hit, center_hit, mean_iou = evaluate_localization_match(
                sample.record.anomaly_regions,
                report.localized_regions,
                iou_threshold=cfg.iou_threshold,
            )
            if iou_hit:
                bucket["iou_hit"] += 1.0
            if center_hit:
                bucket["center_hit"] += 1.0
            bucket["iou_sum"] += mean_iou
        else:
            nominal_count += 1
            nominal_matched_slots += report.matched_slot_count
            nominal_expected_slots += report.expected_slot_count
            if report.is_anomalous:
                fp += 1
            else:
                tn += 1

    cold_limit = min(len(extracted_graphs), cfg.cold_subset_limit)
    cold_match_times: list[float] = []
    for graph in extracted_graphs[:cold_limit]:
        tc0 = time.perf_counter()
        _ = inspect_graph(graph, resolved_bank)
        tc1 = time.perf_counter()
        cold_match_times.append((tc1 - tc0) * 1000.0)

    extract_stats = summarize_latencies(extract_times)
    match_stats = summarize_latencies(match_score_times)
    overlay_stats = summarize_latencies(overlay_times) if cfg.include_overlay else None
    warm_stats = summarize_latencies(warm_total_times)
    cold_match_mean = float(np.mean(cold_match_times)) if cold_match_times else match_stats.mean_ms
    overlay_mean = overlay_stats.mean_ms if overlay_stats is not None else 0.0
    cold_sample_mean = extract_stats.mean_ms + cold_match_mean + overlay_mean
    warm_speedup = cold_sample_mean / max(warm_stats.mean_ms, 1e-6)
    throughput_fps = 1000.0 / max(warm_stats.mean_ms, 1e-6)

    fpr = fp / max(nominal_count, 1)
    tpr = tp / max(anomalous_count, 1)
    precision = tp / max(tp + fp, 1) if (tp + fp) > 0 else 1.0
    f1 = (2.0 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0.0 else 0.0
    arch_acc = class_correct / max(len(eval_samples), 1)
    slot_recall = nominal_matched_slots / max(nominal_expected_slots, 1)

    per_anomaly_metrics: dict[str, AnomalyTypeMetrics] = {}
    for atype_val, bucket in per_type_stats.items():
        cnt = int(bucket["count"])
        denom = max(cnt, 1)
        per_anomaly_metrics[atype_val] = AnomalyTypeMetrics(
            anomaly_type=atype_val,
            sample_count=cnt,
            detected_count=int(bucket["detected"]),
            exact_type_count=int(bucket["exact_type"]),
            detection_rate=bucket["detected"] / denom,
            exact_type_rate=bucket["exact_type"] / denom,
            localized_iou_hit_rate=bucket["iou_hit"] / denom,
            localized_center_hit_rate=bucket["center_hit"] / denom,
            mean_iou=bucket["iou_sum"] / denom,
        )

    result = SyntheticBenchmarkResult(
        train_seed=cfg.train_seed,
        eval_seed=cfg.eval_seed,
        archetypes=resolved_bank.list_object_classes(),
        nominal_sample_count=nominal_count,
        anomalous_sample_count=anomalous_count,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        false_positive_rate=fpr,
        true_positive_rate=tpr,
        precision=precision,
        f1_score=f1,
        archetype_accuracy=arch_acc,
        nominal_slot_recall=slot_recall,
        per_anomaly_type=per_anomaly_metrics,
        latency=PipelineLatencyBreakdown(
            bank_compile_ms=inspector.compile_time_ms,
            extract=extract_stats,
            match_and_score=match_stats,
            overlay=overlay_stats,
            total_warm=warm_stats,
            cold_sample_mean_ms=cold_sample_mean,
            warm_speedup_factor=warm_speedup,
            throughput_fps=throughput_fps,
        ),
    )
    return (result, inspector)


def compose_multi_object_scene(
    samples: Sequence[GeneratedSample],
    *,
    padding_px: int = 48,
    background_intensity: int = 20,
) -> tuple[NDArray[np.uint8], list[BoundingBox]]:
    """Tile multiple ``GeneratedSample`` images onto a unified scene canvas."""
    if not samples:
        msg = "samples cannot be empty when composing a multi-object scene."
        raise ValueError(msg)

    n_items = len(samples)
    cols = min(3, n_items) if n_items <= 3 else math.ceil(math.sqrt(n_items))
    rows = math.ceil(n_items / cols)

    tile_h = max(int(s.image.shape[0]) for s in samples)
    tile_w = max(int(s.image.shape[1]) for s in samples)
    canvas_h = padding_px + rows * (tile_h + padding_px)
    canvas_w = padding_px + cols * (tile_w + padding_px)

    canvas: NDArray[np.uint8] = np.full(
        (canvas_h, canvas_w),
        fill_value=background_intensity,
        dtype=np.uint8,
    )
    tile_boxes: list[BoundingBox] = []
    for idx, sample in enumerate(samples):
        r = idx // cols
        c = idx % cols
        y0 = padding_px + r * (tile_h + padding_px)
        x0 = padding_px + c * (tile_w + padding_px)
        sh, sw = sample.image.shape[:2]
        canvas[y0 : y0 + sh, x0 : x0 + sw] = sample.image
        tile_boxes.append(
            BoundingBox(
                x=float(x0),
                y=float(y0),
                width=float(sw),
                height=float(sh),
            )
        )
    return (canvas, tile_boxes)


def _match_reports_to_tiles(
    reports: Sequence[InspectionReport],
    tile_boxes: Sequence[BoundingBox],
) -> dict[int, InspectionReport]:
    """Assign each ``InspectionReport`` to the tile enclosing its root center."""
    assigned: dict[int, InspectionReport] = {}
    for rep in reports:
        root = rep.scored_graph.get_node(rep.scored_graph.root_node_id)
        cx = root.pose.center.x
        cy = root.pose.center.y
        for idx, box in enumerate(tile_boxes):
            if box.x_min <= cx <= box.x_max and box.y_min <= cy <= box.y_max:
                assigned[idx] = rep
                break
    return assigned


def run_multi_object_benchmark(
    inspector: BankInspector,
    *,
    seed: int = 2042,
) -> MultiObjectBenchmarkResult:
    """Evaluate multi-object ``inspect_scene`` across nominal and mixed scenes."""
    jitter_cfg = RenderConfig.nominal_jitter()
    clean_cfg = RenderConfig.clean()

    scene_specs: list[list[GeneratedSample]] = [
        [
            generate_sample(
                AssemblyType.OCTAGONAL_SIGN,
                seed=seed,
                split="nominal_val",
                render_config=jitter_cfg,
            ),
            generate_sample(
                AssemblyType.CIRCULAR_BADGE,
                seed=seed + 1,
                split="nominal_val",
                render_config=jitter_cfg,
            ),
            generate_sample(
                AssemblyType.RECTANGULAR_PLATE,
                seed=seed + 2,
                split="nominal_val",
                render_config=jitter_cfg,
            ),
        ],
        [
            generate_sample(
                AssemblyType.OCTAGONAL_SIGN,
                seed=seed + 3,
                split="nominal_val",
                render_config=jitter_cfg,
            ),
            generate_sample(
                AssemblyType.CIRCULAR_BADGE,
                seed=seed + 4,
                split="anomaly_test",
                anomaly_spec=make_default_anomaly_spec(
                    AssemblyType.CIRCULAR_BADGE,
                    PASS1_ANOMALY_TYPES[2],  # SPATIAL_DRIFT
                ),
                render_config=clean_cfg,
            ),
            generate_sample(
                AssemblyType.RECTANGULAR_PLATE,
                seed=seed + 5,
                split="nominal_val",
                render_config=jitter_cfg,
            ),
        ],
        [
            generate_sample(
                AssemblyType.RECTANGULAR_PLATE,
                seed=seed + 6,
                split="anomaly_test",
                anomaly_spec=make_default_anomaly_spec(
                    AssemblyType.RECTANGULAR_PLATE,
                    PASS1_ANOMALY_TYPES[0],  # MISSING_CHILD
                ),
                render_config=clean_cfg,
            ),
            generate_sample(
                AssemblyType.OCTAGONAL_SIGN,
                seed=seed + 7,
                split="nominal_val",
                render_config=jitter_cfg,
            ),
        ],
        [
            generate_sample(
                AssemblyType.CIRCULAR_BADGE,
                seed=seed + 8,
                split="nominal_val",
                render_config=jitter_cfg,
            ),
            generate_sample(
                AssemblyType.OCTAGONAL_SIGN,
                seed=seed + 9,
                split="anomaly_test",
                anomaly_spec=make_default_anomaly_spec(
                    AssemblyType.OCTAGONAL_SIGN,
                    PASS1_ANOMALY_TYPES[4],  # SCALE_SHIFT
                ),
                render_config=clean_cfg,
            ),
            generate_sample(
                AssemblyType.RECTANGULAR_PLATE,
                seed=seed + 10,
                split="anomaly_test",
                anomaly_spec=make_default_anomaly_spec(
                    AssemblyType.RECTANGULAR_PLATE,
                    PASS1_ANOMALY_TYPES[5],  # SHAPE_DEFECT
                ),
                render_config=clean_cfg,
            ),
        ],
    ]

    scene_latencies_ms: list[float] = []
    total_expected = 0
    total_detected = 0
    exact_count_scenes = 0
    class_correct = 0
    anomaly_correct = 0

    for scene_idx, items in enumerate(scene_specs):
        scene_img, tile_boxes = compose_multi_object_scene(items)
        t0 = time.perf_counter()
        reports = inspector.inspect_scene(scene_img, source_image_id=f"scene_{scene_idx:02d}")
        t1 = time.perf_counter()
        scene_latencies_ms.append((t1 - t0) * 1000.0)

        total_expected += len(items)
        total_detected += len(reports)
        if len(reports) == len(items):
            exact_count_scenes += 1

        tile_map = _match_reports_to_tiles(reports, tile_boxes)
        for idx, sample in enumerate(items):
            matched_rep = tile_map.get(idx)
            if matched_rep is None:
                continue
            if matched_rep.object_class == sample.record.assembly_type:
                class_correct += 1
            if matched_rep.is_anomalous == sample.record.is_anomalous:
                anomaly_correct += 1

    latency_stats = summarize_latencies(scene_latencies_ms)
    total_scene_ms = sum(scene_latencies_ms)
    return MultiObjectBenchmarkResult(
        scene_count=len(scene_specs),
        total_objects_expected=total_expected,
        total_objects_detected=total_detected,
        exact_object_count_scenes=exact_count_scenes,
        count_accuracy=exact_count_scenes / max(len(scene_specs), 1),
        class_accuracy=class_correct / max(total_expected, 1),
        anomaly_detection_accuracy=anomaly_correct / max(total_expected, 1),
        scene_latency=latency_stats,
        per_object_mean_ms=total_scene_ms / max(total_expected, 1),
    )


def run_data_dir_benchmark(
    data_dir: Path,
    *,
    bank: NominalReferenceBank | None = None,
    iou_threshold: float = 0.25,
) -> DataDirBenchmarkResult:
    """Benchmark a mounted `/data` directory in ``manifest`` or ``raw_images`` mode."""
    if not data_dir.is_dir():
        msg = f"Data directory not found: '{data_dir}'."
        raise FileNotFoundError(msg)

    manifest_path = data_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = load_manifest(data_dir)
        resolved_bank = bank
        if resolved_bank is None:
            has_nominal = any(not entry.is_anomalous for entry in manifest.samples)
            if has_nominal:
                resolved_bank = fit_reference_bank_from_dataset(data_dir)
            else:
                resolved_bank = build_default_synthetic_bank()

        inspector = BankInspector(resolved_bank)
        latencies_ms: list[float] = []
        summaries: list[DataFixtureSampleSummary] = []

        class_correct = 0
        det_correct = 0
        nom_count = 0
        anom_count = 0
        fp = 0
        tp = 0
        iou_hits = 0

        for entry, sample in zip(manifest.samples, iter_dataset(data_dir), strict=True):
            t0 = time.perf_counter()
            report = inspector.inspect_image(
                sample.image,
                source_image_id=sample.record.sample_id,
            )
            t1 = time.perf_counter()
            elapsed_ms = (t1 - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            if report.object_class == sample.record.assembly_type:
                class_correct += 1
            if report.is_anomalous == sample.record.is_anomalous:
                det_correct += 1

            iou_hit: bool | None = None
            if sample.record.is_anomalous:
                anom_count += 1
                if report.is_anomalous:
                    tp += 1
                hit, _, _ = evaluate_localization_match(
                    sample.record.anomaly_regions,
                    report.localized_regions,
                    iou_threshold=iou_threshold,
                )
                iou_hit = hit
                if hit:
                    iou_hits += 1
            else:
                nom_count += 1
                if report.is_anomalous:
                    fp += 1

            summaries.append(
                DataFixtureSampleSummary(
                    sample_id=sample.record.sample_id,
                    relpath=entry.image_relpath,
                    predicted_class=report.object_class,
                    is_anomalous=report.is_anomalous,
                    max_fused_score=report.max_fused_score,
                    matched_slot_count=report.matched_slot_count,
                    expected_slot_count=report.expected_slot_count,
                    anomaly_types=tuple(
                        flag.anomaly_type.value for flag in report.scored_graph.anomaly_summary
                    ),
                    total_ms=elapsed_ms,
                    ground_truth_class=sample.record.assembly_type,
                    ground_truth_anomalous=sample.record.is_anomalous,
                    localized_iou_hit=iou_hit,
                )
            )

        total_samples = len(summaries)
        return DataDirBenchmarkResult(
            data_dir=str(data_dir),
            mode="manifest",
            sample_count=total_samples,
            anomalous_predicted_count=sum(1 for s in summaries if s.is_anomalous),
            archetype_accuracy=class_correct / max(total_samples, 1),
            detection_accuracy=det_correct / max(total_samples, 1),
            false_positive_rate=(fp / nom_count) if nom_count > 0 else None,
            true_positive_rate=(tp / anom_count) if anom_count > 0 else None,
            localized_iou_hit_rate=(iou_hits / anom_count) if anom_count > 0 else None,
            latency=summarize_latencies(latencies_ms),
            samples=tuple(summaries),
        )

    image_paths = sorted(
        path
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not image_paths:
        msg = f"No supported image files found in '{data_dir}'."
        raise ValueError(msg)

    resolved_bank = bank if bank is not None else build_default_synthetic_bank()
    inspector = BankInspector(resolved_bank)
    latencies_ms = []
    summaries = []

    for img_path in image_paths:
        image = load_image_file(img_path)
        t0 = time.perf_counter()
        report = inspector.inspect_image(image, source_image_id=img_path.stem)
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        rel = img_path.relative_to(data_dir).as_posix()
        summaries.append(
            DataFixtureSampleSummary(
                sample_id=img_path.stem,
                relpath=rel,
                predicted_class=report.object_class,
                is_anomalous=report.is_anomalous,
                max_fused_score=report.max_fused_score,
                matched_slot_count=report.matched_slot_count,
                expected_slot_count=report.expected_slot_count,
                anomaly_types=tuple(
                    flag.anomaly_type.value for flag in report.scored_graph.anomaly_summary
                ),
                total_ms=elapsed_ms,
            )
        )

    return DataDirBenchmarkResult(
        data_dir=str(data_dir),
        mode="raw_images",
        sample_count=len(summaries),
        anomalous_predicted_count=sum(1 for s in summaries if s.is_anomalous),
        latency=summarize_latencies(latencies_ms),
        samples=tuple(summaries),
    )


def run_benchmark_suite(
    *,
    run_synthetic: bool = True,
    run_multi_object: bool = True,
    synthetic_config: SyntheticBenchmarkConfig | None = None,
    data_dir: Path | None = None,
    bank: NominalReferenceBank | None = None,
) -> BenchmarkReport:
    """Execute requested benchmark suites and assemble a ``BenchmarkReport``."""
    env = collect_benchmark_environment()
    syn_res: SyntheticBenchmarkResult | None = None
    mo_res: MultiObjectBenchmarkResult | None = None
    data_res: DataDirBenchmarkResult | None = None

    inspector: BankInspector | None = BankInspector(bank) if bank is not None else None
    if run_synthetic:
        syn_res, inspector = run_synthetic_benchmark(synthetic_config, bank=bank)
    if run_multi_object:
        if inspector is None:
            resolved_bank = bank if bank is not None else build_default_synthetic_bank()
            inspector = BankInspector(resolved_bank)
        mo_res = run_multi_object_benchmark(inspector)
    if data_dir is not None:
        data_res = run_data_dir_benchmark(data_dir, bank=bank)

    return BenchmarkReport(
        environment=env,
        synthetic=syn_res,
        multi_object=mo_res,
        data_dir=data_res,
    )
