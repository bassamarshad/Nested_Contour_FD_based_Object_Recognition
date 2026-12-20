"""Cross-backend inference acceleration profiler comparing batching, AMP, compile, and ORT."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from hfor import __version__
from hfor.acceleration.onnx_encoder import OnnxDenseVisualEncoder
from hfor.acceleration.onnx_export import export_dinov2_onnx
from hfor.datasets import AssemblyType, RenderConfig, generate_sample
from hfor.embeddings.encoders import TimmDinov2Encoder
from hfor.embeddings.extractor import HierarchicalEmbeddingExtractor
from hfor.embeddings.types import Dinov2Config, EmbeddingBackend, EmbeddingConfig
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    LocalizationPipelineConfig,
    LocalizedObjectResult,
    OracleMaskDetector,
    TilingConfig,
)
from hfor.runtime import DeviceInfo, detect_device
from hfor.schema.graph import SCHEMA_VERSION


class AccelProfileRow(BaseModel):
    """Latency, throughput, VRAM, and numerical parity row for one backend config."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    mean_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p50_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_ms: float = Field(ge=0.0, allow_inf_nan=False)
    fps: float = Field(ge=0.0, allow_inf_nan=False)
    peak_vram_mb: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    max_abs_diff: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    min_cosine_sim: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    notes: str = ""


class AccelBenchmarkReport(BaseModel):
    """Acceleration matrix report comparing eager, unified batching, AMP, compile, and ORT."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SCHEMA_VERSION, min_length=1)
    package_version: str = Field(min_length=1)
    device_info: DeviceInfo
    model_name: str = Field(min_length=1)
    input_size: int = Field(ge=56)
    warmup_iters: int = Field(ge=0)
    measure_iters: int = Field(ge=1)
    rows: tuple[AccelProfileRow, ...]


def _measure_extractor(
    extractor: HierarchicalEmbeddingExtractor,
    localized: LocalizedObjectResult,
    *,
    label: str,
    backend_name: str,
    device: str,
    warmup_iters: int,
    measure_iters: int,
    ref_parent_vec: np.ndarray[tuple[int], np.dtype[np.float32]] | None,
    notes: str = "",
) -> tuple[AccelProfileRow, np.ndarray[tuple[int], np.dtype[np.float32]]]:
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(torch.device(device))
        torch.cuda.synchronize(torch.device(device))

    last_bundle = None
    for _ in range(warmup_iters):
        last_bundle = extractor.extract_object(localized)
    if use_cuda:
        torch.cuda.synchronize(torch.device(device))

    timings_ms: list[float] = []
    for _ in range(measure_iters):
        t0 = time.perf_counter()
        last_bundle = extractor.extract_object(localized)
        if use_cuda:
            torch.cuda.synchronize(torch.device(device))
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    assert last_bundle is not None
    vec = np.asarray(last_bundle.parent_embedding.vector, dtype=np.float32)
    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)
    peak_vram = (
        float(torch.cuda.max_memory_allocated(torch.device(device))) / (1024.0 * 1024.0)
        if use_cuda
        else None
    )

    max_diff: float | None = None
    min_cos: float | None = None
    if ref_parent_vec is not None:
        max_diff = float(np.max(np.abs(vec - ref_parent_vec)))
        denom = max(
            float(np.linalg.norm(vec)) * float(np.linalg.norm(ref_parent_vec)),
            1e-8,
        )
        min_cos = float(np.dot(vec, ref_parent_vec) / denom)

    row = AccelProfileRow(
        label=label,
        backend=backend_name,
        mean_ms=mean_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        fps=fps,
        peak_vram_mb=peak_vram,
        max_abs_diff=max_diff,
        min_cosine_sim=min_cos,
        notes=notes,
    )
    return row, vec


def run_acceleration_benchmark(
    *,
    model_name: str = "vit_small_patch14_dinov2.lvd142m",
    input_size: int = 224,
    feature_layers: tuple[int, ...] | None = (-4, -1),
    pretrained: bool = False,
    model_dir: Path = Path("/models"),
    device: str = "auto",
    warmup_iters: int = 2,
    measure_iters: int = 6,
    include_compile: bool = False,
    include_onnx: bool = True,
    onnx_dir: Path | None = None,
    canvas_size: int = 256,
    tile_scales: tuple[int, ...] = (64, 128),
) -> AccelBenchmarkReport:
    """Profile Pass 2 embedding extraction across batching, precision, compile, and ORT."""
    dev_info = detect_device(prefer_cuda=(device != "cpu"))
    resolved_device = dev_info.selected_device if device == "auto" else device
    use_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()

    sample = generate_sample(
        AssemblyType.CIRCULAR_BADGE,
        seed=77,
        sample_id="accel_bench_sample",
        render_config=RenderConfig.nominal_textured(image_size=512),
    )
    detector = OracleMaskDetector.from_graph(sample.record.expected_graph)
    loc_cfg = LocalizationPipelineConfig(
        canonicalize=CanonicalizeConfig(canvas_size=canvas_size),
        tiling=TilingConfig(scales=tile_scales),
    )
    localized = HierarchicalLocalizer(detector, config=loc_cfg).localize_single(
        sample.image, source_image_id=sample.record.sample_id
    )

    def _make_dinov2_cfg(
        *,
        precision: Literal["fp16", "bf16", "fp32"],
        compile_model: bool = False,
        batch_size: int = 32,
    ) -> Dinov2Config:
        return Dinov2Config(
            model_name=model_name,
            input_size=input_size,
            feature_layers=feature_layers,
            pretrained=pretrained,
            model_dir=model_dir,
            local_files_only=True,
            device=resolved_device,
            cuda_precision=precision,
            use_fp16_on_cuda=(precision != "fp32"),
            compile_model=compile_model,
            batch_size=batch_size,
        )

    rows: list[AccelProfileRow] = []

    base_enc = TimmDinov2Encoder(_make_dinov2_cfg(precision="fp32", batch_size=32))
    eager_3call_cfg = EmbeddingConfig(
        backend=EmbeddingBackend.DINOV2,
        dinov2=base_enc.config,
        unified_batch_encoding=False,
    )
    eager_row, ref_vec = _measure_extractor(
        HierarchicalEmbeddingExtractor(base_enc, config=eager_3call_cfg),
        localized,
        label="pytorch_eager_3call_fp32",
        backend_name=resolved_device,
        device=resolved_device,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        ref_parent_vec=None,
        notes="baseline sequential 3-call encode_batch",
    )
    rows.append(eager_row)

    unified_fp32_cfg = EmbeddingConfig(
        backend=EmbeddingBackend.DINOV2,
        dinov2=base_enc.config,
        unified_batch_encoding=True,
    )
    u32_row, _ = _measure_extractor(
        HierarchicalEmbeddingExtractor(base_enc, config=unified_fp32_cfg),
        localized,
        label="pytorch_unified_fp32",
        backend_name=resolved_device,
        device=resolved_device,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        ref_parent_vec=ref_vec,
        notes="single-pass unified batch",
    )
    rows.append(u32_row)

    if use_cuda:
        fp16_enc = TimmDinov2Encoder(_make_dinov2_cfg(precision="fp16", batch_size=64))
        u16_row, _ = _measure_extractor(
            HierarchicalEmbeddingExtractor(
                fp16_enc,
                config=EmbeddingConfig(
                    backend=EmbeddingBackend.DINOV2,
                    dinov2=fp16_enc.config,
                    unified_batch_encoding=True,
                ),
            ),
            localized,
            label="pytorch_unified_fp16",
            backend_name=resolved_device,
            device=resolved_device,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            ref_parent_vec=ref_vec,
            notes="CUDA AMP fp16, batch_size=64",
        )
        rows.append(u16_row)

        if torch.cuda.is_bf16_supported():
            bf16_enc = TimmDinov2Encoder(_make_dinov2_cfg(precision="bf16", batch_size=64))
            ubf16_row, _ = _measure_extractor(
                HierarchicalEmbeddingExtractor(
                    bf16_enc,
                    config=EmbeddingConfig(
                        backend=EmbeddingBackend.DINOV2,
                        dinov2=bf16_enc.config,
                        unified_batch_encoding=True,
                    ),
                ),
                localized,
                label="pytorch_unified_bf16",
                backend_name=resolved_device,
                device=resolved_device,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                ref_parent_vec=ref_vec,
                notes="CUDA AMP bf16, batch_size=64",
            )
            rows.append(ubf16_row)

    if include_compile:
        comp_enc = TimmDinov2Encoder(
            _make_dinov2_cfg(
                precision="fp16" if use_cuda else "fp32",
                compile_model=True,
                batch_size=64,
            )
        )
        note = "torch.compile active" if comp_enc._compiled else "fallback to eager"
        comp_row, _ = _measure_extractor(
            HierarchicalEmbeddingExtractor(
                comp_enc,
                config=EmbeddingConfig(
                    backend=EmbeddingBackend.DINOV2,
                    dinov2=comp_enc.config,
                    unified_batch_encoding=True,
                ),
            ),
            localized,
            label="pytorch_unified_compile",
            backend_name=resolved_device,
            device=resolved_device,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            ref_parent_vec=ref_vec,
            notes=note,
        )
        rows.append(comp_row)

    if include_onnx:
        tmp_ctx = (
            tempfile.TemporaryDirectory(prefix="hfor_onnx_prof_") if onnx_dir is None else None
        )
        target_onnx_dir = Path(tmp_ctx.name) if tmp_ctx is not None else onnx_dir
        assert target_onnx_dir is not None
        try:
            if not (target_onnx_dir / "dinov2_onnx_manifest.json").is_file():
                export_dinov2_onnx(base_enc, target_onnx_dir, verify_parity=False)
            ort_enc = OnnxDenseVisualEncoder(target_onnx_dir, batch_size=32)
            ort_row, _ = _measure_extractor(
                HierarchicalEmbeddingExtractor(
                    ort_enc,
                    config=EmbeddingConfig(
                        backend=EmbeddingBackend.DINOV2,
                        dinov2=base_enc.config,
                        unified_batch_encoding=True,
                    ),
                ),
                localized,
                label="onnx_runtime_cpu_unified",
                backend_name="onnxruntime:cpu",
                device="cpu",
                warmup_iters=max(1, warmup_iters),
                measure_iters=measure_iters,
                ref_parent_vec=ref_vec,
                notes=f"providers={list(ort_enc.providers)}",
            )
            rows.append(ort_row)
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    return AccelBenchmarkReport(
        package_version=__version__,
        device_info=dev_info,
        model_name=model_name,
        input_size=input_size,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        rows=tuple(rows),
    )


def format_acceleration_markdown(report: AccelBenchmarkReport) -> str:
    """Format an ``AccelBenchmarkReport`` as a concise Markdown comparison table."""
    lines = [
        "# Pass 2 Inference Acceleration Benchmark",
        "",
        f"- **Device**: `{report.device_info.selected_device}` "
        f"({report.device_info.device_name or 'CPU'})",
        f"- **Model**: `{report.model_name}` (`input_size={report.input_size}`)",
        f"- **Iterations**: warmup=`{report.warmup_iters}`, measure=`{report.measure_iters}`",
        "",
        "| Label | Backend | Mean ms | p50 ms | p95 ms | FPS | Peak VRAM (MB) | "
        "Max Diff | Min Cos | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in report.rows:
        vram_s = f"{r.peak_vram_mb:.1f}" if r.peak_vram_mb is not None else "—"
        diff_s = f"{r.max_abs_diff:.2e}" if r.max_abs_diff is not None else "ref"
        cos_s = f"{r.min_cosine_sim:.6f}" if r.min_cosine_sim is not None else "ref"
        lines.append(
            f"| `{r.label}` | `{r.backend}` | `{r.mean_ms:.2f}` | `{r.p50_ms:.2f}` | "
            f"`{r.p95_ms:.2f}` | `{r.fps:.2f}` | {vram_s} | {diff_s} | {cos_s} | {r.notes} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_acceleration_report(
    report: AccelBenchmarkReport,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write ``accel_report.json`` and ``accel_report.md`` into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "accel_report.json"
    md_path = output_dir / "accel_report.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_acceleration_markdown(report), encoding="utf-8")
    return json_path, md_path
