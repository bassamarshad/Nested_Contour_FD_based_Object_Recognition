"""Stateless FastAPI HTTP inference service for Pass 2 micro-anomaly inspection."""

from __future__ import annotations

import base64
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from numpy.typing import NDArray
from starlette.concurrency import run_in_threadpool

from hfor import __version__
from hfor.anomaly.pipeline import Pass2AnomalyPipeline
from hfor.localization import (
    CanonicalizeConfig,
    GroundingDinoSam2Config,
    GroundingDinoSam2Detector,
    HierarchicalLocalizer,
    LocalizationBackend,
    LocalizationPipelineConfig,
    NeuralFpnConfig,
    NeuralFpnDetector,
    RegionDetector,
    TilingConfig,
    YoloSam2Config,
    YoloSam2Detector,
    load_checkpoint,
)
from hfor.runtime import detect_device
from hfor.schema.graph import SCHEMA_VERSION, export_json_schema
from hfor.serving.schemas import (
    BatchInspectResponse,
    HealthResponse,
    InspectResponse,
    ObjectInspectionItem,
    ReadyResponse,
    ServingConfig,
    StageTimingSchema,
)
from hfor.viz import render_canonical_diagnostic_panel, render_scene_overlay


def decode_image_bytes_rgb(raw_bytes: bytes) -> NDArray[np.uint8]:
    """Decode encoded image bytes into an ``(H, W, 3)`` RGB uint8 array in memory."""
    if not raw_bytes:
        msg = "Uploaded image payload is empty."
        raise ValueError(msg)
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        msg = "Failed to decode uploaded bytes as a valid image."
        raise ValueError(msg)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.asarray(rgb, dtype=np.uint8)


def encode_rgb_png_base64(image_rgb: NDArray[np.uint8]) -> str:
    """Encode an ``(H, W, 3)`` RGB uint8 array as base64 PNG strictly in memory."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        msg = "Failed to encode RGB image as PNG."
        raise RuntimeError(msg)
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def build_serving_localizer(
    config: ServingConfig,
    *,
    canvas_size: int,
    tile_scales: tuple[int, ...],
    resolved_device: str,
) -> HierarchicalLocalizer:
    """Construct a ``HierarchicalLocalizer`` matching the configured serving backend."""
    loc_cfg = LocalizationPipelineConfig(
        canonicalize=CanonicalizeConfig(canvas_size=canvas_size),
        tiling=TilingConfig(scales=tile_scales),
    )
    detector: RegionDetector
    if config.backend == LocalizationBackend.NEURAL_FPN:
        fpn_path = config.fpn_weights
        if fpn_path is None:
            candidate = config.model_dir.parent / "fpn_localizer.pt"
            if candidate.is_file():
                fpn_path = candidate
        if fpn_path is None or not fpn_path.is_file():
            msg = f"NEURAL_FPN serving backend requires valid fpn_weights (checked {fpn_path!r})."
            raise FileNotFoundError(msg)
        model, fpn_cfg = load_checkpoint(fpn_path, device=resolved_device)
        detector = NeuralFpnDetector(
            model=model,
            config=NeuralFpnConfig(
                input_size=fpn_cfg.input_size,
                base_channels=fpn_cfg.base_channels,
                device=resolved_device,
            ),
        )
    elif config.backend == LocalizationBackend.GDINO_SAM2:
        gdino_kwargs: dict[str, Any] = {
            "model_dir": config.model_cache_dir,
            "local_files_only": config.local_files_only,
            "device": resolved_device,
        }
        if config.parent_prompts is not None:
            gdino_kwargs["parent_prompts"] = config.parent_prompts
        if config.child_prompts is not None:
            gdino_kwargs["child_prompts"] = config.child_prompts
        detector = GroundingDinoSam2Detector(
            config=GroundingDinoSam2Config.model_validate(gdino_kwargs)
        )
    elif config.backend == LocalizationBackend.YOLO_SAM2:
        detector = YoloSam2Detector(
            config=YoloSam2Config(
                yolo_weights=config.yolo_weights or (config.model_cache_dir / "yolo11n-seg.pt"),
                sam2_weights=config.sam_weights,
                local_files_only=config.local_files_only,
                device=resolved_device,
            )
        )
    else:
        msg = (
            f"Backend {config.backend.value!r} requires ground-truth graphs and is not supported "
            "for live HTTP serving."
        )
        raise ValueError(msg)
    return HierarchicalLocalizer(detector, config=loc_cfg)


class InspectionRuntime:
    """Thread-safe container wrapping a loaded ``Pass2AnomalyPipeline`` and localizer."""

    def __init__(
        self,
        *,
        pipeline: Pass2AnomalyPipeline | None = None,
        localizer: HierarchicalLocalizer | None = None,
        device: str = "cpu",
    ) -> None:
        self.pipeline = pipeline
        self.localizer = localizer
        self.device = device
        self.lock = threading.Lock()
        self.ready: bool = pipeline is not None and localizer is not None
        self.error: str = ""

    def inspect_rgb(
        self,
        image_rgb: NDArray[np.uint8],
        *,
        source_image_id: str,
        include_overlay: bool = False,
        include_panel: bool = False,
        inline_vectors: bool = False,
    ) -> InspectResponse:
        """Run thread-safe Pass 2 inspection over an RGB image strictly in memory."""
        if not self.ready or self.pipeline is None or self.localizer is None:
            msg = "Inspection runtime is not ready."
            raise RuntimeError(msg)

        t0 = time.perf_counter()
        with self.lock:
            localized_list, fused_list = self.pipeline.inspect_scene(
                image_rgb,
                self.localizer,
                source_image_id=source_image_id,
                inline_vectors=inline_vectors,
            )
            overlay_b64: str | None = None
            panel_b64: str | None = None
            if include_overlay and fused_list:
                overlay_rgb = render_scene_overlay(
                    image_rgb,
                    fused_list,
                    parent_masks=[loc.parent_mask for loc in localized_list],
                )
                overlay_b64 = encode_rgb_png_base64(overlay_rgb)
            if include_panel and fused_list:
                panel_rgb = render_canonical_diagnostic_panel(localized_list[0], fused_list[0])
                panel_b64 = encode_rgb_png_base64(panel_rgb)
        total_ms = (time.perf_counter() - t0) * 1000.0

        items: list[ObjectInspectionItem] = []
        for res in fused_list:
            t_st = res.timing_ms
            items.append(
                ObjectInspectionItem(
                    graph=res.graph,
                    is_anomalous=res.is_anomalous,
                    primary_anomaly_type=res.primary_anomaly_type,
                    max_fused_score=res.max_fused_score,
                    max_memory_score=res.max_memory_score,
                    max_jepa_score=res.max_jepa_score,
                    max_structural_score=res.max_structural_score,
                    localized_defect_bboxes=res.localized_defect_bboxes,
                    anomalous_tile_bboxes=res.anomalous_tile_bboxes,
                    timing_ms=StageTimingSchema(
                        embedding_ms=t_st.embedding_ms,
                        memory_bank_ms=t_st.memory_bank_ms,
                        jepa_ms=t_st.jepa_ms,
                        structural_ms=t_st.structural_ms,
                        fusion_ms=t_st.fusion_ms,
                    ),
                )
            )

        return InspectResponse(
            source_image_id=source_image_id,
            bundle_id=self.pipeline.bundle_id,
            object_count=len(items),
            anomalous_count=sum(1 for item in items if item.is_anomalous),
            total_latency_ms=total_ms,
            objects=tuple(items),
            overlay_png_base64=overlay_b64,
            panel_png_base64=panel_b64,
        )


def create_app(
    config: ServingConfig | None = None,
    *,
    pipeline: Pass2AnomalyPipeline | None = None,
    localizer: HierarchicalLocalizer | None = None,
    device: str | None = None,
) -> FastAPI:
    """Create a configured stateless FastAPI app for Pass 2 inspection."""
    max_upload = config.max_upload_bytes if config is not None else 20 * 1024 * 1024
    max_batch = config.max_batch_size if config is not None else 16
    resolved_dev = device or (
        config.device
        if config is not None and config.device != "auto"
        else detect_device(prefer_cuda=True).selected_device
    )
    runtime = InspectionRuntime(pipeline=pipeline, localizer=localizer, device=resolved_dev)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not runtime.ready and config is not None:
            try:
                loaded_pipe = Pass2AnomalyPipeline.load(
                    config.model_dir,
                    device=resolved_dev,
                    verify_checksums=config.verify_checksums,
                    onnx_dir=config.onnx_dir,
                )
                loaded_loc = build_serving_localizer(
                    config,
                    canvas_size=loaded_pipe.canvas_size,
                    tile_scales=loaded_pipe.tile_scales,
                    resolved_device=resolved_dev,
                )
                runtime.pipeline = loaded_pipe
                runtime.localizer = loaded_loc
                runtime.ready = True
                runtime.error = ""
            except Exception as exc:
                runtime.ready = False
                runtime.error = str(exc)
        yield

    api = FastAPI(
        title="HFOR Pass 2 Inspection API",
        version=__version__,
        lifespan=lifespan,
    )
    api.state.runtime = runtime

    @api.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            schema_version=SCHEMA_VERSION,
            device=runtime.device,
            bundle_id=runtime.pipeline.bundle_id if runtime.pipeline is not None else None,
            checksums_verified=(
                runtime.pipeline.checksums_verified if runtime.pipeline is not None else False
            ),
            ready=runtime.ready,
        )

    @api.get("/ready", response_model=ReadyResponse)
    async def ready() -> JSONResponse:
        payload = ReadyResponse(
            ready=runtime.ready,
            bundle_id=runtime.pipeline.bundle_id if runtime.pipeline is not None else None,
            checksums_verified=(
                runtime.pipeline.checksums_verified if runtime.pipeline is not None else False
            ),
            detail=runtime.error if not runtime.ready else "ready",
        )
        return JSONResponse(
            status_code=200 if runtime.ready else 503,
            content=payload.model_dump(mode="json"),
        )

    @api.get("/schema")
    async def schema() -> dict[str, Any]:
        return export_json_schema()

    @api.post("/inspect", response_model=InspectResponse)
    async def inspect_single(
        file: Annotated[UploadFile, File(...)],
        include_overlay: Annotated[bool, Form()] = False,
        include_panel: Annotated[bool, Form()] = False,
        inline_vectors: Annotated[bool, Form()] = False,
        source_image_id: Annotated[str | None, Form()] = None,
    ) -> InspectResponse:
        if not runtime.ready:
            raise HTTPException(
                status_code=503,
                detail=f"Service not ready: {runtime.error or 'pipeline not loaded'}",
            )
        raw = await file.read(max_upload + 1)
        if len(raw) > max_upload:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds max_upload_bytes ({max_upload}).",
            )
        try:
            rgb = decode_image_bytes_rgb(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        img_id = (
            source_image_id
            if source_image_id
            else (Path(file.filename).stem if file.filename else "upload")
        )
        return await run_in_threadpool(
            runtime.inspect_rgb,
            rgb,
            source_image_id=img_id,
            include_overlay=include_overlay,
            include_panel=include_panel,
            inline_vectors=inline_vectors,
        )

    @api.post("/inspect/batch", response_model=BatchInspectResponse)
    async def inspect_batch(
        files: Annotated[list[UploadFile], File(...)],
        include_overlay: Annotated[bool, Form()] = False,
        include_panel: Annotated[bool, Form()] = False,
        inline_vectors: Annotated[bool, Form()] = False,
    ) -> BatchInspectResponse:
        if not runtime.ready:
            raise HTTPException(
                status_code=503,
                detail=f"Service not ready: {runtime.error or 'pipeline not loaded'}",
            )
        if not files:
            raise HTTPException(status_code=400, detail="Batch must contain at least one file.")
        if len(files) > max_batch:
            raise HTTPException(
                status_code=413,
                detail=f"Batch size {len(files)} exceeds max_batch_size ({max_batch}).",
            )

        t0 = time.perf_counter()
        results: list[InspectResponse] = []
        for idx, upload in enumerate(files):
            raw = await upload.read(max_upload + 1)
            if len(raw) > max_upload:
                raise HTTPException(
                    status_code=413,
                    detail=f"File at index {idx} exceeds max_upload_bytes ({max_upload}).",
                )
            try:
                rgb = decode_image_bytes_rgb(raw)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid image at index {idx}: {exc}",
                ) from exc
            img_id = Path(upload.filename).stem if upload.filename else f"upload_{idx}"
            resp = await run_in_threadpool(
                runtime.inspect_rgb,
                rgb,
                source_image_id=img_id,
                include_overlay=include_overlay,
                include_panel=include_panel,
                inline_vectors=inline_vectors,
            )
            results.append(resp)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return BatchInspectResponse(
            batch_size=len(results),
            total_latency_ms=total_ms,
            results=tuple(results),
        )

    return api
