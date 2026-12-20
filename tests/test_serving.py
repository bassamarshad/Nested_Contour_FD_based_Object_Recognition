"""Offline CPU tests for stateless FastAPI HTTP API and BatchInspectionWorker."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from hfor.anomaly import Pass2AnomalyPipeline
from hfor.datasets import AssemblyType, GeneratedSample, RenderConfig, generate_sample
from hfor.embeddings import EmbeddingConfig
from hfor.jepa import JepaTrainConfig
from hfor.localization import (
    CanonicalizeConfig,
    HierarchicalLocalizer,
    LocalizationPipelineConfig,
    OracleMaskDetector,
    TilingConfig,
)
from hfor.schema.graph import HierarchyGraph
from hfor.serving import BatchInspectionWorker, ServingConfig, create_app


def _make_png_bytes(rgb: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _fixture_pipeline_and_localizer() -> tuple[
    GeneratedSample, Pass2AnomalyPipeline, HierarchicalLocalizer
]:
    sample = generate_sample(
        AssemblyType.OCTAGONAL_SIGN,
        seed=9,
        sample_id="srv_sample",
        render_config=RenderConfig.nominal_textured(image_size=256),
    )
    det = OracleMaskDetector.from_graph(sample.record.expected_graph)
    loc_cfg = LocalizationPipelineConfig(
        canonicalize=CanonicalizeConfig(canvas_size=128),
        tiling=TilingConfig(scales=(32, 64)),
    )
    localizer = HierarchicalLocalizer(det, config=loc_cfg)
    loc = localizer.localize_single(sample.image, source_image_id=sample.record.sample_id)
    pipe, _ = Pass2AnomalyPipeline.fit_from_localized(
        [loc],
        embedding_config=EmbeddingConfig(),
        jepa_train_config=JepaTrainConfig(epochs=5, device="cpu"),
    )
    return sample, pipe, localizer


def test_fastapi_endpoints_health_ready_schema_and_inspect() -> None:
    sample, pipe, localizer = _fixture_pipeline_and_localizer()
    api = create_app(
        ServingConfig(model_dir=Path("/models/unused"), max_batch_size=2, max_upload_bytes=200_000),
        pipeline=pipe,
        localizer=localizer,
        device="cpu",
    )
    client = TestClient(api)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True
    assert health.json()["schema_version"] == "1.0.0"

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True

    schema = client.get("/schema")
    assert schema.status_code == 200
    assert "properties" in schema.json()

    png_bytes = _make_png_bytes(sample.image)
    resp = client.post(
        "/inspect",
        files={"file": ("oct.png", png_bytes, "image/png")},
        data={"include_overlay": "true", "include_panel": "true", "source_image_id": "oct_1"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["source_image_id"] == "oct_1"
    assert payload["object_count"] == 1
    HierarchyGraph.model_validate(payload["objects"][0]["graph"])
    assert payload["overlay_png_base64"] is not None
    assert payload["panel_png_base64"] is not None
    decoded_ov = base64.b64decode(payload["overlay_png_base64"])
    assert decoded_ov.startswith(b"\x89PNG")

    bad_resp = client.post(
        "/inspect",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
    )
    assert bad_resp.status_code == 400

    batch_ok = client.post(
        "/inspect/batch",
        files=[
            ("files", ("a.png", png_bytes, "image/png")),
            ("files", ("b.png", png_bytes, "image/png")),
        ],
    )
    assert batch_ok.status_code == 200
    assert batch_ok.json()["batch_size"] == 2

    batch_too_big = client.post(
        "/inspect/batch",
        files=[
            ("files", ("a.png", png_bytes, "image/png")),
            ("files", ("b.png", png_bytes, "image/png")),
            ("files", ("c.png", png_bytes, "image/png")),
        ],
    )
    assert batch_too_big.status_code == 413


def test_fastapi_unready_returns_503() -> None:
    api = create_app(pipeline=None, localizer=None, device="cpu")
    client = TestClient(api)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    assert (
        client.post(
            "/inspect",
            files={"file": ("a.png", b"123", "image/png")},
        ).status_code
        == 503
    )


def test_batch_inspection_worker_once_and_idempotent(tmp_path: Path) -> None:
    sample, pipe, localizer = _fixture_pipeline_and_localizer()
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    img_path = in_dir / "item_001.png"
    img_path.write_bytes(_make_png_bytes(sample.image))

    worker = BatchInspectionWorker(
        pipe,
        localizer,
        input_dir=in_dir,
        output_dir=out_dir,
        save_overlays=True,
        save_panels=True,
    )
    report1 = worker.run_once()
    assert report1.processed_count == 1
    assert report1.skipped_count == 0
    assert report1.error_count == 0
    assert (out_dir / "item_001.summary.json").is_file()
    assert (out_dir / "item_001.graph.json").is_file()
    assert (out_dir / "item_001.overlay.png").is_file()
    assert (out_dir / "item_001.panel.png").is_file()
    assert (out_dir / "batch_report.json").is_file()

    g = HierarchyGraph.model_validate(
        json.loads((out_dir / "item_001.graph.json").read_text(encoding="utf-8"))
    )
    assert g.schema_version == "1.0.0"

    report2 = worker.run_once()
    assert report2.processed_count == 0
    assert report2.skipped_count == 1
    assert report2.error_count == 0
