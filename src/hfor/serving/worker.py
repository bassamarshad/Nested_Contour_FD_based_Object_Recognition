"""Idempotent read-only-input batch directory inspection worker for Pass 2."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Collection
from pathlib import Path

import cv2

from hfor.anomaly.pipeline import Pass2AnomalyPipeline
from hfor.datasets import load_image_file
from hfor.localization import HierarchicalLocalizer
from hfor.serving.schemas import (
    BatchWorkerReport,
    InspectResponse,
    ObjectInspectionItem,
    StageTimingSchema,
)
from hfor.viz import render_canonical_diagnostic_panel, render_scene_overlay

DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_png_rgb(path: Path, image_rgb: object) -> None:
    import numpy as np

    arr = np.asarray(image_rgb, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        msg = f"Failed to encode PNG for {path}"
        raise RuntimeError(msg)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_bytes(encoded.tobytes())
    os.replace(tmp_path, path)


class BatchInspectionWorker:
    """Polls a read-only input directory and atomically emits Pass 2 inspection outputs."""

    def __init__(
        self,
        pipeline: Pass2AnomalyPipeline,
        localizer: HierarchicalLocalizer,
        *,
        input_dir: Path,
        output_dir: Path,
        save_overlays: bool = False,
        save_panels: bool = False,
        inline_vectors: bool = False,
        extensions: Collection[str] = DEFAULT_IMAGE_EXTENSIONS,
    ) -> None:
        self.pipeline = pipeline
        self.localizer = localizer
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.save_overlays = save_overlays
        self.save_panels = save_panels
        self.inline_vectors = inline_vectors
        self.extensions = {ext.lower() for ext in extensions}
        self._state_path = self.output_dir / ".worker_state.json"

    def _load_state(self) -> dict[str, list[int]]:
        if not self._state_path.is_file():
            return {}
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}
        result: dict[str, list[int]] = {}
        for key, val in raw.items():
            if isinstance(key, str) and isinstance(val, list) and len(val) == 2:
                result[key] = [int(val[0]), int(val[1])]
        return result

    def _save_state(self, state: dict[str, list[int]]) -> None:
        _atomic_write_text(self._state_path, json.dumps(state, indent=2, sort_keys=True) + "\n")

    def run_once(self) -> BatchWorkerReport:
        """Process all new or modified images in ``input_dir`` once."""
        if not self.input_dir.is_dir():
            msg = f"Worker input directory does not exist: {self.input_dir}"
            raise FileNotFoundError(msg)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        state = self._load_state()

        candidates = sorted(
            p
            for p in self.input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.extensions
        )

        processed_files: list[str] = []
        failed_files: list[str] = []
        skipped_count = 0
        anomalous_images = 0
        total_objects = 0

        for img_path in candidates:
            stat = img_path.stat()
            sig = [int(stat.st_size), int(stat.st_mtime_ns)]
            summary_path = self.output_dir / f"{img_path.stem}.summary.json"
            if state.get(img_path.name) == sig and summary_path.is_file():
                skipped_count += 1
                continue

            try:
                t0 = time.perf_counter()
                rgb = load_image_file(img_path, mode="rgb")
                localized_list, fused_list = self.pipeline.inspect_scene(
                    rgb,
                    self.localizer,
                    source_image_id=img_path.stem,
                    inline_vectors=self.inline_vectors,
                )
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

                response = InspectResponse(
                    source_image_id=img_path.stem,
                    bundle_id=self.pipeline.bundle_id,
                    object_count=len(items),
                    anomalous_count=sum(1 for item in items if item.is_anomalous),
                    total_latency_ms=total_ms,
                    objects=tuple(items),
                )
                _atomic_write_text(summary_path, response.model_dump_json(indent=2) + "\n")

                graph_path = self.output_dir / f"{img_path.stem}.graph.json"
                if len(items) == 1:
                    _atomic_write_text(graph_path, items[0].graph.model_dump_json(indent=2) + "\n")
                else:
                    graph_payload = [item.graph.model_dump(mode="json") for item in items]
                    _atomic_write_text(graph_path, json.dumps(graph_payload, indent=2) + "\n")

                if self.save_overlays and fused_list:
                    ov = render_scene_overlay(
                        rgb,
                        fused_list,
                        parent_masks=[loc.parent_mask for loc in localized_list],
                    )
                    _atomic_write_png_rgb(self.output_dir / f"{img_path.stem}.overlay.png", ov)
                if self.save_panels and fused_list:
                    pnl = render_canonical_diagnostic_panel(localized_list[0], fused_list[0])
                    _atomic_write_png_rgb(self.output_dir / f"{img_path.stem}.panel.png", pnl)

                state[img_path.name] = sig
                processed_files.append(img_path.name)
                total_objects += len(items)
                if response.anomalous_count > 0:
                    anomalous_images += 1
            except Exception:
                failed_files.append(img_path.name)

        self._save_state(state)
        report = BatchWorkerReport(
            input_dir=str(self.input_dir),
            output_dir=str(self.output_dir),
            processed_count=len(processed_files),
            skipped_count=skipped_count,
            error_count=len(failed_files),
            anomalous_images=anomalous_images,
            total_objects=total_objects,
            processed_files=tuple(processed_files),
            failed_files=tuple(failed_files),
        )
        _atomic_write_text(
            self.output_dir / "batch_report.json",
            report.model_dump_json(indent=2) + "\n",
        )
        return report

    def watch(
        self,
        *,
        poll_interval_seconds: float = 2.0,
        max_cycles: int | None = None,
    ) -> BatchWorkerReport:
        """Continuously poll ``input_dir`` until interrupted or ``max_cycles`` completes."""
        cycle = 0
        last_report = self.run_once()
        cycle += 1
        while max_cycles is None or cycle < max_cycles:
            time.sleep(max(0.1, poll_interval_seconds))
            last_report = self.run_once()
            cycle += 1
        return last_report
