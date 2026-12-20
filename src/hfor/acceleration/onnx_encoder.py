"""ONNX Runtime dense visual encoder conforming to ``DenseVisualEncoder``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from hfor.acceleration.onnx_export import OnnxExportManifest
from hfor.embeddings.encoders import _l2_normalize_np, _resize_rgb, _validate_rgb_batch
from hfor.embeddings.types import DenseFeatureOutput, EmbeddingBackend


class OnnxDenseVisualEncoder:
    """Drop-in ONNX Runtime implementation of ``DenseVisualEncoder`` for DINOv2."""

    backend: EmbeddingBackend = EmbeddingBackend.DINOV2

    def __init__(
        self,
        onnx_dir: Path,
        *,
        providers: Sequence[str] | None = None,
        batch_size: int = 32,
        manifest: OnnxExportManifest | None = None,
    ) -> None:
        manifest_path = onnx_dir / "dinov2_onnx_manifest.json"
        if manifest is not None:
            self.manifest = manifest
        elif manifest_path.is_file():
            self.manifest = OnnxExportManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        else:
            msg = f"ONNX manifest not found: {manifest_path}"
            raise FileNotFoundError(msg)

        onnx_path = onnx_dir / self.manifest.onnx_filename
        if not onnx_path.is_file():
            msg = f"ONNX model file not found: {onnx_path}"
            raise FileNotFoundError(msg)

        available = ort.get_available_providers()
        if providers is None:
            chosen = ["CPUExecutionProvider"]
        else:
            chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]

        self.providers: tuple[str, ...] = tuple(chosen)
        self.session = ort.InferenceSession(str(onnx_path), providers=chosen)
        self.batch_size = max(1, int(batch_size))
        self.model_name = self.manifest.model_name
        self.layer = self.manifest.layer or "onnx_exported"
        self.patch_size = int(self.manifest.patch_size or 14)
        self.embedding_dim = int(self.manifest.embedding_dim or 384)
        self.input_size = int(self.manifest.input_size or 224)
        self._mean = np.asarray(self.manifest.mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.asarray(self.manifest.std, dtype=np.float32).reshape(1, 3, 1, 1)

    def encode_batch(self, images_rgb: Sequence[NDArray[np.uint8]]) -> DenseFeatureOutput:
        """Encode RGB images into global CLS tokens and ``(B, H_p, W_p, D)`` grids via ORT."""
        _validate_rgb_batch(images_rgb)
        size = self.input_size
        resized = np.stack([_resize_rgb(img, size) for img in images_rgb], axis=0)

        global_chunks: list[NDArray[np.float32]] = []
        grid_chunks: list[NDArray[np.float32]] = []
        for start in range(0, len(resized), self.batch_size):
            chunk_np = resized[start : start + self.batch_size]
            x = np.transpose(chunk_np.astype(np.float32) / 255.0, (0, 3, 1, 2))
            x = (x - self._mean) / self._std
            cls_out, grid_out = self.session.run(None, {"images": np.ascontiguousarray(x)})
            global_chunks.append(np.asarray(cls_out, dtype=np.float32))
            grid_chunks.append(np.asarray(grid_out, dtype=np.float32))

        global_np = np.concatenate(global_chunks, axis=0).astype(np.float32)
        grids_np = np.concatenate(grid_chunks, axis=0).astype(np.float32)
        if self.manifest.normalize_embeddings:
            global_np = _l2_normalize_np(global_np, axis=-1)
            grids_np = _l2_normalize_np(grids_np, axis=-1)

        return DenseFeatureOutput(
            global_tokens=global_np,
            patch_grids=grids_np,
            patch_size=self.patch_size,
            model_name=self.model_name,
            layer=self.layer,
        )
