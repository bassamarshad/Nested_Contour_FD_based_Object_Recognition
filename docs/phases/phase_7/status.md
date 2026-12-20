# Phase 7 Status Report: Production Serving, GPU/ONNX Inference Acceleration & Adaptive Operating-Point Calibration

- **Branch**: `secondpass`
- **Status**: **COMPLETE**
- **Schema Integrity**: `src/hfor/schema/{graph,dataset}.py` (`HierarchyGraph` v1.0.0) **100% unmodified** and wire-compatible with `firstpass`.
- **Docker Hardening**: Non-root `appuser`, `read_only: true`, `/tmp:rw,noexec,nosuid`, `cap_drop: [ALL]`, `no-new-privileges:true`, `/models:ro`, `/data:ro`, `opencv-python-headless` `4.14.0` preserved across CPU and CUDA images.

---

## 1. Implemented Solution

1. **Docker Serving/ONNX Dependencies & Hardened `serve` Topology**
   - [pyproject.toml](../../../pyproject.toml), [Dockerfile](../../../Dockerfile), [docker-compose.yml](../../../docker-compose.yml), [docker-compose.gpu.yml](../../../docker-compose.gpu.yml): Added `fastapi`, `uvicorn`, `python-multipart`, `onnx`, `onnxruntime` (plus `httpx` in `dev`), strict `mypy` overrides for `onnx`/`onnxruntime`, `TORCHINDUCTOR_CACHE_DIR` & `TRITON_CACHE_DIR` routed to `/tmp`, and hardened `serve` service definitions on CPU and RTX 4070 CUDA.

2. **Adaptive Per-Category Operating-Point Calibration**
   - [src/hfor/anomaly/calibration.py](../../../src/hfor/anomaly/calibration.py), [src/hfor/anomaly/types.py](../../../src/hfor/anomaly/types.py), [src/hfor/anomaly/scorer.py](../../../src/hfor/anomaly/scorer.py): Implemented `CategoryOperatingThreshold`, `OperatingCalibrationConfig`, `calibrate_operating_thresholds`, and `FusedScorerConfig.resolve_thresholds(object_class)`.
   - [src/hfor/benchmark/types.py](../../../src/hfor/benchmark/types.py), [src/hfor/benchmark/runner.py](../../../src/hfor/benchmark/runner.py): Added leak-free `_split_golden_for_calibration` (`min_golden_for_calibration = 6`), `--calibrate-thresholds`, `--target-fpr`, and `--mem-trigger` overrides.

3. **SHA-256 Checksummed Model Bundle Integrity**
   - [src/hfor/anomaly/bundle.py](../../../src/hfor/anomaly/bundle.py), [src/hfor/anomaly/pipeline.py](../../../src/hfor/anomaly/pipeline.py): Implemented `BundleIntegrityError`, `compute_bundle_checksums`, `derive_bundle_id`, and fail-closed `verify_pipeline_bundle` (with path-traversal guards and backward-compatible legacy handling when `file_checksums` is empty). `Pass2AnomalyPipeline.save` automatically computes and persists digests; `Pass2AnomalyPipeline.load` verifies them before loading FAISS indices or `weights_only=True` checkpoints.

4. **GPU & CPU Inference Acceleration (`src/hfor/embeddings/`, `src/hfor/acceleration/`)**
   - [src/hfor/embeddings/extractor.py](../../../src/hfor/embeddings/extractor.py), [src/hfor/embeddings/encoders.py](../../../src/hfor/embeddings/encoders.py), [src/hfor/embeddings/types.py](../../../src/hfor/embeddings/types.py): Added `unified_batch_encoding=True` (single-pass `[canonical, *crops, *tiles]` batching), `cuda_precision` (`fp16` / `bf16` / `fp32`), and optional `compile_model=True` with safe eager fallback.
   - [src/hfor/acceleration/onnx_export.py](../../../src/hfor/acceleration/onnx_export.py), [src/hfor/acceleration/onnx_encoder.py](../../../src/hfor/acceleration/onnx_encoder.py), [src/hfor/acceleration/profiler.py](../../../src/hfor/acceleration/profiler.py): Implemented `export_dinov2_onnx` (with static `pos_embed` freezing for opset 17 compatibility), `export_neural_fpn_onnx`, `export_jepa_onnx`, `OnnxDenseVisualEncoder` (drop-in via `Pass2AnomalyPipeline.load(..., onnx_dir=...)`), and `run_acceleration_benchmark`.

5. **Production Serving: Stateless FastAPI HTTP Service & Batch Worker**
   - [src/hfor/serving/schemas.py](../../../src/hfor/serving/schemas.py), [src/hfor/serving/api.py](../../../src/hfor/serving/api.py), [src/hfor/serving/worker.py](../../../src/hfor/serving/worker.py): Implemented `GET /health`, `/ready`, `/schema`, `POST /inspect`, and `POST /inspect/batch` (thread-safe `threading.Lock`, upload byte/batch caps, in-memory base64 PNG overlays), plus idempotent `BatchInspectionWorker` (`--once` / `--watch`, atomic `.tmp -> os.replace` writes).

6. **CLI, Exports, Makefile & Offline Test Suites**
   - [src/hfor/cli.py](../../../src/hfor/cli.py), [src/hfor/__init__.py](../../../src/hfor/__init__.py), [Makefile](../../../Makefile): Added `hfor pipeline verify`, `hfor models export-onnx`, `hfor serve`, `hfor worker`, `hfor benchmark-accel`, calibration/acceleration flags, `serve`/`serve-gpu`/`benchmark-accel`/`benchmark-accel-gpu` targets, and hardened `verify-hardened` / `verify-hardened-gpu` checks.
   - Added [tests/test_calibration.py](../../../tests/test_calibration.py), [tests/test_bundle_integrity.py](../../../tests/test_bundle_integrity.py), [tests/test_acceleration.py](../../../tests/test_acceleration.py), and [tests/test_serving.py](../../../tests/test_serving.py).

---

## 2. Execution Nuances & Deviations

1. **DINOv2 `dynamic_img_size=True` vs. ONNX TorchScript Exporter**: Exporting `timm` DINOv2 directly failed on `aten::_upsample_bicubic2d_aa`. Added `_freeze_dinov2_pos_embed` in `src/hfor/acceleration/onnx_export.py` to pre-resample `pos_embed` once to `(grid_dim, grid_dim)` and set `patch_embed.flatten = True` + `output_fmt = Format.NCHW` (`from timm.layers.format import Format`), achieving `min_cos = 0.9999998` parity.
2. **`torch.compile` Ordering in `TimmDinov2Encoder.__init__`**: On RTX 4070 CUDA, calling `torch.compile(self.model)` before `timm.data.resolve_model_data_config(self.model)` triggered `TypeError: VisionTransformer does not support len()` inside `assert model`. Moved `torch.compile` to the end of `__init__` and unwrapped `_orig_mod` in `_resolve_intermediate_indices`, after which `torch.compile` activated cleanly on CUDA.
3. **`render_scene_overlay` Call Signature in Serving**: Corrected `api.py` and `worker.py` to pass `(image_rgb, fused_list, parent_masks=[...])` matching `src/hfor/viz/overlay.py`.
4. **Hardened Runtime HTTP Check**: Used stdlib `urllib.request` + in-container `uvicorn.Server` in `Makefile`'s `verify-hardened` / `verify-hardened-gpu` so `httpx` remains strictly a `dev`-only dependency.
5. **Localizer / Serving Build Check**: Committed `8e1d8af` after WSL2 CPU pass, synced `encoders.py` fix to `gpu-host`, and re-verified `make lint` + `tests/test_acceleration.py` locally.

---

## 3. Dead Ends (Do Not Repeat)

- **Calling `timm.data.resolve_model_data_config(compiled_model)`**: Fails on `OptimizedModule` (`__len__`). Always read model metadata/data config before `torch.compile`.
- **Exporting `timm` DINOv2 to ONNX with `dynamic_img_size=True`**: Triggers unsupported `aten::_upsample_bicubic2d_aa` in TorchScript opset 17. Always freeze `pos_embed` and switch `patch_embed` to flattened `NCHW` for the target export resolution.
- **Importing `Format` from `timm.layers` under `mypy --strict`**: Not explicitly re-exported; import from `timm.layers.format`.

---

## 4. Verification Evidence

### A. Static Analysis, Test Suites & Hardened Runtime Gates

| Host | Command | Result |
| :--- | :--- | :--- |
| **WSL2 CPU** | `make lint && make test` | `ruff check` & `format` clean, `mypy --strict`: **0 issues in 71 files**, **`75 passed, 2 skipped (CUDA)`**, **`88%` coverage** (`406.33s`) |
| **WSL2 CPU** | `make build-app && make health && make verify-hardened` | **PASS** (incl. `hfor pipeline verify`, `hfor worker --once`, live hardened FastAPI `/health` + `/ready`, industrial `/data:ro` ingest + benchmark) |
| **WSL2 CPU** | `make lint && pytest tests/test_acceleration.py -v` *(post `encoders.py` fix)* | **PASS** (`mypy --strict`: 0 issues in 71 files, **`4 passed in 12.11s`**) |
| **Remote Pop!_OS RTX 4070 CUDA** | `make build-gpu && make check-gpu && make verify-hardened-gpu` | **PASS** — **`77 passed, 0 skipped, 0 failed`**, **`88%` coverage** (`303.16s`), `torch 2.14.1+cu126`, `opencv 4.14.0`, `NVIDIA GeForce RTX 4070 Laptop GPU` |

### B. RTX 4070 Inference Acceleration Benchmark (`vit_small_patch14_dinov2.lvd142m`, `feature_layers=(-4,-1)`, `input_size=224`, `warmup=3`, `iters=10`)

| Label | Backend | Mean ms | p50 ms | p95 ms | FPS | Peak VRAM (MB) | Max Diff | Min Cos | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytorch_eager_3call_fp32` | `cuda:0` | `149.42` | `149.96` | `154.87` | `6.69` | `255.2` | ref | ref | `1.00×` |
| `pytorch_unified_fp32` | `cuda:0` | `143.54` | `143.40` | `146.59` | `6.97` | `274.9` | `3.80e-7` | `1.000000` | `1.04×` |
| `pytorch_unified_fp16` | `cuda:0` | `68.83` | `68.30` | `71.41` | `14.53` | `378.5` | `3.80e-4` | `0.999998` | **`2.17×`** |
| `pytorch_unified_bf16` | `cuda:0` | `67.14` | `66.97` | `69.67` | `14.89` | `463.5` | `2.07e-3` | `0.999919` | **`2.23×`** |
| **`pytorch_unified_compile`** | `cuda:0` | **`66.50`** | **`66.04`** | **`68.12`** | **`15.04`** | `549.1` | `3.80e-4` | `0.999998` | **`2.25×`** |
| `onnx_runtime_cpu_unified` | `onnxruntime:cpu` | `989.74` | `979.05` | `1063.87` | `1.01` | — | `1.38e-4` | **`1.000000`** | portable CPU |

### C. Real-World MVTec-AD Adaptive Calibration Validation (RTX 4070 CUDA, Leak-Free `24` Golden / `20` Nominal Val / `24` Anom, `dinov2 (-4,-1) @ 224`)

| Run | Mode / Threshold | TPR | FPR | F1 | Img AUROC | Px AUROC | Px AUPRO | Dice | IoU | Mean ms | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `metal_nut` (`full_frame`) | fixed `1.25` | `0.0%` | `0.0%` | `0.0%` | **`1.0000`** | **`0.9838`** | **`0.9420`** | `0.4274` | `0.2948` | `78.2` | `230.6 MB` |
| `metal_nut` (`full_frame`) | `--calibrate-thresholds` (`cal=6`) | **`45.8%`** | `0.0%` | **`62.9%`** | `0.9958` | `0.9819` | `0.9364` | **`0.4506`** | **`0.3111`** | **`72.4`** | `230.6 MB` |
| **`metal_nut` (`full_frame`)** | `--mem-trigger 0.90` | **`87.5%`** | **`0.0%`** | **`93.3%`** | **`1.0000`** | **`0.9838`** | **`0.9420`** | `0.4274` | `0.2948` | — | `230.6 MB` |
| `bottle` (`foreground_otsu`) | `--calibrate-thresholds` (`cal=6`) | **`100.0%`** | `10.0%` | **`96.0%`** | **`1.0000`** | **`0.9591`** | **`0.8303`** | **`0.5228`** | **`0.3564`** | `73.0` | `230.6 MB` |
| `tile` (`full_frame`) | `--calibrate-thresholds` (`cal=6`) | **`100.0%`** | `15.0%` | **`94.1%`** | **`1.0000`** | **`0.9195`** | `0.7129` | **`0.1993`** | **`0.1283`** | **`71.5`** | `230.6 MB` |

Score probe on `metal_nut` (`18` fit / `6` golden cal / `20` nom val / `24` anom): `cal max=0.963` (`[0.664..0.963]`), `val max=0.898` (`med=0.779`), `anom min=0.862, med=1.017, max=1.125` — explaining why fixed `1.25` missed all defects and how a small 6-sample golden holdout lifts TPR while keeping `0.0%` FPR.

Temporary directories (`/tmp/hfor_industrial_raw`, `/tmp/hfor_ind_*`, `/tmp/hfor_p7_cal_reports`, `/tmp/hfor_accel_gpu`) were removed cleanly from `gpu-host`; `/tmp/hfor_models` retains cached pretrained weights.

---

## 5. Next Phase Handoff (Phase 8 / Release Wrap-Up)

- **Immediate Entry Point**: Execute Roadmap **Proposal 4 (Release & Cross-Pass Wrap-Up)** — orphan-branch invariant audit, annotated release tags (`v0.1.0-firstpass`, `v0.2.0-secondpass`), and comprehensive top-level `README.md` comparing Pass 1 vs. Pass 2 — OR **Multi-Part Industrial Validation** (`VisA pcb1–4` / MVTec-AD `cable` & `transistor` using `gdino_sam2` + `dinov2`).
- **Key Files to Read**:
  1. [src/hfor/serving/api.py](../../../src/hfor/serving/api.py)
  2. [src/hfor/serving/worker.py](../../../src/hfor/serving/worker.py)
  3. [src/hfor/acceleration/onnx_export.py](../../../src/hfor/acceleration/onnx_export.py)
  4. [src/hfor/anomaly/calibration.py](../../../src/hfor/anomaly/calibration.py)
  5. [src/hfor/anomaly/bundle.py](../../../src/hfor/anomaly/bundle.py)
- **Known Tech Debt / Open Questions**:
  1. **Calibration Margin on Small Holdouts**: With `cal=6`, a single slightly high golden outlier (`0.963`) pulls `q95 * 1.08` above median anomalies on `metal_nut`. Using LOO scoring across all `golden` samples (instead of carving `25%` out of a 24-shot bank) or conformal prediction would improve both memory-bank coverage and threshold sharpness.
  2. **Legacy TorchScript ONNX Export Deprecation Warning**: PyTorch 2.14 warns `dynamo=False` is deprecated; revisit `dynamo=True` once `torch.export` supports dynamic `timm` VisionTransformer cleanly.
  3. **Industrial Semantic Defect Type Attribution**: Carried forward from Phase 6 — root-only categories emit `APPEARANCE_DEFECT` even for structural defect names (`crack`, `bent`, `broken_large`).
