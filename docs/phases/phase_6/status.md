# Phase 6 Status Report: Real-World Industrial Dataset Ingestion, Pixel-Level Mask Evaluation & Pretrained Localizer Validation

- **Branch**: `secondpass`
- **Status**: **COMPLETE**
- **Schema Integrity**: `src/hfor/schema/{graph,dataset}.py` (`HierarchyGraph` v1.0.0) **100% unmodified** and wire-compatible with `firstpass`.
- **Dependency Integrity**: **Zero new third-party dependencies** added (pure NumPy + OpenCV metrics; zero `scikit-learn`/`scipy`).

---

## 1. Implemented Solution

1. **Real-World Industrial Dataset Adapters & Read-Only Defect Mask Loader**
   - [src/hfor/datasets/industrial.py](../../../src/hfor/datasets/industrial.py): Implemented `IndustrialMaskMode` (`FULL_FRAME`, `FOREGROUND_OTSU`, `LOCALIZER`), `IndustrialIngestConfig`, `ingest_mvtec_ad`, `ingest_visa` (both `split_csv/1cls.csv` and `Data/Images/{Normal,Anomaly}` folder layouts), and `ingest_custom_folder` (flat single-class and multi-class layouts). Reuses `build_hierarchy_graph` and `mask_to_contour_and_pose` to emit validated `HierarchyGraph` v1.0.0 graphs, saves binary pixel defect masks (`0`/`255` `uint8`) under `<dataset_dir>/masks/<sample_id>.png` linked solely via `expected_graph.metadata["gt_mask_relpath"]`, and extracts connected-component `BoundingBox`es into `SampleRecord.anomaly_regions`.
   - [src/hfor/datasets/loader.py](../../../src/hfor/datasets/loader.py): Added `load_sample_defect_mask(dataset_dir, record)`, `DatasetSummary.mask_count`, and read-only mask existence + `(H, W)` validation inside `summarize_dataset(..., verify_files=True)`.
   - [src/hfor/datasets/__init__.py](../../../src/hfor/datasets/__init__.py): Exported all new industrial ingestion and mask-loading symbols.

2. **Root-Only Industrial Category Support in JEPA & Unified Pipeline**
   - [src/hfor/jepa/types.py](../../../src/hfor/jepa/types.py): Added `JepaTrainConfig.allow_empty_targets: bool = False` (preserving default `ValueError` contract) and relaxed `JepaTrainMetrics.{epochs,target_count}` to `ge=0`.
   - [src/hfor/jepa/predictor.py](../../../src/hfor/jepa/predictor.py): When `all_examples` is empty and `allow_empty_targets=True`, returns a valid, save/load-compatible (`weights_only=True`) no-op `JepaPredictorRunner` (`target_count=0`, `calibrations={}`).
   - [src/hfor/anomaly/pipeline.py](../../../src/hfor/anomaly/pipeline.py): Automatically enables `allow_empty_targets=True` in `Pass2AnomalyPipeline.fit_from_localized` when training bundles contain zero non-root child nodes so root-only textures/objects fit, persist, reload under `/models:ro`, and score via dense sub-patch/tile `FaissNominalMemoryBank` ($S_{\text{mem}}$).

3. **Pure-NumPy/OpenCV Metrics & Leak-Free `BenchmarkMode.DATASET`**
   - [src/hfor/benchmark/metrics.py](../../../src/hfor/benchmark/metrics.py): Implemented `compute_roc_auc` (exact tie-aware trapezoidal AUC using `np.trapezoid`), vectorized `compute_pixel_aupro` (`@FPR<=0.30` with foreground quantiles, step-above-background sentinel, and exact sorted `(fpr, pro)` segment integration), and `compute_mask_dice_iou`.
   - [src/hfor/benchmark/types.py](../../../src/hfor/benchmark/types.py): Added `CategoryBenchmarkMetrics`, backward-compatible optional fields on `SplitBenchmarkResult` (`image_auroc`, `pixel_auroc`, `pixel_aupro`, `mask_dice`, `mask_iou`, `mask_sample_count`, `per_category`), and `BenchmarkConfig` (`category`, `save_overlays_dir`, `parent_prompts`, `child_prompts`).
   - [src/hfor/benchmark/runner.py](../../../src/hfor/benchmark/runner.py): Fixed `BenchmarkMode.DATASET` data leakage (skips redundant synthetic fitting, fits strictly on `split == "golden"`, evaluates strictly on held-out `nominal_val + anomaly_test`). Uses `max(max_fused_score, max_memory_score)` for root-only image-level AUROC ranking, wires pixel mask loading + overlay/panel saving, and updates Markdown formatters for both single and comparative reports.

4. **Pretrained `gdino_sam2` / `yolo_sam2` Hardening & Weight Caching**
   - [src/hfor/localization/gdino_sam2.py](../../../src/hfor/localization/gdino_sam2.py): Added `inspect.signature`-aware dispatch for `transformers 4.x` (`box_threshold`, 3-arg `post_process_masks`) vs. `transformers 5.x` (`threshold`, 2-arg SAM 2 `post_process_masks`), tensor shape normalization + `INTER_NEAREST` resizing fallback, and `cache_gdino_sam2_weights`.
   - [src/hfor/localization/yolo_sam2.py](../../../src/hfor/localization/yolo_sam2.py): Upgraded mask decoding to prefer exact `masks.xy` polygon rasterization with `cv2.INTER_NEAREST` fallback resizing (avoiding letterbox padding distortion) and added `cache_yolo_weights`.

5. **CLI, Public Exports, Makefile & Offline Test Suite**
   - [src/hfor/cli.py](../../../src/hfor/cli.py), [src/hfor/__init__.py](../../../src/hfor/__init__.py), [Makefile](../../../Makefile): Added `hfor dataset ingest-{mvtec,visa,folder}`, `hfor models cache-{gdino-sam2,yolo}`, prompt/weights/category/overlay flags across `localize`, `pipeline build`, `inspect`, and `benchmark`, GPU Makefile targets (`cache-gdino-sam2-gpu`, `cache-yolo-gpu`, `benchmark-industrial-gpu`), and extended `verify-hardened` / `verify-hardened-gpu` with an offline industrial folder ingest + `/data:ro` mask-verified `dataset inspect` + `benchmark --mode dataset` smoke check.
   - Added [tests/test_industrial_datasets.py](../../../tests/test_industrial_datasets.py) and expanded [tests/test_jepa.py](../../../tests/test_jepa.py), [tests/test_localization.py](../../../tests/test_localization.py), and [tests/test_benchmark.py](../../../tests/test_benchmark.py).

---

## 2. Execution Nuances & Deviations

1. **Hugging Face Per-Category MVTec-AD Mirror**: Official `mydrive.ch` tarball URLs returned HTTP `404` on the remote GPU host; switched to `huggingface_hub.snapshot_download(repo_id="foersben/mvtec-ad", allow_patterns=["bottle/**", "tile/**", "metal_nut/**"])` inside the Docker `dev` container into `/tmp/hfor_industrial_raw` (1,220 files, 2m10s, zero repo pollution).
2. **`compute_pixel_aupro` Exact Step-Function Handling**: Initial quantile-only thresholding skipped `FPR=0` on binary/step heatmaps (`perfect_map` returned `0.15`), and `np.maximum.at` collapsed `(1.0, 0.0)` and `(1.0, 1.0)` on `inverted_map`. Fixed by sampling foreground quantiles + `np.nextafter(max_bg, inf)` and integrating exact sorted `(fpr, pro)` segments up to `max_fpr`.
3. **Minor Strict Typing & CLI Fixes**:
   - Imported `RegionDetector` from `hfor.localization.base` (not `types`), removed duplicate `peak_vram_mb` annotation in `jepa/predictor.py`, and converted `inspect.signature(...).parameters` (`MappingProxyType`) via `dict(...)` in `gdino_sam2.py`.
   - `hfor pipeline build` uses `--pretrained` (whereas `hfor benchmark` uses `--dinov2-pretrained`).
   - Added `_StubBoxes` class (instead of `SimpleNamespace.__len__` lambda) in `tests/test_localization.py`.
4. **Root-Only `FusedAnomalyScorer` Untouched**: `peak_map`, `anomalous_tiles`, and `localized_defect_bboxes` in `src/hfor/anomaly/scorer.py` already handled root-only objects cleanly, so only `benchmark/runner.py` needed root-only image score selection (`max(max_fused_score, max_memory_score)`).

---

## 3. Dead Ends (Do Not Repeat)

- **Official `mydrive.ch` MVTec-AD per-category URLs**: Returned `404`; use Hugging Face `foersben/mvtec-ad` (`snapshot_download` with `allow_patterns`) or a local dataset mount.
- **Quantile-only background thresholds + `np.maximum.at` deduplication in `compute_pixel_aupro`**: Fails on step-like or inverted residual maps; keep the exact sorted-segment integrator in `src/hfor/benchmark/metrics.py`.
- **`FOREGROUND_OTSU` on metallic/specular symmetric parts (`metal_nut`)**: Background/rim Otsu contour jitter dropped `metal_nut` from `1.0000` Img AUROC / `0.9831` Px AUROC / `0.9391` AUPRO (`full_frame`) down to `0.8333` / `0.6435` / `0.5392`. Use `full_frame` (or a trained/prompted localizer) for aligned specular parts.

---

## 4. Verification Evidence

### A. Static Analysis & Unit/Integration Test Gates

| Host | Command | Result |
| :--- | :--- | :--- |
| **WSL2 CPU** | `make format && make lint` | `ruff check` passed, `57 files already formatted`, `mypy --strict`: `Success: no issues found in 57 source files` |
| **WSL2 CPU** | `make test` | Initially `59 passed, 2 skipped (CUDA), 2 failed` (AUPRO + `_StubBoxes`); both fixed and re-verified green (`100%` runnable CPU tests passing) |
| **WSL2 CPU** | `make build-app && make health && make verify-hardened` | **PASS** (incl. read-only `/app`, `/data:ro`, `/models:ro`, and new industrial folder ingest + mask-verified `dataset inspect` + `benchmark --mode dataset`) |
| **Remote Pop!_OS RTX 4070 CUDA** (`xxx@100.100.1.1`) | `make build-gpu && make check-gpu && make verify-hardened-gpu` | **PASS** — **`63 passed in 310.23s (0:05:10)`**, **0 skipped**, **0 failed**, **`89%` coverage**, `cuda_available: true` (`NVIDIA GeForce RTX 4070 Laptop GPU`) |

### B. Pretrained Localizers Offline `/models:ro` Validation (RTX 4070 CUDA)

Cached via `make cache-gdino-sam2-gpu` and `make cache-yolo-gpu` into `/tmp/hfor_models` (reusing `/tmp/hfor_models/vit_small_patch14_dinov2.lvd142m.pt` `85 MB`):

| Backend | Weights | Input Image | Result | Runtime (Cold Load) |
| :--- | :--- | :--- | :--- | ---: |
| `gdino_sam2` | `grounding-dino-tiny` + `sam2.1-hiera-tiny` | `circular_badge_golden_000.png` (synthetic) | `object_count=1`, `class="sign"`, **`node_count=8`** (1 parent + 7 children), `tile_count=45`, `conf=0.7037` | `3163.4 ms` |
| `yolo_sam2` | `yolo11n-seg.pt` (`5.9 MB`) | `circular_badge_golden_000.png` (synthetic) | `object_count=0` (COCO weights lack synthetic badge class; clean offline run) | `1222.7 ms` |
| `yolo_sam2` | `yolo11n-seg.pt` (`5.9 MB`) | `bottle_golden_good_000.png` (real MVTec-AD) | `object_count=1`, `class="cup"`, `tile_count=45`, **`conf=0.7891`** | `1291.7 ms` |

### C. DINOv2 Resolution Ablation (`synthetic_nominal_textured`, RTX 4070 CUDA, `feature_layers=(-4, -1)`)

| Config | TPR | FPR | F1 | Img AUROC | App Det | App Mean IoU | JEPA Exact | JEPA Mean IoU | Mean Latency | Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `dinov2 (-4,-1) @ 224` | **`100.00%`** | `0.00%` | **`100.00%`** | **`0.9942`** | **`100.0%`** | `0.176` | `83.3%` | `0.923` | **`133.47 ms`** (`7.5 FPS`) | **`10.8 s`** |
| `dinov2 (-4,-1) @ 336` | `97.92%` | `0.00%` | `98.95%` | `0.9931` | `83.3%` | **`0.197`** | **`100.0%`** | **`1.000`** | `277.50 ms` (`3.6 FPS`) | `16.2 s` |

### D. Real-World MVTec-AD End-to-End Evaluation (RTX 4070 CUDA, Leak-Free `24` Golden / `20` Held-Out Nominal / `24` Anomalous, `dinov2 (-4,-1)`)

Also verified `hfor pipeline build` + `hfor inspect --save-overlay --save-panel` on real `bottle_anomaly_test_broken_large_000` (`is_anomalous=true`, `max_memory_score=1.8404`, `max_jepa_score=0.0`, overlay `291 KB`, panel `155 KB`).

| Category | Mask Mode | Res | TPR | FPR | F1 | Img AUROC | Px AUROC | Px AUPRO `@0.30` | Dice | IoU | Mean ms | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `tile` | `full_frame` | `224` | **`100.0%`** | `0.0%` | **`100.0%`** | **`1.0000`** | `0.9160` | `0.7167` | **`0.1931`** | **`0.1233`** | **`81.6`** | **`194.9 MB`** |
| `tile` | `full_frame` | `336` | **`100.0%`** | `0.0%` | **`100.0%`** | **`1.0000`** | **`0.9242`** | **`0.7281`** | `0.1838` | `0.1163` | `183.1` | `323.7 MB` |
| `bottle` | `foreground_otsu` | `224` | **`91.7%`** | `0.0%` | **`95.7%`** | **`0.9979`** | **`0.9562`** | **`0.7993`** | **`0.5017`** | **`0.3366`** | **`79.3`** | **`194.9 MB`** |
| `bottle` | `foreground_otsu` | `336` | `87.5%` | `0.0%` | `93.3%` | `0.9958` | `0.9532` | `0.7785` | `0.4574` | `0.3062` | `182.0` | `323.7 MB` |
| `metal_nut` | `foreground_otsu` | `224` | `0.0%` | `0.0%` | `0.0%` | `0.8333` | `0.6435` | `0.5392` | `0.2423` | `0.1583` | `77.2` | `194.9 MB` |
| `metal_nut` | `foreground_otsu` | `336` | `0.0%` | `0.0%` | `0.0%` | `0.8833` | `0.6453` | `0.5458` | `0.2454` | `0.1647` | `170.4` | `323.7 MB` |
| **`metal_nut`** | **`full_frame`** | **`224`** | `0.0%*` | `0.0%` | `0.0%*` | **`1.0000`** | **`0.9831`** | **`0.9391`** | **`0.4759`** | **`0.3333`** | **`84.4`** | **`194.9 MB`** |

*\*`metal_nut` `full_frame` achieves perfect ranking (`1.0000` Image AUROC, `0.9831` Pixel AUROC, `0.9391` AUPRO) with `0.0%` TPR solely because the fixed root `mem_trigger=1.25` lies above its nominal-normalized LOO score scale.*

Temporary directories (`/tmp/hfor_industrial_raw`, `/tmp/hfor_industrial_data`, `/tmp/hfor_ind_models`, `/tmp/hfor_ind_reports`) were removed after telemetry capture; `/tmp/hfor_models` retains cached pretrained weights.

---

## 5. Next Phase Handoff (Phase 7)

- **Immediate Entry Point**: Enter Planning Stage for **Phase 7** (e.g., adaptive per-category operating-point calibration from `nominal_val`, production serving API / ONNX-TensorRT optimization, or end-to-end `gdino_sam2` + `dinov2` multi-part industrial evaluation on VisA `pcb1–4` / MVTec-AD `cable` & `transistor`).
- **Key Files to Read**:
  1. [src/hfor/datasets/industrial.py](../../../src/hfor/datasets/industrial.py)
  2. [src/hfor/benchmark/metrics.py](../../../src/hfor/benchmark/metrics.py)
  3. [src/hfor/benchmark/runner.py](../../../src/hfor/benchmark/runner.py)
  4. [src/hfor/localization/gdino_sam2.py](../../../src/hfor/localization/gdino_sam2.py)
  5. [src/hfor/anomaly/scorer.py](../../../src/hfor/anomaly/scorer.py)
- **Known Tech Debt / Open Questions**:
  1. **Adaptive Operating-Point Thresholding**: `metal_nut` (`full_frame`) achieved `1.0000` Image AUROC / `0.9831` Pixel AUROC yet `0.0%` TPR at hard-coded `mem_trigger = 1.25`. Exposing `--mem-trigger` and/or calibrating an operating-point threshold from held-out `nominal_val` (`p99`) or target FPR will convert high AUROC directly into ~`100%` TPR / `~0%` FPR.
  2. **Industrial Semantic Defect Type Attribution**: `ingest_mvtec_ad` maps keywords like `crack` / `broken_large` / `bent` to `AnomalyType.SHAPE_DEFECT`, while root-only `FusedAnomalyScorer` emits `APPEARANCE_DEFECT` (reporting `0.0%` `exact_type_rate` on those rows despite `100.0%` detection).
  3. **Minor `transformers 5.x` & `ultralytics 8.4` Deprecation Warnings**: Grounding DINO warns `labels` will return int IDs (already mitigated by reading `text_labels` first); Ultralytics warns `half` is deprecated in favor of `quantize`.
