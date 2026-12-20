# System Architecture (`secondpass` — Pass 2)

## 1. High-Level Pipeline

Pass 2 preserves the explicit parent–child spatial hierarchy and `HierarchyGraph` (`schema_version = "1.0.0"`) contract from Pass 1 while replacing classical edge/contour extraction and 42-D Fourier Descriptor statistics with neural localization, dense self-supervised visual embeddings, FAISS nominal memory banks, and a PyTorch JEPA latent predictor inside a dual CPU/GPU Dockerized runtime.

```mermaid
flowchart LR
    A["Input Image"] --> B["Neural Parent & Child Localization (YOLO / DINO + SAM 2)"]
    B --> C["Canonical Parent Frame & High-Res Patch Tiling"]
    C --> D["Dense Self-Supervised Embeddings (timm DINOv2)"]
    D --> E["FAISS Nominal Memory Bank (S_mem)"]
    D --> F["PyTorch JEPA Predictor (S_JEPA)"]
    C --> G["Structural Hierarchy Delta (S_struct)"]
    E --> H["Fused Micro-Anomaly Scorer"]
    F --> H
    G --> H
    H --> I["HierarchyGraph v1.0.0 JSON"]
    H --> J["Spatial Residual Heatmap Overlay"]
```

---

## 2. Package Layout (`src/hfor/`)

Phase 0 establishes the shared schema, device/runtime diagnostics, and CLI entrypoint; Phase 1 delivers the rich textured/cluttered RGB synthetic dataset & anomaly suite; Phase 2 delivers neural parent/child localization, canonicalization, and multi-scale patch tiling; Phases 3–4 populate the remaining modules:

```text
src/hfor/
├── __init__.py          # Package metadata (v0.2.0) & public exports
├── py.typed             # PEP 561 typed package marker
├── runtime.py           # Phase 0: CUDA/CPU device detection, PyTorch, FAISS & schema smoke checks
├── cli.py               # Phase 0-4: Typer CLI (`version`, `health`, `schema`, `dataset`, `localize`, `bank`, `jepa`, `pipeline`, `inspect`, `benchmark`)
├── schema/              # Shared v1.0.0: Canonical Pydantic parent-child graph & dataset contracts
├── datasets/            # Phase 1: Textured/cluttered RGB synthetic, multi-object & appearance/JEPA datasets
├── localization/        # Phase 2: Neural parent/child detection, masks, pose canonicalization & tiling
├── embeddings/          # Phase 3: Dense DINOv2 & offline multi-scale encoders + hierarchical extractors
├── memory_bank/         # Phase 3: Per-archetype/slot/sub-patch/tile FAISS nominal memory bank & S_mem scoring
├── jepa/                # Phase 4: PyTorch JEPA predictor, training loop & JepaResidual scoring
├── anomaly/             # Phase 4: Structural hierarchy delta & fused (S_mem + S_JEPA + S_struct) pipeline
├── viz/                 # Phase 4: Pure-OpenCV RGB spatial residual heatmap & bounding-box overlays
├── benchmark/           # Phase 4-6: Pass 2 vs. Pass 1 evaluation, AUROC/AUPRO metrics & matrix runner
├── acceleration/        # Phase 7: ONNX export/runtime encoder & cross-backend acceleration profiler
└── serving/             # Phase 7: Stateless FastAPI HTTP service & atomic BatchInspectionWorker
```

---

## 3. Core Architectural Invariants

1. **Hierarchy Preservation**: Every detected parent object maintains an explicit tree of child nodes (`parent_id`, `depth`, `relative_geometry`, `pose`, `bbox`, `contour_points`). Flattening into a single global embedding is prohibited.
2. **Pass 1 / Pass 2 Schema Continuity (`HierarchyGraph` v1.0.0)**: `src/hfor/schema/` (`graph.py`, `dataset.py`) is kept wire-compatible with `firstpass`. Pass 2 populates `HierarchyNode.embedding_ref` (`EmbeddingRef`), `HierarchyNode.jepa_residual` (`JepaResidual`), `StatisticalScores` (`memory_bank_score`, `jepa_residual_score`, `structural_delta_score`, `fused_anomaly_score`), and Pass 2 `AnomalyType` values (`appearance_defect`, `jepa_context_mismatch`).
3. **Offline/CPU Testability & GPU Runtime Parity**: Unit and integration tests run deterministically on CPU inside `docker-compose.yml` (WSL2 dev host) with zero external downloads or `master` assets, while identical code executes CUDA-accelerated via `docker-compose.gpu.yml` on `xxx@100.100.1.1`.
4. **Docker-First Isolation**:
   - Multi-stage `Dockerfile` (`base`, `deps`, `dev`, `builder`, `runtime`) running as non-root `appuser` (UID/GID `1000`), pre-created `/data` and `/models`, `HOME=/tmp`, and `HEALTHCHECK`.
   - `docker-compose.yml` hardens `app` with `read_only: true`, `/tmp` `tmpfs` (`rw,noexec,nosuid,size=1g`), `cap_drop: [ALL]`, and `no-new-privileges:true`.
   - Tool and model caches (`.pytest_cache`, `.ruff_cache`, `.mypy_cache`, `.coverage`, `TORCH_HOME`, `HF_HOME`) are routed to `/tmp` inside containers to keep bind-mounted workspaces clean.
5. **Strict Static Guarantees**: `mypy --strict` and `ruff check` + `ruff format --check` must pass with zero warnings across `src/` and `tests/`.

---

## 4. Compute & Deployment Topology

| Environment | Host / Access | Hardware | Container Runtime | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Local Dev Host** | WSL2 Linux (`x86_64`) | 12 vCPU, 31 GB RAM (CPU-only) | Docker `29.10.2`, Compose `v5.8.1` | Authoring, linting, `mypy --strict`, CPU unit tests, CPU `runtime` hardening checks |
| **Remote GPU Host** | `xxx@100.100.1.1` (`/home/xxx/workspace/Nested_Contour_FD_based_Object_Recognition`) | Pop!_OS 24.04, NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM, driver `580.178.04`) | Docker `29.10.2`, `nvidia-container-runtime` | Primary CUDA training/inference/benchmark execution via `docker-compose.gpu.yml` |

---

## 5. Phase 0 Resolved Defaults & Decisions

1. **Parameterized Dual CPU/CUDA Docker Build**:
   - Single multi-stage `Dockerfile` parameterized by `ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`.
   - `base` installs `torch>=2.5,<3` and `torchvision>=0.20,<1` once from `${TORCH_INDEX_URL}`; `deps` installs `timm`, `faiss-cpu`, `opencv-python-headless`, `pillow`, `numpy`, `pydantic`, `typer` without re-pulling PyPI CUDA wheels on CPU builds; `dev`, `builder`, and `runtime` install `hfor` with `--no-deps`.
   - `docker-compose.gpu.yml` overrides `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`, reserves 1 NVIDIA GPU via `deploy.resources.reservations.devices`, and tags non-colliding images (`hfor-p2-dev:local`, `hfor-p2-runtime:local` for CPU; `hfor-p2-gpu-dev:local`, `hfor-p2-gpu-runtime:local` for GPU).
2. **`faiss-cpu` for Memory Bank Indexing**:
   - `faiss-cpu` is used in Phase 0–3 to avoid `faiss-gpu` CUDA wheel packaging conflicts and preserve the full 8 GB RTX 4070 VRAM budget for vision backbones, SAM 2/detectors, and JEPA training/inference.
3. **Cache & Read-Only Mount Routing**:
   - Pre-created `/data` and `/models` directories in `base` support `:ro` volume mounts for datasets and model weights while `app` stays `read_only: true` with `TORCH_HOME=/tmp/.cache/torch` and `HF_HOME=/tmp/.cache/huggingface`.
4. **Clean Orphan Branch Governance**:
   - `secondpass` carries zero files from `master` or `core`, importing only `AGENTS.md`, `docs/research/{modernization_blueprint,secondpass_handoff}.md`, and `src/hfor/schema/{__init__,graph,dataset}.py` from `firstpass`.
   - Local untracked `dev_12_17_2026/` and remote untracked `Nested_FD_python_impl/` are preserved untouched.
5. **Static Tooling & Verified Dependency Versions**:
   - `pyproject.toml` configures `mypy --strict` with `ignore_missing_imports = true` strictly for `["faiss", "timm", "torchvision"]`, and `src/hfor/cli.py` uses `typing.Annotated[..., typer.Option(...)]` to satisfy Ruff `B008`.
   - Verified baseline stack: Python `3.11.18`, PyTorch `2.16.0+cpu` / `2.14.1+cu126`, TorchVision `0.29.2+cpu` / `0.29.1+cu126`, `timm` `1.0.32`, `faiss-cpu` `1.16.1`, NumPy `2.4.6`, OpenCV `4.14.0`, Pydantic `2.14.4`.

---

## 6. Phase 1 Resolved Defaults & Decisions

1. **RGB Internal Convention & OpenCV Boundary Conversion**:
   - `src/hfor/datasets/` generates and processes `(H, W, 3)` `uint8` images strictly in **RGB** order; `cv2.cvtColor(..., cv2.COLOR_RGB2BGR)` / `cv2.COLOR_BGR2RGB` is isolated to `write_dataset_to_disk` and `load_image_file`.
2. **Independent RNG Stream Seeding (`SeedSequence`)**:
   - `generate_sample` spawns independent child RNG streams (`pose`, `background`, `texture`, `defect`, `camera`) so `APPEARANCE_DEFECT` samples preserve exact node geometry and pixel identity outside the target node mask relative to their nominal counterparts.
3. **Read-Only `/data:ro` Dataset Validation**:
   - `hfor dataset inspect` (`summarize_dataset`) verifies `manifest.json`, `SampleRecord`, `HierarchyGraph` equality, and RGB image dimensions with zero disk writes, verified inside the hardened `app` container (`read_only: true`, `/data:ro`, `cap_drop: [ALL]`).

---

## 7. Phase 2 Resolved Defaults & Decisions

1. **Headless OpenCV & Ultralytics Isolation in Docker**:
   - Added `transformers>=4.48.0,<6.0.0` (`5.27.1`) and `ultralytics>=8.3.0,<9.0.0` (`8.4.248`) to `Dockerfile` and `pyproject.toml`, followed by an explicit uninstall of `opencv-python` (if pulled transitively) and `--force-reinstall --no-deps` of `opencv-python-headless` (`4.14.0`) so `libGL.so.1` errors never occur on `python:3.11-slim`.
   - `YOLO_CONFIG_DIR=/tmp/.config/Ultralytics` and `MPLCONFIGDIR=/tmp/.config/matplotlib` are set in both `dev` and `runtime` stages, and `hfor health` resolves `transformers_version` and `ultralytics_version` via `importlib.metadata.version(...)` to avoid stdout settings-banner pollution.
2. **Pluggable 4-Backend `HierarchicalLocalizer` (`src/hfor/localization/`)**:
   - `neural_fpn` (`HierarchicalMaskNet`): compact pure-PyTorch Encoder-FPN predicting 4 structural channels (`parent_fg`, `depth1_cutout`, `depth2_emblem`, `boundary_edge`, where channel 3 isolates `depth == 0` outer perimeters so nested child boundaries never carve parent masks) plus archetype classification (`233.28 MB` peak VRAM on CUDA).
   - `gdino_sam2` and `yolo_sam2`: lazy-loading Hugging Face (`IDEA-Research/grounding-dino-tiny` + `facebook/sam2.1-hiera-tiny`) and Ultralytics (`YOLO` + optional `SAM`) adapters defaulting to `local_files_only=True` under `/models:ro` with injectable test callables for deterministic offline CPU unit tests.
   - `oracle`: wraps ground-truth `HierarchyGraph` polygons (`graph.object_class` for root regions) for invariant and Phase 3/4 ablation testing.
3. **Invertible Canonicalization & Multi-Scale Parent-Masked Tiling**:
   - `CanonicalFrameTransform` stores exact analytical `forward_matrix` / `inverse_matrix` (`< 1e-6` px round-trip error) alongside `project_canonical_heatmap_to_image` for Phase 4 spatial residual projection.
   - `extract_multiscale_tiles` slides multi-scale windows strictly over the canonical parent mask, recording parent-normalized `relative_center` ($\Delta p$), overlapping child `node_id`s, and inverse-projected `image_quad` / `image_bbox` coordinates.

---

## 8. Phase 3 Resolved Defaults & Decisions

1. **Dual Dense Visual Encoders (`src/hfor/embeddings/`)**:
   - `TimmDinov2Encoder` (`dinov2` backend) wraps `timm` DINOv2 and DINOv2-reg4 models (`vit_small_patch14_dinov2.lvd142m`, `vit_base_patch14_dinov2.lvd142m`, `reg4` variants) with `dynamic_img_size=True`, dynamic `num_prefix_tokens` slicing, CUDA fp16/bf16 autocast (`155.66 MB` peak VRAM for ViT-S/14), and offline `/models:ro` + `local_files_only=True` weight guards.
   - `MultiScalePatchEncoder` (`multiscale_patch` backend, default `input_size=256`, `patch_size=8`, `embedding_dim=192`) computes deterministic PyTorch dense appearance features (centered RGB, luminance, raw & luminance-normalized opponent chromaticity, 4-orientation Sobel energies, 5x5 dilated Laplacian/high-pass micro-scratch peaks, and 3x3 neighborhood contrast) with zero external downloads.
2. **Hybrid Node + Foreground Sub-Patch + Tile Extraction**:
   - `HierarchicalEmbeddingExtractor` defaults to `NodeExtractionMode.HYBRID`, fusing dense canonical mask pooling with padded focused child crops, extracting up to `128` foreground `patch_vectors` per node (`NodeEmbedding.patch_vectors`) to prevent pooling dilution on subtle stains/scratches, and batch-encoding parent-masked `PatchTileGrid` patches.
3. **Three-Tier `faiss-cpu` Memory Bank & LOO Calibration (`src/hfor/memory_bank/`)**:
   - `FaissNominalMemoryBank` maintains per-archetype `parent_index`, `slot_indices` + `slot_patch_indices` (calibrated via top-3 mean sub-patch LOO distances), `depth_indices` fallback, and spatially grounded `patch_indices` (using `IndexFlatL2` over `[z, spatial_pos_weight * dx, spatial_pos_weight * dy]` candidate selection followed by exact appearance distance).
   - Defaults to `k_neighbors=1` (PatchCore-style multi-colorway nearest-neighbor matching preventing cross-colorway LOO threshold inflation on small banks) and pure-NumPy canonical geometric slot matching (`match_nodes_to_slots`, zero `scipy` dependency) when `node.slot_id is None`.
   - Persists read-only-safe directories (`bank_manifest.json` + `indices/**/*.faiss` + `.npy`) verified under `/models:ro` via `hfor bank build` and `hfor bank score`.


## 9. Phase 4 Resolved Defaults & Decisions

- **Hierarchical JEPA Predictor (`src/hfor/jepa/`)**: Implemented `HierarchicalJepaPredictor` supporting both `"transformer"` (cross-attention over parent token, Fourier-encoded geometric delta $\Delta p$, and sibling context tokens) and `"mlp"` heads, trained with Smooth-L1 + Cosine + VICReg variance/covariance regularization (`compute_jepa_loss`) and persisted via `weights_only=True` state dicts + JSON manifest (`JepaManifest`). Calibration uses MAD-only `robust_scale` capped at `1.80` with a global `min(p95 * 1.15, 0.35)` floor so small validation splits (`val_per_archetype = 3`) do not saturate above the unit-sphere L2 bound (`2.0`).
- **Structural Delta & Ground-Truth Canonical Pose Preservation (`src/hfor/anomaly/structural.py`, `src/hfor/localization/oracle.py`)**: `OracleMaskDetector.from_graph` preserves ground-truth `node.bbox`, `node.pose`, and `node.contour_points` from `HierarchyGraph` instead of re-running `minAreaRect` on isotropic parents (`octagonal_sign`, `circular_badge`). `_compare_radial_profiles` applies 72-bin contour radial cross-correlation with a `0.015` RMSE symmetry tie-break margin to stabilize rotational matching on 4-fold nominal shapes (`core_star`).
- **Fused Anomaly Scorer (`src/hfor/anomaly/scorer.py`, `FusedScorerConfig`)**: Combines calibrated $S_{\text{mem}}$, $S_{\text{JEPA}}$, and $S_{\text{struct}}$ with defaults `fused_threshold=1.0`, `mem_trigger=1.25`, `jepa_trigger=1.0`, `struct_trigger=1.0`; tile-level memory overrides check `ts.normalized_score >= cfg.mem_trigger` consistently with node-level triggers.
- **Spatial Residual Heatmaps (`src/hfor/viz/`)**: Pure-OpenCV RGB-internal (`RGB -> BGR` only at `cv2.imencode`/`cv2.imwrite` I/O boundary) rendering of tile residual heatmaps, localized defect bounding boxes, and canonical slot diagnostic panels.
- **Out-of-Distribution Clutter Benchmarking (`src/hfor/benchmark/`)**: `run_benchmark` trains a dedicated disjoint `stress_pipeline` on `RenderConfig.cluttered_stress()` nominal renders (`low_contrast_mode=True`) rather than scoring low-contrast renders against a `nominal_textured`-only model, plus compares `S_mem only`, `S_JEPA only`, `S_struct only`, and `Fused` modalities alongside verified Pass 1 cross-host baselines.

---

## 10. Phase 5 Resolved Defaults & Decisions

- **Multi-Layer DINOv2 & Offline `/models:ro` Caching (`src/hfor/embeddings/encoders.py`, `types.py`)**: Extended `Dinov2Config` with optional `feature_layers: tuple[int, ...] | None` using `timm`'s `get_intermediate_layers(..., reshape=True, return_prefix_tokens=True, norm=True)` (averaging L2-normalized intermediate patch grids and CLS tokens without altering `embedding_dim`). Added `cache_dinov2_weights` and CLI `hfor models cache-dinov2` to store `weights_only=True` `.pt` state dicts (`vit_small_patch14_dinov2.lvd142m.pt`, `85 MB`) verified offline under `/models:ro` inside hardened `app`. Kept `MultiScalePatchEncoder` on its sharp, fast 15-channel (`raw_cell_dim = 60`) pyramid after empirically confirming extra DoG/self-norm channels diluted chroma/Sobel energy and slowed CPU extraction.
- **Spatially-Grounded Sub-Patch Memory Bank & Vectorized FAISS Filtering (`src/hfor/embeddings/extractor.py`, `src/hfor/memory_bank/`)**: Extended `NodeEmbedding` with node-local normalized `(u, v)` `patch_positions` (`[-1, 1]^2`), canonical pixel `patch_canonical_bboxes`, and `max_node_patches = 384`. Vectorized `FaissVectorIndex.search` in 256-row chunks with integer sample-ID codes and spatial radius masking (`outer_octagon` `3,456` vectors searches in `0.25 s` on CPU). Calibrated child `slot_patch_indices` with single-margin `slot_patch_margin = 1.15`, `slot_patch_top_k = 2`, and `slot_patch_spatial_weight = 0.45` (`slot_patch_spatial_radius = 0.45`), while keeping parent `depth == 0` grids at `dense_patch_top_k = 5` and full `threshold_margin = 1.25`.
- **Connected-Component Defect Box Localization & Decoupled Slot Trigger (`src/hfor/anomaly/`, `src/hfor/viz/overlay.py`)**: Added `extract_residual_defect_bboxes` to threshold fine-grained fused sub-patch + tile canonical score maps, run morphological closing + `cv2.connectedComponentsWithStats`, and inverse-project tight defect boxes (`ObjectFusedAnomalyResult.localized_defect_bboxes`). Decoupled child `slot_mem_trigger = 1.08` from coarse-tile/parent `mem_trigger = 1.25` and ranked `primary_overall` by `(fused_anomaly_score, peak)` so contextual `JEPA_CONTEXT_MISMATCH` target nodes beat bystander overlapping tiles.
- **Neural Isotropic Canonicalization & Two-Pass Per-Parent Crop Refinement (`src/hfor/localization/`)**: Enabled `recover_isotropic_from_children=True` and graph-frame pose synchronization strictly for non-oracle backends (`OracleMaskDetector` ground-truth poses remain untouched). Added batched Pass 2 square padded parent crop refinement (`refine_parent_crops = True`) to `NeuralFpnDetector` for per-parent archetype classification and higher-resolution child segmentation, plus `CosineAnnealingLR` and scale-jitter augmentation gated to `epochs >= 20`.
- **Comparative Benchmark Matrix (`src/hfor/benchmark/`, `src/hfor/cli.py`, `Makefile`)**: Added `run_comparative_benchmark`, `format_comparative_markdown`, `save_comparative_report`, CLI `hfor benchmark-compare`, injected `detector` support, disjoint `stress_fpn` training, and GPU targets (`cache-dinov2-gpu`, `benchmark-dinov2-gpu`, `benchmark-fpn-gpu`, `benchmark-matrix-gpu`).

---

## 11. Phase 6 Resolved Defaults & Decisions

- **Zero-Schema-Drift Industrial Dataset Ingestion (`src/hfor/datasets/industrial.py`, `loader.py`)**: Implemented `ingest_mvtec_ad`, `ingest_visa` (`split_csv/1cls.csv` and `Data/Images` folder layouts), and `ingest_custom_folder` (flat single-class and multi-class layouts) with three pluggable hierarchy extraction modes (`IndustrialMaskMode.FULL_FRAME`, `FOREGROUND_OTSU` with optional `extract_internal_parts=True`, and `LOCALIZER`). Ground-truth binary pixel defect masks (`0`/`255` `uint8`) are persisted at `<dataset_dir>/masks/<sample_id>.png` and linked solely via `expected_graph.metadata["gt_mask_relpath"]` (plus connected-component `BoundingBox`es in `SampleRecord.anomaly_regions`), keeping `src/hfor/schema/{graph,dataset}.py` (`HierarchyGraph` v1.0.0) 100% unmodified. `load_sample_defect_mask` and `DatasetSummary.mask_count` validate masks read-only under `/data:ro`.
- **Root-Only Category Support (`src/hfor/jepa/`, `src/hfor/anomaly/pipeline.py`)**: Added `JepaTrainConfig.allow_empty_targets: bool = False` (preserving existing default `ValueError` behavior) and widened `JepaTrainMetrics.{epochs,target_count}` bounds to `ge=0`. When `Pass2AnomalyPipeline.fit_from_localized` receives root-only training bundles (zero child nodes), it auto-enables `allow_empty_targets=True`, persisting and reloading a no-op `JepaPredictorRunner` (`target_count=0`, `calibrations={}`, `weights_only=True`) while dense sub-patch/tile `FaissNominalMemoryBank` ($S_{\text{mem}}$) scores anomalies directly.
- **Pure-NumPy/OpenCV Industrial Metrics & Leak-Free `BenchmarkMode.DATASET` (`src/hfor/benchmark/`)**: Added zero-dependency `compute_roc_auc` (exact tie-aware trapezoidal integration using `np.trapezoid`), vectorized `compute_pixel_aupro` (`@FPR<=0.30` with foreground quantiles + exact sorted `(fpr, pro)` segment integration handling constant/step/inverted maps accurately), and `compute_mask_dice_iou`. Fixed `BenchmarkMode.DATASET` to skip redundant synthetic training, fit strictly on `split == "golden"`, and evaluate strictly on held-out `nominal_val + anomaly_test`. For root-only objects (`len(nodes) == 1`, zero JEPA/structural scores), image-level AUROC uses `max(max_fused_score, max_memory_score)` so localized tile/patch spikes are not diluted by whole-root pooling.
- **Pretrained Localizer Hardening & Weight Caching (`src/hfor/localization/`)**: Added `inspect.signature`-aware dispatch in `GroundingDinoSam2Detector` supporting both `transformers 4.x` (`box_threshold`, 3-arg `post_process_masks`) and `transformers 5.x` (`threshold`, 2-arg SAM 2 `post_process_masks`), plus `cache_gdino_sam2_weights` (`hfor models cache-gdino-sam2`). Updated `YoloSam2Detector` to prefer exact `masks.xy` polygon rasterization with `cv2.INTER_NEAREST` fallback resizing (eliminating letterbox distortion) and added `cache_yolo_weights` (`hfor models cache-yolo`). Both stacks were validated offline under `/models:ro` on RTX 4070 CUDA.
- **Empirical Industrial Findings (MVTec-AD & DINOv2 Resolution)**:
  - On `synthetic_nominal_textured`, `dinov2 (-4,-1) @ 224` (`133.5 ms`, `100.0%` TPR, `0.9942` Img AUROC) is 2.1× faster than `336` (`277.5 ms`, `97.9%` TPR, `0.9931` Img AUROC), while `336` improves `appearance_defect` box IoU (`0.176 -> 0.197`) and `jepa_context_mismatch` exact-type accuracy (`83.3% -> 100.0%`).
  - On real MVTec-AD (`metal_nut`), `full_frame` dramatically outperformed `foreground_otsu` (`Img AUROC 0.8333 -> 1.0000`, `Px AUROC 0.6435 -> 0.9831`, `Px AUPRO 0.5392 -> 0.9391`) because metallic rim/specular variation caused Otsu contour/pose jitter. Because `metal_nut` `full_frame` hit `1.0000` Img AUROC yet `0.0%` TPR at fixed `mem_trigger=1.25`, Phase 7 should calibrate a per-category operating-point threshold (e.g., from `nominal_val` or exposed `--mem-trigger`).

---

## 12. Phase 7 Resolved Defaults & Decisions

- **Adaptive Per-Category Operating-Point Calibration (`src/hfor/anomaly/calibration.py`, `types.py`, `scorer.py`)**: Added `CategoryOperatingThreshold` and `FusedScorerConfig.per_category_thresholds` (`resolve_thresholds(object_class)` falling back to global defaults). `calibrate_operating_thresholds` computes `quantile(scores, 1 - target_fpr) * margin` clamped safely within `[min_trigger, default_trigger]`. In `BenchmarkMode.DATASET`, `--calibrate-thresholds` carves a deterministic disjoint holdout strictly from `golden` (`min_golden_for_calibration = 6`) so `nominal_val` and `anomaly_test` remain 100% leak-free; `--mem-trigger` exposes explicit operating-point tuning. On real MVTec-AD `metal_nut` (`full_frame`), `cal` holdout (`max=0.963`) raised TPR `0.0% -> 45.8%` at `0.0%` FPR (and `--mem-trigger 0.90` hit `87.5%` TPR / `0.0%` FPR / `93.3%` F1 at `1.0000` Img AUROC / `0.9838` Px AUROC / `0.9420` AUPRO).
- **Fail-Closed SHA-256 Model Bundle Integrity (`src/hfor/anomaly/bundle.py`, `pipeline.py`)**: `Pass2PipelineManifest` records content-addressed `bundle_id`, `created_at_utc`, and POSIX-relative `file_checksums` across every artifact in `bank/`, `jepa/`, and `structural_model.json`. `Pass2AnomalyPipeline.load(..., verify_checksums=True)` validates path-traversal guards and SHA-256 digests before deserializing any FAISS index or `weights_only=True` checkpoint, while remaining backward-compatible with legacy manifests having empty `file_checksums` (unless `require_checksums=True`).
- **Unified Single-Pass Batching, AMP & Safe `torch.compile` (`src/hfor/embeddings/`)**: `HierarchicalEmbeddingExtractor` defaults to `unified_batch_encoding=True`, packing `[canonical_rgb, *focused_child_crops, *parent_masked_tiles]` into a single `encoder.encode_batch(...)` call (exact parity `max_abs_diff = 3.80e-7`, `min_cos = 1.000000` on FP32). `TimmDinov2Encoder` supports `cuda_precision` (`fp16` / `bf16` / `fp32`) and optional `compile_model=True` placed **after** `timm.data.resolve_model_data_config` (avoiding `OptimizedModule.__len__`), with safe eager fallback under hardened `noexec` `/tmp` containers. On RTX 4070 CUDA, `vit_small_patch14_dinov2.lvd142m (-4, -1) @ 224` sped up **`2.25×`**: `149.42 ms` (`6.69 FPS`) eager 3-call FP32 -> `68.83 ms` (`14.53 FPS`) unified FP16 -> `66.50 ms` (`15.04 FPS`) unified `torch.compile` (`549.1 MB` peak VRAM, `min_cos = 0.999998`).
- **Static-Position ONNX Export & ONNX Runtime Engine (`src/hfor/acceleration/`)**: Added `export_dinov2_onnx`, `export_neural_fpn_onnx`, `export_jepa_onnx`, `OnnxDenseVisualEncoder`, and `Pass2AnomalyPipeline.load(..., onnx_dir=...)`. Pre-resampling and freezing `timm` DINOv2 `pos_embed` + switching `patch_embed` to flattened `NCHW` eliminates `aten::_upsample_bicubic2d_aa` so TorchScript ONNX opset 17 exports cleanly with `min_cos = 0.9999998` (`1.38e-4` max diff) against pretrained multi-layer ViT-S/14.
- **Hardened Stateless FastAPI HTTP API & Atomic Batch Worker (`src/hfor/serving/`)**: Added `create_app` (`GET /health`, `/ready`, `/schema`, `POST /inspect`, `/inspect/batch` with `threading.Lock`, upload byte/batch caps, and in-memory base64 PNG overlays) and idempotent `BatchInspectionWorker` (`--once` / `--watch`, `.tmp -> os.replace` atomic writes, `.worker_state.json`). Both `serve` (in `docker-compose.yml` + `docker-compose.gpu.yml`) and `worker` are verified inside non-root `read_only: true`, `cap_drop: [ALL]`, `/models:ro`, `/data:ro` containers on both WSL2 CPU and Pop!_OS RTX 4070 CUDA.

