# Phase 2 Implementation Plan: Neural Parent/Child Localization, Pose Canonicalization & High-Res Patch Tiling

## Objective & Scope

### In Scope

Build `src/hfor/localization/` for Pass 2 (`secondpass`) to replace classical binary thresholding / `RETR_TREE` contour extraction with pluggable neural parent/child mask localization, invertible parent pose canonicalization, and high-resolution multi-scale patch tiling inside parent masks—while preserving 100% wire compatibility with the frozen `HierarchyGraph` (`schema_version = "1.0.0"`) contract in `src/hfor/schema/` (zero schema edits):

- **Docker, Dependencies & Runtime Diagnostics (`Dockerfile`, `pyproject.toml`, `src/hfor/cli.py`, `tests/test_smoke.py`)**:
  - Add `"transformers>=4.48.0,<6.0.0"` (Hugging Face Grounding DINO + SAM 2 support) and `"ultralytics>=8.3.0,<9.0.0"` (YOLO detection/OBB/seg + SAM 2 support) to `Dockerfile` (`deps`) and `pyproject.toml`.
  - Guard headless OpenCV in `Dockerfile` (`deps`): if `ultralytics` pulls `opencv-python`, uninstall `opencv-python` and force-reinstall `opencv-python-headless` (`--no-deps`) so `cv2` never fails with missing `libGL.so.1` on `python:3.11-slim`.
  - Add `YOLO_CONFIG_DIR="/tmp/.config/Ultralytics"` and `MPLCONFIGDIR="/tmp/.config/matplotlib"` alongside `TORCH_HOME` and `HF_HOME` in both `dev` and `runtime` stages of `Dockerfile` to preserve `read_only: true` hardening.
  - Extend `[[tool.mypy.overrides]]` in `pyproject.toml` to cover `["faiss", "timm", "timm.*", "torchvision", "torchvision.*", "transformers", "transformers.*", "ultralytics", "ultralytics.*"]`.
  - Add `transformers_version` and `ultralytics_version` fields to `HealthReport` in `src/hfor/cli.py`, resolved via `importlib.metadata.version(...)` (no eager top-level `import ultralytics` in `cli.py`, avoiding first-run settings stdout noise that would break JSON parsing of `hfor health`).

- **Canonical Localization Contracts (`src/hfor/localization/types.py`)**:
  - Frozen Pydantic v2 models and typed NumPy containers:
    - `LocalizationBackend(StrEnum)`: `"neural_fpn"`, `"gdino_sam2"`, `"yolo_sam2"`, `"oracle"`.
    - `DetectedRegion`: instance mask `(H, W)` `uint8` (`{0, 255}`), `region_id`, `class_label`, `role` (`"parent" | "child" | "unknown"`), `confidence`, `bbox`, `contour_points`, `pose`, optional `slot_hint`, `metadata`.
    - `CanonicalFrameTransform`: frozen Pydantic model holding `canvas_size`, `padding_ratio`, `source_pose`, `scale_factor`, `rotation_deg`, exact 2×3 `forward_matrix` and `inverse_matrix`, plus point/bbox projection helpers (`to_canonical_points`, `to_image_points`, `to_canonical_bbox`, `to_image_bbox`).
    - `CanonicalParentCrop`: aligned `(C, C, 3)` RGB crop, `(C, C)` binary `canonical_parent_mask`, `canonical_child_masks: dict[str, NDArray[np.uint8]]`, and `transform`.
    - `PatchTileSpec` / `PatchTile` / `PatchTileGrid`: multi-scale tile metadata (`tile_id`, `parent_node_id`, `scale_level`, `tile_size`, `stride`, `grid_row`, `grid_col`, `canonical_bbox`, `image_bbox`, `image_quad`, parent-normalized `relative_center` $\Delta p$, `parent_mask_coverage`, `overlapping_child_ids`, `primary_child_id`) paired with extracted RGB and mask patches for Phase 3 DINOv2/FAISS and Phase 4 JEPA/heatmaps.
    - `LocalizedObjectResult` and `SceneLocalizationResult` bundling `HierarchyGraph` v1.0.0, `CanonicalParentCrop`, `PatchTileGrid`, masks, backend, confidence, and latency.

- **Mask-to-Hierarchy Assembly Engine (`src/hfor/localization/hierarchy.py`)**:
  - `mask_to_contour_and_pose`: extract largest external contour (`>= 3` points), tight `BoundingBox`, normalized `OrientedPose`, and mask area from any binary mask.
  - `compute_mask_iou` and `compute_mask_containment` (`intersection / max(child_area, 1.0)`).
  - `resolve_parent_child_trees`: deduplicate near-identical masks (`mask_iou >= nms_iou_threshold`) and assign each non-root region to its smallest-area containing ancestor (`containment >= containment_threshold`), reconstructing multi-level depth-0 → depth-1 → depth-2 hierarchies and separating multiple parent assemblies in multi-object scenes.
  - `compute_relative_geometry`: exact mathematical parity with `src/hfor/datasets/generator.py` (`offset = rotate(child_center - parent_center, -parent_angle_deg) / sqrt(parent_area)`, `scale_ratio = sqrt(child_area / parent_area)`, `area_ratio = child_area / parent_area`, `orientation_delta_deg = normalize_angle_deg(child_angle_deg - parent_angle_deg)`).
  - `build_hierarchy_graph`: emit strictly validated `HierarchyGraph` (`schema_version = "1.0.0"`) with `canonical_frame=root.pose`, explicit `parent_id`/`child_ids`/`depth`, and localization metadata.

- **Pose Canonicalization & Parent-Frame Alignment (`src/hfor/localization/canonicalize.py`)**:
  - `CanonicalizeConfig` (`canvas_size=512`, `padding_ratio=0.15`, `border_mode`, `border_rgb`, `mask_background`, `refine_orientation_with_pca`).
  - `estimate_canonical_pose`: consistent major-axis `minAreaRect` normalization (`width >= height`, angle in `[-90, 90)`) with PCA/image-moment tie-breaking and optional child-centroid sign disambiguation to prevent random 180° flips on near-symmetric shapes.
  - `compute_canonical_transform`: analytical invertible 2×3 similarity transform (`forward_matrix` / `inverse_matrix`, round-trip error `< 1e-6` px).
  - `canonicalize_parent`: warps RGB image (`INTER_LINEAR` / `INTER_AREA`) and binary parent/child masks (`INTER_NEAREST`) into canonical square coordinates.
  - `project_canonical_heatmap_to_image`: warps a canonical `(C, C)` `float32` score/residual map back into `(H, W)` image space via `inverse_matrix` (ready for Phase 4 spatial residual heatmaps).

- **High-Resolution Multi-Scale Patch Tiling (`src/hfor/localization/tiling.py`)**:
  - `TilingConfig` (`scales=(64, 128)`, `stride_ratio=0.5`, `min_parent_coverage=0.25`, `child_overlap_threshold=0.10`, `output_tile_size=None`, `include_boundary_tiles=True`, `max_tiles_per_scale=None`).
  - `extract_multiscale_tiles`: generates overlapping sliding-window tiles strictly constrained to the canonical parent mask bounding region, computes normalized `relative_center` ($\Delta p$) and inverse-projected `image_quad`/`image_bbox`, and links every tile to overlapping child `node_id`s.
  - `reconstruct_tile_coverage_map`: builds a canonical-canvas `(C, C)` `float32` tile coverage count map to verify full parent coverage and support Phase 3/4 overlapping residual normalization.

- **Unified Localizer Orchestrator & 4 Pluggable Backends (`src/hfor/localization/`)**:
  - `src/hfor/localization/neural_localizer.py` (**`neural_fpn` — primary offline-trainable Pass 2 backend**):
    - Compact pure-PyTorch multi-scale Encoder-FPN segmentation & classification network (`HierarchicalMaskNet`, ~0.5–1.5M params, `< 300 MB` VRAM, CPU + CUDA/AMP parity) predicting 4 structural channels (`parent_fg`, `depth1_cutout`, `depth2_emblem`, `boundary_edge`) plus archetype logits (`octagonal_sign`, `circular_badge`, `rectangular_plate`).
    - `build_training_targets(graph)` converting Phase 1 `HierarchyGraph` ground truth into segmentation targets; deterministic `train_neural_localizer` (BCE + Dice + CrossEntropy, AdamW); portable `.pt` checkpoint persistence (`save_checkpoint`, `load_checkpoint`); and `NeuralFpnDetector` extracting parent and nested child `DetectedRegion` instances via boundary-aware connected components. Solves Pass 1 Gap #3 on cluttered/textured/low-contrast/multi-object scenes with zero external weight downloads.
  - `src/hfor/localization/gdino_sam2.py` (**`gdino_sam2` — Hugging Face `transformers` Grounding DINO + SAM 2 adapter**):
    - `GroundingDinoSam2Config` (defaults: `IDEA-Research/grounding-dino-tiny` + `facebook/sam2.1-hiera-tiny`, fp16/bf16 autocast on CUDA fitting within ~1.8 GB of the 8 GB RTX 4070 VRAM budget, `model_dir="/models"`, `local_files_only=True`).
    - `GroundingDinoSam2Detector`: two-stage promptable parent detection → SAM 2 parent mask refinement → parent-cropped child detection → SAM 2 child mask refinement mapped back to image coordinates, with injectable `box_detector_fn` / `mask_generator_fn` callables for 100% offline deterministic CPU unit testing.
  - `src/hfor/localization/yolo_sam2.py` (**`yolo_sam2` — Ultralytics YOLO + optional SAM 2 adapter**):
    - `YoloSam2Config` (`yolo_weights`, optional `sam2_weights`, `parent_class_names`, `child_class_names`, `conf_threshold`, `iou_threshold`, `imgsz=640`, `use_fp16_on_cuda=True`).
    - `YoloSam2Detector`: supports YOLO detect/OBB/seg outputs with optional Ultralytics SAM 2 box-prompted mask refinement from `/models:ro`, with injectable `yolo_runner` / `sam2_runner` callables for 100% offline deterministic CPU unit testing.
  - `src/hfor/localization/oracle.py` (**`oracle` — ground-truth / pre-segmented mask adapter**):
    - `OracleMaskDetector` wrapping ground-truth `HierarchyGraph` or pre-computed masks for geometry invariant testing and Phase 3/4 controlled ablation.
  - `src/hfor/localization/base.py`, `src/hfor/localization/__init__.py`, `src/hfor/__init__.py`:
    - `RegionDetector` protocol, `LocalizationPipelineConfig`, `HierarchicalLocalizer` (`localize_scene`, `localize_single`), `build_localizer` factory, and public exports.

- **CLI, Hardened Runtime Checks & Tests (`src/hfor/cli.py`, `Makefile`, `tests/test_localization.py`)**:
  - Add Typer `hfor localize train-fpn` and `hfor localize run` subcommands (`Annotated[..., typer.Option(...)]`).
  - Extend `verify-hardened` and `verify-hardened-gpu` in `Makefile` with a read-only `/data:ro` + `/models:ro` `hfor localize run` smoke check writing only to `/tmp`.
  - Add comprehensive CPU-deterministic tests in `tests/test_localization.py` covering dependency imports (`transformers`, `ultralytics`, headless `cv2`), hierarchy tree construction, canonicalization invertibility & pose invariance, multi-scale tiling coverage & child linkage, `HierarchicalMaskNet` training/checkpoint/inference (CPU + CUDA when available), `GroundingDinoSam2Detector` & `YoloSam2Detector` stubbed pipelines and `local_files_only` guards, `OracleMaskDetector`, and `hfor localize` CLI commands.
  - Verify full Docker gates on both WSL2 CPU (`make build && make check && make verify-hardened`) and Pop!_OS RTX 4070 CUDA (`make build-gpu && make check-gpu && make verify-hardened-gpu`), followed by Phase 2 closure docs.

### Out of Scope

- Modifying `HierarchyGraph` v1.0.0 wire schema (`src/hfor/schema/{graph,dataset}.py`).
- Downloading external Hugging Face or Ultralytics model weights during `docker build` or `pytest` (all external checkpoints mount via `/models:ro` or cache at runtime in `/tmp/.cache`).
- Dense self-supervised DINOv2 embeddings & FAISS nominal memory bank (`src/hfor/embeddings/`, `src/hfor/memory_bank/` — Phase 3).
- PyTorch JEPA latent predictor, fused anomaly scoring ($S_{\text{mem}} + S_{\text{JEPA}} + S_{\text{struct}}$), spatial residual heatmap overlays, and Pass 2 vs. Pass 1 cross-host benchmarks (`src/hfor/jepa/`, `src/hfor/anomaly/`, `src/hfor/viz/`, `src/hfor/benchmark/` — Phase 4).

---

## Key Design Contracts & Invariants

1. **Schema v1.0.0 Continuity & Geometric Parity**: Zero changes to `src/hfor/schema/`. Every localized `HierarchyGraph` passes strict Pydantic v2 tree validation and matches `src/hfor/datasets/generator.py` `RelativeGeometry` sign/scale conventions.
2. **Exact Invertible Canonicalization**: `CanonicalFrameTransform.forward_matrix` and `inverse_matrix` satisfy round-trip coordinate error `< 1e-6` px so Phase 4 spatial residual heatmaps map back onto original image coordinates with sub-pixel fidelity.
3. **100% Offline, Deterministic CPU Unit Testing**: `make test` performs zero network calls on WSL2 CPU. `NeuralFpnDetector` trains and infers fully offline, while `GroundingDinoSam2Detector` and `YoloSam2Detector` default to `local_files_only=True` and accept injectable model stubs for deterministic unit testing.
4. **8 GB RTX 4070 VRAM Budget Discipline**: All neural inference runs under `torch.inference_mode()` with optional fp16/bf16 autocast on CUDA (`HierarchicalMaskNet` `< 300 MB`, `grounding-dino-tiny` + `sam2.1-hiera-tiny` `~1.8 GB`).
5. **Hardened Read-Only Runtime Compatibility**: `YOLO_CONFIG_DIR`, `MPLCONFIGDIR`, `HF_HOME`, and `TORCH_HOME` route to `/tmp`, `/models` mounts `:ro`, headless `opencv-python-headless` is preserved, and all execution stays strictly inside Docker containers.

---

## Task Breakdown & Routing Table

- [x] `P2-T1` Add `transformers` & `ultralytics` with headless OpenCV guard, read-only cache envs, strict mypy overrides, and `HealthReport` metadata version checks | Agent: Main | Model: Tier 2 | Files: `Dockerfile`, `pyproject.toml`, `src/hfor/cli.py`, `tests/test_smoke.py` | Verify: `make build && make check`
- [x] `P2-T2` Implement Phase 2 localization Pydantic/dataclass contracts (`DetectedRegion`, `CanonicalFrameTransform`, `CanonicalParentCrop`, `PatchTileSpec`, `PatchTileGrid`, `SceneLocalizationResult`) | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/localization/types.py` | Verify: `make lint`
- [x] `P2-T3` Implement mask-to-contour/pose extraction, mask-IoU NMS, multi-level containment tree assembly, and `HierarchyGraph` v1.0.0 builder | Agent: Main | Model: Tier 1 | Files: `src/hfor/localization/hierarchy.py` | Verify: `make lint`
- [x] `P2-T4` Implement pose canonicalization (`minAreaRect` + PCA orientation disambiguation), invertible parent-frame affine warping, and canonical heatmap back-projection | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/localization/canonicalize.py` | Verify: `make lint`
- [x] `P2-T5` Implement high-resolution multi-scale patch tiling inside canonical parent masks, child-overlap linkage, normalized $\Delta p$ coordinates, and tile coverage map | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/localization/tiling.py` | Verify: `make lint`
- [x] `P2-T6` Implement compact PyTorch `HierarchicalMaskNet` (Encoder-FPN), ground-truth target builder, deterministic training/checkpointing loop, and `NeuralFpnDetector` | Agent: Main | Model: Tier 1 | Files: `src/hfor/localization/neural_localizer.py` | Verify: `make lint`
- [x] `P2-T7` Implement `GroundingDinoSam2Detector`, `YoloSam2Detector`, `OracleMaskDetector`, unified `HierarchicalLocalizer` orchestrator, and package exports | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/localization/gdino_sam2.py`, `src/hfor/localization/yolo_sam2.py`, `src/hfor/localization/oracle.py`, `src/hfor/localization/base.py`, `src/hfor/localization/__init__.py`, `src/hfor/__init__.py` | Verify: `make lint`
- [x] `P2-T8` Wire `hfor localize train-fpn` and `hfor localize run` Typer CLI subcommands and add hardened `/data:ro` + `/models:ro` localization smoke checks to `Makefile` | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/cli.py`, `Makefile` | Verify: `make lint`
- [x] `P2-T9` Add comprehensive offline CPU/GPU tests for imports, hierarchy reconstruction, canonicalization, tiling, FPN training/checkpointing, Grounding DINO + SAM 2 & YOLO + SAM 2 adapters, oracle backend, and CLI | Agent: Subagent | Model: Tier 2 | Files: `tests/test_localization.py` | Verify: `make lint && make test`
- [ ] `P2-T10` Verify local WSL2 CPU & remote Pop!_OS RTX 4070 CUDA builds/tests/hardened runtime checks, commit & push Phase 2 to `origin/secondpass`, and complete Phase 2 closure docs | Agent: Main | Model: Tier 2 | Files: `docs/master_plan.md`, `docs/architecture.md`, `docs/phases/phase_2/implementation_plan.md`, `docs/phases/phase_2/status.md` | Verify: `make build && make check && make verify-hardened` and `ssh bsa@192.168.1.181 "... make build-gpu && make check-gpu && make verify-hardened-gpu"`

---

## Risks & Dependencies

1. **`ultralytics` vs. Headless OpenCV (`libGL.so.1`)**: `ultralytics` declares `opencv-python` as a dependency, which can overwrite `opencv-python-headless` and cause `ImportError: libGL.so.1` inside `python:3.11-slim`. Mitigate in `Dockerfile` by uninstalling `opencv-python` if present and reinstalling `opencv-python-headless --no-deps`, then asserting clean `cv2`, `transformers`, and `ultralytics` imports in `tests/test_localization.py`.
2. **Ultralytics First-Run Stdout Noise & Read-Only Config Writes**: Importing `ultralytics` inside an ephemeral container attempts to write `~/.config/Ultralytics/settings.json` and may log a settings banner to stdout. Mitigate by setting `YOLO_CONFIG_DIR=/tmp/.config/Ultralytics` and `MPLCONFIGDIR=/tmp/.config/matplotlib`, using `importlib.metadata.version(...)` in `hfor health`, and lazy-importing `ultralytics` inside `yolo_sam2.py`.
3. **Hugging Face `transformers` SAM 2 API Compatibility**: `transformers` 4.5x / 5.x exposes Grounding DINO and SAM 2 via `AutoProcessor`, `AutoModelForZeroShotObjectDetection`, and `AutoModelForMaskGeneration` (or `Sam2Model` / `SamModel`). Guard model loading cleanly against installed `transformers` APIs and surface clear actionable errors when `local_files_only=True` weights are absent from `/models`.
4. **Pose Orientation Discontinuities on Symmetric Assemblies**: `cv2.minAreaRect` swaps width/height near 45°/90° and has 180° ambiguity on circles/octagons. Mitigate via normalized major-axis convention + PCA/moment disambiguation in `estimate_canonical_pose` and explicit angle/pose tests across rotations.
5. **8 GB RTX 4070 VRAM & CPU Test Latency**: Keep `HierarchicalMaskNet` compact (`< 300 MB` VRAM, fast few-epoch smoke training on CPU) and default promptable backends to tiny checkpoints (`grounding-dino-tiny`, `sam2.1-hiera-tiny`) under `torch.inference_mode()` + fp16/bf16 autocast on CUDA.
6. **Untracked Directory Preservation & Docker-Only Execution**: Preserve local `dev_12_17_2026/` and remote `Nested_FD_python_impl/` untouched; run all linting, typechecking, tests, and builds strictly inside Docker containers.
