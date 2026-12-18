# Phase 2 Status: Neural Parent/Child Localization, Pose Canonicalization & High-Res Patch Tiling

## Implemented Solution

- **Docker Dependencies, Headless OpenCV Guard & Health Diagnostics (`Dockerfile`, `pyproject.toml`, `src/hfor/cli.py`, `tests/test_smoke.py`)**:
  - Added `"transformers>=4.48.0,<6.0.0"` (`5.27.1`) and `"ultralytics>=8.3.0,<9.0.0"` (`8.4.248`) to `Dockerfile` (`deps`) and `pyproject.toml`, guarded with an explicit `opencv-python` removal + `opencv-python-headless` (`4.14.0`) `--force-reinstall --no-deps` step, and routed `YOLO_CONFIG_DIR` / `MPLCONFIGDIR` to `/tmp/.config/...` in `dev` and `runtime`.
  - Extended `[[tool.mypy.overrides]]` for `timm.*`, `torchvision.*`, `transformers.*`, and `ultralytics.*`, and added `transformers_version` and `ultralytics_version` to `HealthReport` via `importlib.metadata.version(...)`.
- **Canonical Localization Contracts & Hierarchy Engine (`src/hfor/localization/types.py`, `src/hfor/localization/hierarchy.py`)**:
  - Defined `LocalizationBackend`, `DetectedRegion`, `CanonicalFrameTransform` (exact invertible 2×3 `forward_matrix` / `inverse_matrix` and point/bbox/quad projection methods), `CanonicalParentCrop`, `PatchTileSpec`, `PatchTile`, `PatchTileGrid`, `LocalizedObjectResult`, and `SceneLocalizationResult`.
  - Implemented `mask_to_contour_and_pose`, `compute_mask_iou`, `compute_mask_containment`, `deduplicate_regions_nms`, `resolve_parent_child_trees` (multi-level containment trees separating multi-object scenes), `compute_relative_geometry` (exact parity with `src/hfor/datasets/generator.py`), and `build_hierarchy_graph` emitting `HierarchyGraph` v1.0.0.
- **Pose Canonicalization & Multi-Scale Patch Tiling (`src/hfor/localization/canonicalize.py`, `src/hfor/localization/tiling.py`)**:
  - Implemented `estimate_canonical_pose` (normalized `minAreaRect` + PCA orientation refinement + child-centroid 180° disambiguation), `compute_canonical_transform`, `canonicalize_parent`, and `project_canonical_heatmap_to_image` for Phase 4 back-projection.
  - Implemented `extract_multiscale_tiles` and `reconstruct_tile_coverage_map` producing parent-masked overlapping tiles with normalized `relative_center` ($\Delta p$), child overlap linkage (`overlapping_child_ids`, `primary_child_id`), and `image_quad` / `image_bbox` projections.
- **Pluggable 4-Backend Localizer & CLI (`src/hfor/localization/neural_localizer.py`, `gdino_sam2.py`, `yolo_sam2.py`, `oracle.py`, `base.py`, `__init__.py`, `src/hfor/__init__.py`, `src/hfor/cli.py`, `Makefile`)**:
  - Implemented compact PyTorch `HierarchicalMaskNet` (Encoder-FPN + archetype head), `build_training_targets`, deterministic `train_neural_localizer` (BCE + soft Dice + CrossEntropy, AdamW + CUDA AMP), `weights_only=True` checkpointing (`save_checkpoint`, `load_checkpoint`), and `NeuralFpnDetector`.
  - Implemented two-stage `GroundingDinoSam2Detector`, `YoloSam2Detector`, `OracleMaskDetector`, `HierarchicalLocalizer`, and `build_localizer`, wired `hfor localize train-fpn` and `hfor localize run` CLI subcommands, and extended `verify-hardened` / `verify-hardened-gpu` with `/data:ro` + `/models:ro` localization checks.
- **Tests (`tests/test_localization.py`, `tests/test_smoke.py`)**:
  - Added 8 comprehensive localization tests covering headless `cv2`/`transformers`/`ultralytics` imports, oracle tree reconstruction & NMS, multi-object scene separation, canonicalization invertibility (`< 1e-6` px) & rotation invariance (`IoU > 0.90`), multi-scale tiling coverage & child linkage, FPN training/checkpointing/inference, stubbed Grounding DINO + SAM 2 and YOLO + SAM 2 pipelines + `local_files_only=True` errors, and `hfor localize` CLI commands.

## Execution Nuances & Deviations

- **Depth-0 Perimeter Isolation in `build_training_targets` (`src/hfor/localization/neural_localizer.py`)**: Channel 3 (`boundary_edge`) records morphological gradients for `depth == 0` nodes rather than all nodes, and `_extract_components` applies `np.maximum(boundary_map - 0.25, 0.0)` with a `65%` foreground-preservation fallback so internal child edges and low-confidence boundary noise do not carve holes inside parent masks.
- **Root Class Preservation in `OracleMaskDetector` (`src/hfor/localization/oracle.py`)**: Root regions (`node.parent_id is None`) inherit `graph.object_class` (e.g. `"octagonal_sign"`) rather than the internal slot `class_label` (`"sign_body"`), ensuring localized `HierarchyGraph.object_class` matches across `oracle`, `neural_fpn`, and `yolo_sam2` backends.
- **`mypy --strict` Dynamic Import Pattern (`gdino_sam2.py`, `yolo_sam2.py`, `neural_localizer.py`)**: Used explicit `Any`-typed module/class bindings (`ultralytics_mod: Any = ultralytics`, `processor_cls: Any = AutoProcessor`, `scaled_loss: Any = scaler.scale(loss)`) to satisfy both `mypy --strict` (`no-untyped-call` / `attr-defined`) and Ruff (`B009` disallowing constant `getattr`).

## Dead Ends (Do Not Repeat)

- **Flat binary square heatmap for peak back-projection tests (`tests/test_localization.py`)**: A flat `5x5` block of `1.0`s ties under bilinear warping and causes `np.argmax` to select the top-left corner (`2.0` px offset); use a smooth Gaussian peak centered at the canonical point.
- **Top-level `import ultralytics` in `src/hfor/cli.py`**: Triggers Ultralytics settings initialization/logging; keep `importlib.metadata.version("ultralytics")` in `collect_health_report()` and lazy-import `ultralytics` inside `yolo_sam2.py` so `hfor health` emits pure JSON.

## Verification Evidence

All build, lint, typecheck, test, CUDA smoke, and hardened runtime gates passed inside Docker on both hosts:

- **Local WSL2 CPU Host (`12 vCPU`, commit `b8963bb`)**:
  - `make build-app`: exited `0` (`hfor-p2-runtime:local` built).
  - `make check`: exited `0` (`All checks passed!`, `25 files already formatted`, `Success: no issues found in 25 source files`, `27 passed in 15.03s`, `87%` coverage across `3161` statements, `hfor health` `"status": "ok"` on `cpu` reporting `transformers_version: "5.27.1"`, `ultralytics_version: "8.4.248"`, `opencv_version: "4.14.0"`).
  - `make verify-hardened`: exited `0` (verified read-only `/app`, `/data:ro` `hfor dataset inspect`, `hfor localize train-fpn`, and `/data:ro` + `/models:ro` `hfor localize run --backend neural_fpn` writing only to `/tmp/vh_loc_out` inside hardened `app`).
- **Remote Pop!_OS GPU Host (`bsa@192.168.1.181`, `NVIDIA GeForce RTX 4070 Laptop GPU`, commit `b8963bb`)**:
  - `make build-gpu`: exited `0` (`hfor-p2-gpu-dev:local` and `hfor-p2-gpu-runtime:local` built cleanly).
  - `make check-gpu`: exited `0` (`All checks passed!`, `25 files already formatted`, `Success: no issues found in 25 source files`, `27 passed in 12.53s`, `87%` coverage, `hfor health --require-cuda` `"status": "ok"` on `cuda:0`, `torch_version: "2.14.1+cu126"`, `NVIDIA GeForce RTX 4070 Laptop GPU`, `7805` MB total VRAM).
  - `make verify-hardened-gpu`: exited `0` (verified CUDA health, read-only `/app`, `/data:ro` dataset inspect, and `/data:ro` + `/models:ro` `hfor localize run` inside hardened `app`).
  - **CUDA FPN Train + Localize Smoke (`dev` GPU container)**: `train_neural_localizer` (`epochs=8`, `256x256`, `cuda:0`) ran in `1.09s` with `peak_vram_mb = 233.28 MB` and `HierarchicalLocalizer` localized `object_count = 1`.

## Next Phase Handoff

- **Immediate Entry Point**: Enter Planning Stage for **Phase 3** (`docs/phases/phase_3/implementation_plan.md`) — implement `src/hfor/embeddings/` (`timm` DINOv2 dense node/patch embeddings + `EmbeddingRef` population) and `src/hfor/memory_bank/` (per-slot FAISS nominal memory bank & $S_{\text{mem}}$ scoring inside canonicalized parent frames and multi-scale `PatchTileGrid`s).
- **Key Files to Read**:
  - `docs/master_plan.md`
  - `docs/architecture.md`
  - `docs/phases/phase_2/status.md`
  - `src/hfor/schema/graph.py` (`EmbeddingRef`, `StatisticalScores`, `HierarchyNode`)
  - `src/hfor/localization/types.py` (`CanonicalParentCrop`, `PatchTileGrid`, `LocalizedObjectResult`)
  - `src/hfor/localization/base.py` (`HierarchicalLocalizer`)
- **Known Tech Debt / Open Questions**:
  - Phase 3 DINOv2 feature extraction (`timm` `vit_small_patch14_dinov2` / `vit_base_patch14_dinov2`) must support offline/stubbed CPU testing for `make test` while caching or loading weights cleanly via `/models:ro` or `TORCH_HOME=/tmp/.cache/torch` in hardened `runtime`.
  - Phase 2 `gdino_sam2` and `yolo_sam2` real-weight inference paths are verified via import/error-guard/stub tests; if pretrained weights are mounted under `/models:ro` in Phase 4 benchmarking, run an end-to-end real-checkpoint smoke test on the RTX 4070 host.
