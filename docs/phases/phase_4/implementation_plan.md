# Phase 4 Implementation Plan: PyTorch JEPA Latent Predictor, Fused Micro-Anomaly Scoring, Residual Heatmaps & Cross-Host Benchmarks

## Objective & Scope

### In Scope

Build the final Pass 2 (`secondpass`) inference, visualization, and evaluation modules — `src/hfor/jepa/`, `src/hfor/anomaly/`, `src/hfor/viz/`, and `src/hfor/benchmark/` — to deliver end-to-end hierarchical micro-anomaly detection, attribution, pixel-accurate spatial residual heatmaps, and cross-host Pass 2 vs. Pass 1 benchmarks while preserving 100% wire compatibility with the frozen `HierarchyGraph` (`schema_version = "1.0.0"`) contract in `src/hfor/schema/` (zero schema edits, zero new third-party dependencies):

- **JEPA Contracts & Configuration (`src/hfor/jepa/types.py`)**:
  - Frozen Pydantic v2 configuration and result models:
    - `JepaPredictorArch(StrEnum)`: `"transformer"` (default lightweight cross-attention set predictor) and `"mlp"` (pooled-context residual MLP).
    - `JepaConfig`: `arch="transformer"`, `embedding_dim` (inferred from encoder/bundle), `hidden_dim=256`, `num_heads=4`, `num_layers=2`, `ffn_dim=512`, `pos_encoding_freqs=8`, `dropout=0.10`, `normalize_output=True`, `predictor_name="hfor_jepa_v1"`, `device="auto"`, `use_fp16_on_cuda=True`.
    - `JepaTrainConfig`: `epochs=120`, `batch_size=32`, `learning_rate=2e-3`, `weight_decay=1e-2`, `smooth_l1_weight=1.0`, `cosine_weight=1.0`, `vicreg_var_weight=0.05`, `vicreg_cov_weight=0.01`, `input_noise_std=0.015`, `val_fraction=0.25`, `calibration_quantile=0.99`, `threshold_margin=1.30`, `min_calibration_scale=0.02`, `seed=42`, `device="auto"`.
    - `JepaTrainMetrics`, `JepaSlotCalibration` (reusing `CalibrationStats` from `hfor.memory_bank.types`), `NodeJepaScore`, `ObjectJepaScoreResult`, and `JepaManifest`.

- **PyTorch JEPA Latent Predictor, Training & Scoring (`src/hfor/jepa/predictor.py`, `__init__.py`)**:
  - `HierarchicalJepaPredictor(nn.Module)`:
    - Maps $(z_{\text{parent}}, \{z_{\text{context}}^{(j)}, \Delta p^{(j)}\}_{j \neq i}, \Delta p^{(i)}, d^{(i)}, c_{\text{arch}}) \rightarrow \hat{z}_{\text{child}}^{(i)}$ in latent embedding space.
    - Uses multi-frequency sinusoidal Fourier positional encodings of parent-normalized relative coordinates $\Delta p = (\Delta x, \Delta y)$ plus normalized hierarchy depth $d$ and learned archetype embeddings so the predictor works identically on both explicit `slot_id` (oracle) and `slot_id=None` (neural localizer) graphs.
    - In `"transformer"` mode, aggregates context tokens (parent + all sibling/non-target nodes in the same assembly) via cross-attention queried by $(z_{\text{parent}}, \text{pos}(\Delta p^{(i)}, d^{(i)}, c_{\text{arch}}))$, predicting the exact colorway-, material-, and motif-consistent target child embedding $\hat{z}_{\text{child}}^{(i)}$.
  - `compute_jepa_loss(pred, target, *, config)`: combines Smooth-$L_1$, cosine distance $(1 - \cos(\hat{z}, z))$, and VICReg variance + covariance regularization on $\hat{z}$ to prevent latent mean-collapse across multi-colorway nominal assemblies.
  - `train_jepa_predictor(train_bundles, *, val_bundles=None, jepa_config=None, train_config=None) -> tuple[JepaPredictorRunner, JepaTrainMetrics]`:
    - Trains exclusively on anomaly-free nominal `ObjectEmbeddingBundle`s using AdamW + cosine annealing LR + Gaussian latent jitter (`input_noise_std`) for generalization across unseen lighting/texture seeds.
    - Calibrates per-archetype per-slot (and per-depth fallback) `CalibrationStats` using explicit `val_bundles` when provided, or a deterministic out-of-sample holdout calibration split (`val_fraction=0.25` when `>= 4` nominal samples per archetype) prior to final refit so unseen nominal assemblies maintain near-zero FPR while `JEPA_CONTEXT_MISMATCH` (`colorway_mismatch`, `material_mismatch`, `motif_swap`) spikes cleanly above `1.0`.
  - `JepaPredictorRunner`:
    - `score_bundle(bundle, *, canonical_crop=None, image_size=None) -> ObjectJepaScoreResult`: computes per-child `l2_residual = ||z - z_hat||_2`, `cosine_distance = 1 - cos(z, z_hat)`, calibrated `jepa_residual_score` ($S_{\text{JEPA}}$), `context_node_ids`, canonical `(C, C)` `canonical_jepa_map` painted over `canonical_child_masks`, and image-space `image_jepa_map` via `project_canonical_heatmap_to_image`.
    - `attach_residuals_to_graph(graph, score_result, *, include_predicted_ref=False) -> HierarchyGraph`: populates `HierarchyNode.jepa_residual` (`JepaResidual`) and `StatisticalScores.jepa_residual_score` non-destructively.
    - `save(output_dir: Path)` / `load(jepa_dir: Path, *, device="auto")`: persists `jepa_manifest.json` + `jepa_predictor.pt` (`weights_only=True` safe) and loads strictly read-only from `/models:ro`.

- **Structural Hierarchy Delta ($S_{\text{struct}}$) (`src/hfor/anomaly/types.py`, `src/hfor/anomaly/structural.py`)**:
  - `StructuralConfig`, `SlotStructuralPrototype`, `NodeStructuralScore`, `MissingSlotDetection`, and `ObjectStructuralScoreResult`.
  - `NominalStructuralModel`:
    - Fitted from nominal `HierarchyGraph`s (and optional `CanonicalParentCrop`s) per `object_class` using zero-SciPy geometric slot clustering/matching (supporting both explicit `slot_id` and `slot_id=None` neural outputs).
    - Models expected slot presence rate, parent-slot topology, depth, relative offset `(dx, dy)`, `scale_ratio`, `area_ratio`, geometric shape invariants (`solidity`, `circularity`, `aspect_ratio`), and a **72-bin canonical contour radial profile** $r(\theta)$ around each node's centroid in the parent's canonical frame.
    - Uses circular cross-correlation between observed and nominal radial profiles to decouple:
      - `ROTATION_SHIFT`: exact shift angle $\Delta\theta^*$ (cleanly handles 3-fold triangles `upper_emblem`, 4-fold stars `core_star`, 5-fold pentagons `key_pentagon`, and ignores genuinely isotropic circles where `std(r)/mean(r) < 0.03`), while keeping rotation-aligned profile L2 low.
      - `SHAPE_DEFECT`: rotation-aligned radial profile L2 + solidity/circularity/aspect-ratio delta (cleanly catches `notch`, `burr`, `squash` without confusing them with `ROTATION_SHIFT`).
    - Detects and emits calibrated `AnomalyFlag`s for `MISSING_CHILD` (with analytical expected image-space bounding box reconstructed via parent pose/scale inverse for IoU/center-hit localization), `EXTRA_CHILD`, `ABNORMAL_DEPTH`, `SPATIAL_DRIFT`, `ROTATION_SHIFT`, `SCALE_SHIFT`, and `SHAPE_DEFECT`.
    - Pure JSON `save(path)` / `load(path)` persistence.

- **Fused Micro-Anomaly Scorer & Unified Pass 2 Pipeline (`src/hfor/anomaly/scorer.py`, `pipeline.py`, `__init__.py`)**:
  - `FusedScorerConfig`: `w_mem=0.40`, `w_jepa=0.35`, `w_struct=0.25`, `fused_threshold=0.85`, `mem_trigger=1.0`, `jepa_trigger=1.0`, `struct_trigger=1.0`, `jepa_dominant_ratio=1.15`, `subtle_upper=1.35`, `moderate_upper=2.20`.
  - `FusedAnomalyScorer`:
    - Combines calibrated $(S_{\text{mem}}, S_{\text{JEPA}}, S_{\text{struct}})$ per node using the blueprint equation $S_{\text{total}}^{(i)} = w_{\text{mem}} S_{\text{mem}}^{(i)} + w_{\text{jepa}} S_{\text{JEPA}}^{(i)} + w_{\text{struct}} S_{\text{struct}}^{(i)}$ while guarding against single-modality dilution by triggering on `fused >= fused_threshold` OR any individual calibrated modality exceeding its trigger (`>= 1.0`).
    - Performs structured primary failure-mode attribution (`AnomalyFlag` on offending nodes + `HierarchyGraph.anomaly_summary` + `is_anomalous=True`): structural geometry flags when $S_{\text{struct}}$ triggers (with JEPA override when a `motif_swap` causes dominant contextual residual), `JEPA_CONTEXT_MISMATCH` when $S_{\text{JEPA}}$ triggers/dominates without pure localized scratch/stain, and `APPEARANCE_DEFECT` when $S_{\text{mem}}$ (especially foreground sub-patch/tile distance) triggers.
    - Populates `StatisticalScores` (`memory_bank_score`, `jepa_residual_score`, `structural_delta_score`, `fused_anomaly_score`), `EmbeddingRef`, `JepaResidual`, and `anomaly_flags` on a validated `HierarchyGraph` v1.0.0.
    - Synthesizes unified canonical `(C, C)` `canonical_fused_map` and image-space `(H, W)` `image_fused_map` from $S_{\text{mem}}$, $S_{\text{JEPA}}$, and structural anomaly masks.
  - `Pass2AnomalyPipeline`: end-to-end facade (`fit_from_localized`, `inspect_localized`, `inspect_image`, `save(model_dir)`, `load(model_dir)`) packaging localization, embeddings, FAISS memory bank, JEPA predictor, structural model, and fused scorer into one read-only-loadable `/models:ro` directory.

- **Spatial Residual Heatmaps & Bounding-Box Overlays (`src/hfor/viz/types.py`, `overlay.py`, `__init__.py`)**:
  - Pure OpenCV + NumPy RGB-internal visualization (zero `matplotlib` dependency; RGB->BGR conversion isolated to `save_overlay_rgb`):
    - `OverlayConfig`: colormap (`turbo`, `inferno`, `jet`, `hot`), alpha, score threshold/vmax, parent/child/label/legend/colorbar toggles, parent mask clipping.
    - `score_map_to_rgb_heatmap(score_map, *, config)`
    - `render_object_overlay(image_rgb, fused_result, *, config)`: parent-masked threshold-weighted residual heatmap, color-coded parent contours, anomalous child boxes + missing-slot dashed boxes + primary failure mode & score badges.
    - `render_scene_overlay(image_rgb, fused_results, *, config)`: multi-object scene overlay composition.
    - `render_canonical_diagnostic_panel(localized, fused_result, *, config)`: 4-panel horizontal canonical diagnostic strip (`Canonical RGB | S_mem | S_JEPA | Fused Overlay`).
    - `save_overlay_rgb(overlay_rgb, path)`.

- **Pass 2 vs. Pass 1 Cross-Host Evaluation Suite (`src/hfor/benchmark/types.py`, `runner.py`, `__init__.py`)**:
  - Frozen Pydantic `BenchmarkConfig`, `PerAnomalyMetrics`, `SplitBenchmarkResult`, `MultiObjectBenchmarkResult`, `ModalityAblationRow`, `LatencyTelemetry`, `Pass1BaselineComparison`, and `BenchmarkReport`.
  - Embedded verified Pass 1 cross-host baseline metrics from `docs/research/secondpass_handoff.md` for direct side-by-side comparison.
  - Modes: `synthetic` (disjoint `train_seed=42`, `eval_seed=1042` covering all 8 Pass 1 + Pass 2 anomaly types under `nominal_textured`), `stress` (`cluttered_stress` heavy clutter/blur/low-contrast Pass 1 gap benchmark), `multi_object` (cluttered multi-object scenes), `dataset` (mounted `/data:ro` evaluation), and `all`.
  - Tracks TPR, FPR, Precision, F1, Archetype Accuracy, Nominal Slot Recall, per-anomaly Detection / Exact Type / IoU Hit (`>= 0.25`) / Center Hit / Mean IoU, stage latency breakdown (ms & FPS), and peak CUDA VRAM MB when on GPU.
  - Modality ablation table comparing `S_mem only` vs. `S_JEPA only` vs. `S_struct only` vs. `Fused (S_mem + S_JEPA + S_struct)` across Pass 1 geometric, `APPEARANCE_DEFECT`, and `JEPA_CONTEXT_MISMATCH` categories.
  - Exports both `benchmark_report.json` and human-readable `benchmark_report.md`.

- **CLI, Exports, Hardened Runtime Checks & Tests (`src/hfor/__init__.py`, `src/hfor/cli.py`, `Makefile`, `tests/test_jepa.py`, `tests/test_anomaly.py`, `tests/test_viz.py`, `tests/test_benchmark.py`)**:
  - Add Typer CLI subcommands (`Annotated[..., typer.Option(...)]`):
    - `hfor jepa train` and `hfor jepa score`
    - `hfor pipeline build` (trains/fits unified Pass 2 bundle into `--output-dir`)
    - `hfor inspect` (runs end-to-end fused inspection + writes `HierarchyGraph` v1.0.0 JSON, residual overlay PNG, and optional diagnostic panel PNG)
    - `hfor benchmark` (`--mode synthetic|stress|multi_object|dataset|all`, `--backend`, `--encoder`, `--data-dir`, `--output-dir`, `--ablation/--no-ablation`, `--device`)
  - Extend `verify-hardened` and `verify-hardened-gpu` in `Makefile` to build a unified Pass 2 pipeline in `dev` and run `hfor inspect` and `hfor benchmark --mode dataset --data-dir /data` inside hardened `read_only: true` `app` (`/data:ro`, `/models:ro`, output to `/tmp`), plus add `benchmark` and `benchmark-gpu` Makefile targets.
  - Add deterministic unit and integration tests across `tests/test_jepa.py`, `tests/test_anomaly.py`, `tests/test_viz.py`, and `tests/test_benchmark.py`.
  - Run full Docker build, lint, `mypy --strict`, pytest, hardened runtime checks, and Pass 2 benchmarks on both WSL2 CPU and Pop!_OS RTX 4070 GPU (`bsa@192.168.1.181`), then close Phase 4 docs.

### Out of Scope

- Modifying `HierarchyGraph` v1.0.0 wire schema (`src/hfor/schema/{graph,dataset}.py`).
- Adding new PyPI/Docker dependencies (no `scipy`, `matplotlib`, or `faiss-gpu`; use existing `torch`, `timm`, `faiss-cpu`, `opencv-python-headless`, `numpy`, `pydantic`, `typer`).
- Downloading external pretrained weights during `docker build` or `pytest`.
- Modifying `firstpass`, `master`, or `core` branches, or touching untracked `dev_12_17_2026/` / remote `Nested_FD_python_impl/`.

---

## Key Design Contracts & Invariants

1. **Schema v1.0.0 Continuity**: Zero edits to `src/hfor/schema/`. Every inspected object emits a strictly validated `HierarchyGraph` (`schema_version = "1.0.0"`) populating `EmbeddingRef`, `JepaResidual`, `StatisticalScores` (`memory_bank_score`, `jepa_residual_score`, `structural_delta_score`, `fused_anomaly_score`), `anomaly_flags`, `is_anomalous`, and `anomaly_summary`.
2. **True Contextual JEPA Generalization (Anti-Overfitting Calibration)**: `train_jepa_predictor` regularizes with weight decay, dropout, and latent input jitter, and calibrates residual thresholds on held-out / out-of-sample nominal samples so unseen nominal assemblies stay below `1.0` while `JEPA_CONTEXT_MISMATCH` (`colorway_mismatch`, `material_mismatch`, `motif_swap`) triggers strongly even when multi-colorway $S_{\text{mem}}$ alone is low.
3. **Symmetry-Aware Geometric Separation (`ROTATION_SHIFT` vs. `SHAPE_DEFECT`)**: Canonical 72-bin contour radial profiles with circular cross-correlation cleanly detect `ROTATION_SHIFT` on 3-fold (`upper_emblem`), 4-fold (`core_star`), and 5-fold (`key_pentagon`) emblems while leaving rotation-aligned shape distance near zero, and automatically treat genuine circles as rotationally isotropic.
4. **Non-Diluting Score Fusion**: `fused_anomaly_score` strictly computes $w_{\text{mem}} S_{\text{mem}} + w_{\text{jepa}} S_{\text{JEPA}} + w_{\text{struct}} S_{\text{struct}}$, while anomaly flagging triggers on `fused >= fused_threshold` OR any individual calibrated modality exceeding `1.0`, preserving sensitivity to subtle single-modality micro-defects.
5. **RGB Internal Convention & Hardened Read-Only Runtime**: `src/hfor/viz/` operates strictly on `(H, W, 3)` `uint8` RGB arrays with OpenCV BGR conversion isolated to file I/O (`save_overlay_rgb`). Saved Pass 2 pipeline bundles load strictly read-only from `/models:ro` inside hardened `app` (`read_only: true`, `cap_drop: [ALL]`), and all commands execute exclusively inside Docker containers.

---

## Task Breakdown & Routing Table

- [x] `P4-T1` Implement JEPA Pydantic configuration, calibration, score, and manifest contracts (`JepaPredictorArch`, `JepaConfig`, `JepaTrainConfig`, `JepaTrainMetrics`, `NodeJepaScore`, `ObjectJepaScoreResult`, `JepaManifest`) | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/jepa/types.py` | Verify: `make lint`
- [x] `P4-T2` Implement PyTorch `HierarchicalJepaPredictor` (Transformer cross-attention + MLP modes, Fourier $\Delta p$ encoding, Smooth-$L_1$ + Cosine + VICReg loss), `train_jepa_predictor` (out-of-sample calibration, CPU/CUDA parity), `JepaPredictorRunner` ($S_{\text{JEPA}}$ scoring, canonical/image maps, `JepaResidual` attachment, read-only-safe `save`/`load`), and package exports | Agent: Main | Model: Tier 1 | Files: `src/hfor/jepa/predictor.py`, `src/hfor/jepa/__init__.py` | Verify: `make lint`
- [x] `P4-T3` Implement structural hierarchy delta models and `NominalStructuralModel` (zero-SciPy slot matching, 72-bin canonical contour radial profile cross-correlation for `ROTATION_SHIFT` vs. `SHAPE_DEFECT`, `MISSING_CHILD` expected bbox inverse projection, `EXTRA_CHILD`/`ABNORMAL_DEPTH`/`SPATIAL_DRIFT`/`SCALE_SHIFT`, JSON persistence) | Agent: Main | Model: Tier 1 | Files: `src/hfor/anomaly/types.py`, `src/hfor/anomaly/structural.py` | Verify: `make lint`
- [x] `P4-T4` Implement `FusedAnomalyScorer` ($S_{\text{total}} = w_1 S_{\text{mem}} + w_2 S_{\text{JEPA}} + w_3 S_{\text{struct}}$, modality trigger guard, primary failure-mode `AnomalyFlag` attribution, unified canonical/image residual maps, `HierarchyGraph` attachment) and `Pass2AnomalyPipeline` (`fit`/`inspect`/`save`/`load`) | Agent: Main | Model: Tier 1 | Files: `src/hfor/anomaly/scorer.py`, `src/hfor/anomaly/pipeline.py`, `src/hfor/anomaly/__init__.py` | Verify: `make lint`
- [x] `P4-T5` Implement pure-OpenCV RGB-internal spatial residual heatmap & bounding-box overlays (`OverlayConfig`, `score_map_to_rgb_heatmap`, `render_object_overlay`, `render_scene_overlay`, `render_canonical_diagnostic_panel`, `save_overlay_rgb`) | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/viz/types.py`, `src/hfor/viz/overlay.py`, `src/hfor/viz/__init__.py` | Verify: `make lint`
- [x] `P4-T6` Implement Pass 2 vs. Pass 1 cross-host benchmark suite (`synthetic`, `stress`, `multi_object`, `dataset`, `all`, modality ablation, latency & CUDA VRAM telemetry, Pass 1 baseline comparison, JSON & Markdown report writers) | Agent: Main | Model: Tier 1 | Files: `src/hfor/benchmark/types.py`, `src/hfor/benchmark/runner.py`, `src/hfor/benchmark/__init__.py` | Verify: `make lint`
- [x] `P4-T7` Export Phase 4 public APIs in `src/hfor/__init__.py`, wire Typer CLI commands (`jepa train|score`, `pipeline build`, `inspect`, `benchmark`), and extend `Makefile` hardened runtime & benchmark targets | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/__init__.py`, `src/hfor/cli.py`, `Makefile` | Verify: `make lint`
- [x] `P4-T8` Add comprehensive offline CPU/CUDA unit & integration tests for `src/hfor/jepa/` and `src/hfor/anomaly/` (JEPA convergence, VICReg loss, checkpoint parity, `JEPA_CONTEXT_MISMATCH` modes, all 6 Pass 1 structural anomaly types, `APPEARANCE_DEFECT`, fused attribution, `HierarchyGraph` v1.0.0 validity, `Pass2AnomalyPipeline` + `neural_fpn`) | Agent: Subagent | Model: Tier 2 | Files: `tests/test_jepa.py`, `tests/test_anomaly.py` | Verify: `make lint && make test`
- [x] `P4-T9` Add tests for `src/hfor/viz/`, `src/hfor/benchmark/`, and Phase 4 CLI commands (`jepa`, `pipeline`, `inspect`, `benchmark`) | Agent: Subagent | Model: Tier 2 | Files: `tests/test_viz.py`, `tests/test_benchmark.py` | Verify: `make lint && make test`
- [x] `P4-T10` Execute full Docker build, lint, `mypy --strict`, test, hardened runtime checks, and Pass 2 vs. Pass 1 benchmarks on both local WSL2 CPU and remote Pop!_OS RTX 4070 GPU (`bsa@192.168.1.181`), update global/closure docs, and commit & push `secondpass` | Agent: Main | Model: Tier 2 | Files: `docs/master_plan.md`, `docs/architecture.md`, `docs/phases/phase_4/implementation_plan.md`, `docs/phases/phase_4/status.md` | Verify: `make build-app && make check && make verify-hardened && make benchmark` and `ssh bsa@192.168.1.181 "... make build-gpu && make check-gpu && make verify-hardened-gpu && make benchmark-gpu"`

---

## Risks & Dependencies

1. **JEPA Calibration Overfitting on Small Nominal Splits**: Calibrating JEPA residual thresholds on training residuals causes artificially low thresholds and false positives on unseen nominal seeds. Mitigate by supporting explicit validation bundles (`val_bundles`) and defaulting to deterministic holdout/out-of-sample calibration (`val_fraction=0.25`) plus latent input noise regularization and `min_calibration_scale`.
2. **Multi-Colorway Coverage During JEPA & Bank Fitting**: Each archetype defines 3 nominal colorways (`randomize_colorway=True`); if a colorway is absent from training samples, an unseen nominal colorway will trigger both $S_{\text{mem}}$ and $S_{\text{JEPA}}$. Mitigate in benchmark and test fixtures by sampling enough nominal training instances per archetype (or cycling colorways across training splits) so all nominal colorways are represented.
3. **Symmetry & `minAreaRect` Angle Ambiguity on Regular Polygons/Stars**: `ROTATION_SHIFT` targets are a 3-fold triangle (`upper_emblem`), 4-fold star (`core_star`), and 5-fold pentagon (`key_pentagon`), where `minAreaRect` aspect ratios are ~`1.0`. Mitigate by computing orientation shift and shape residual from a 72-bin canonical contour radial profile via circular cross-correlation rather than `minAreaRect` angle alone.
4. **Modality Attribution Collisions (`motif_swap`, `shape_defect`, `rotation_shift`)**: Geometric anomalies can also elevate $S_{\text{mem}}$ and $S_{\text{JEPA}}$, while `motif_swap` (`JEPA_CONTEXT_MISMATCH`) alters both shape and appearance. Mitigate with clear, deterministic attribution priority rules in `FusedAnomalyScorer` (geometric flags take precedence for pure geometric defects; dominant $S_{\text{JEPA}}$ takes precedence for contextual mismatches; $S_{\text{mem}}$ sub-patch/tile spikes attribute `APPEARANCE_DEFECT`).
5. **`torch.load(..., weights_only=True)` & Strict Typing**: Keep all PyTorch checkpoints pure tensor `state_dict`s paired with Pydantic JSON manifests so checkpoints load cleanly with `weights_only=True` under `mypy --strict` and hardened read-only mounts (`/models:ro`).
6. **CPU vs. GPU Benchmark Runtime Budget**: Keep default `pytest` cases fast (`< 90s` total on CPU) by using compact `image_size=256`, `canvas_size=128` or `256`, and moderate JEPA epochs in unit tests, while `hfor benchmark` defaults to full-resolution evaluation with explicit timing/VRAM telemetry on both WSL2 CPU and RTX 4070 CUDA.
