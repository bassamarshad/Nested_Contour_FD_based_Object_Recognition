# Phase 3 Implementation Plan: Statistical Reference Bank, Slot Matcher & Micro-Anomaly Localization Overlays

## Objective & Scope

**Objective**: Build the Pass 1 statistical reference bank (`src/hfor/models/`), rotational-symmetry-aware hierarchical slot matcher & anomaly scoring engine (`src/hfor/anomaly/`), pixel/contour micro-anomaly overlay renderer (`src/hfor/viz/`), and end-to-end CLI inference workflow (`hfor train-bank`, `hfor inspect`), verified against nominal jittered splits and all 18 synthetic micro-anomaly scenarios inside Docker.

**In-Scope**:
- **Mypy Overrides (`pyproject.toml`)**:
  - Extend `[[tool.mypy.overrides]]` from `["scipy", "sklearn"]` to `["scipy", "scipy.*", "sklearn", "sklearn.*"]` so `scipy.optimize` and `sklearn.{covariance,ensemble,svm}` submodules pass `mypy --strict`.
- **Nominal Reference Bank & Per-Slot Statistical Scorers (`src/hfor/models/`)**:
  - `features.py`: `ShapeFeatureConfig` and `extract_shape_feature_vector(node, config)` extracting the smooth, continuous, pose-invariant 42-D shape vector (`efd_coefficients` + `persoon_fu` + `circularity`, `solidity`, `eccentricity`, `aspect_ratio`, with optional `include_hu_moments: bool = False` to prevent discontinuous `1e-12` log-Hu spikes on symmetric shapes).
  - `scorers.py`: `StatisticalScorerConfig`, `SlotScorerParameters` (pure Pydantic JSON-serializable state), and `SlotStatisticalScorer` combining:
    - Regularized **Mahalanobis distance** (`sklearn.covariance.LedoitWolf` + ridge floor on variance-floored standardized features, with clean small-sample / zero-variance fallback).
    - **Isolation Forest** (`sklearn.ensemble.IsolationForest`, fixed `random_state`, negated `decision_function` so higher = more anomalous).
    - **One-Class SVM** (`sklearn.svm.OneClassSVM`, RBF kernel, negated `decision_function` so higher = more anomalous).
    - Zero-`pickle` pure JSON persistence: stores standardized parameters, precision matrix, calibrated thresholds, and compact nominal training vectors for fast deterministic estimator refit on load.
  - `reference_bank.py`: `SlotPrototype`, `ArchetypeReferenceModel`, and `NominalReferenceBank` supporting both labeled dataset training (`fit_from_dataset` aligning real extracted trees to canonical blueprint `slot_id`s) and unlabeled golden-image training (`fit_from_graphs`), plus `save_reference_bank` / `load_reference_bank`.
- **Hierarchical Slot Matcher & Micro-Anomaly Scoring (`src/hfor/anomaly/`)**:
  - `matcher.py`: `MatcherConfig`, `SlotMatch`, `TreeMatchResult`, `match_graph_to_archetype`, and `identify_best_archetype`:
    - Resolves rotational symmetry on regular polygons and circles (`octagonal_sign` 8-fold, `circular_badge` $SO(2)$, `rectangular_plate` 2-fold) via multi-depth child-constellation alignment rather than relying on `minAreaRect` root angle alone.
    - Generates exact candidate root angles from off-center node pairs across all depths + `minAreaRect` 90° multiples + coarse angular grid fallback; solves top-down level-by-level assignment via `scipy.optimize.linear_sum_assignment` (Hungarian algorithm) with unmatched gating (`max_match_cost`) so extra children do not steal missing slots; refines root angle $\theta^*$ via outlier-resistant circular median / trimmed mean so a single drifted child cannot bias the root frame.
    - Identifies structural deltas: `missing_slots`, `extra_node_ids`, and `abnormal_depth_node_ids`.
  - `scorer.py`: `ScoringConfig`, `LocalizedAnomalyRegion`, `InspectionReport`, `inspect_graph`, and `inspect_image`:
    - Populates canonical `slot_id`, `class_label`, `StatisticalScores` (`mahalanobis_distance`, `isolation_forest_score`, `ocsvm_score`, `structural_delta_score`, `fused_anomaly_score`; Pass 2 slots `memory_bank_score` / `jepa_residual_score` left `None`), node `anomaly_flags`, and graph `is_anomalous` / `anomaly_summary`.
    - Detects all 7 Pass 1 anomaly categories:
      1. `MISSING_CHILD` (attached to matched parent + projected expected pixel contour & bounding box in `localized_regions`).
      2. `EXTRA_CHILD` (attached to unmatched observed node + observed contour/bbox).
      3. `ABNORMAL_DEPTH` (observed node exceeding prototype subtree/tree depth).
      4. `SPATIAL_DRIFT` (root-aligned, parent-scale-normalized offset deviation with calibrated floor + nominal variance threshold).
      5. `SCALE_SHIFT` (relative `scale_ratio` deviation with calibrated floor so notch/burr shape defects do not falsely fire scale shift).
      6. `ROTATION_SHIFT` (symmetry-aware FFT Procrustes minimal rotation angle $\Delta\theta_{\min}$ over near-optimal cyclic correlation peaks paired with zero-rotation disparity gain $d_0 - d_{\text{rot}}$, seamlessly handling $n$-fold polygons, stars, rectangles, and circles without false positives).
      7. `SHAPE_DEFECT` (per-slot statistical consensus across Mahalanobis, Isolation Forest, One-Class SVM, and rotation-free Procrustes disparity, with configurable `shape_scorer_mode`: `"consensus" | "mahalanobis" | "iforest" | "ocsvm"`).
- **Micro-Anomaly Visualization Overlays (`src/hfor/viz/`)**:
  - `overlay.py`: `OverlayConfig`, `render_anomaly_overlay`, and `save_overlay_image` (pure OpenCV + NumPy):
    - Renders nominal contours softly, alpha-highlights anomalous contours/bboxes by severity and category, draws dashed expected contours & bboxes for `MISSING_CHILD` regions, draws expected-to-observed drift arrows for `SPATIAL_DRIFT`, places clipped callout labels (`slot_id`, anomaly type, score/delta), and renders a top status banner (`PASS` / `ANOMALY`).
- **CLI & Top-Level Exports (`src/hfor/cli.py`, `src/hfor/__init__.py`)**:
  - Add `hfor train-bank` (`--dataset`, `--output`, `--splits`, `--method`, `--harmonics`) and `hfor inspect` (`--input`, `--bank`, `--object-class`, `--output-graph`, `--output-overlay`, `--output-report`, `--fail-on-anomaly/--no-fail-on-anomaly`).
  - Export `NominalReferenceBank`, `InspectionReport`, `inspect_graph`, `inspect_image`, and `render_anomaly_overlay` from `hfor`.
- **Verification Suite (`tests/test_models.py`, `tests/test_anomaly.py`, `tests/test_viz.py`, `tests/test_smoke.py`)**:
  - Unit and end-to-end tests covering statistical scorers, small-sample/zero-variance stability, JSON bank serialization, 360° rotational-symmetry-invariant archetype recognition and slot matching, zero false positives on held-out `nominal_val` jittered samples, 100% detection and localization across all 18 synthetic anomaly combinations (both `clean()` and `nominal_jitter()`), all 3 `shape_defect` kinds (`notch`, `burr`, `squash`), `ABNORMAL_DEPTH`, overlay rendering, and CLI pipelines inside Docker.

**Out-of-Scope**:
- End-to-end CPU latency/throughput benchmarking harness, `/data` fixture sweeps, and remote host (`bsa@192.168.1.181`) Docker runtime verification (scheduled for Phase 4).
- Pass 2 neural detectors, dense visual embeddings (`timm`/`transformers`), FAISS memory banks, and PyTorch JEPA predictors (`secondpass`).

---

## Task Breakdown & Routing Table

- [x] **P3-1: Implement shape feature extractor, statistical scorers (Mahalanobis, IForest, OCSVM) & JSON-serializable `NominalReferenceBank` (`src/hfor/models/`, `pyproject.toml`)** | Agent: Main | Model: Tier 1 | Files: `pyproject.toml`, `src/hfor/models/__init__.py`, `src/hfor/models/features.py`, `src/hfor/models/scorers.py`, `src/hfor/models/reference_bank.py` | Verify: `docker compose run --rm lint`
- [x] **P3-2: Implement symmetry-aware hierarchical slot matcher & multi-archetype recognizer (`src/hfor/anomaly/matcher.py`)** | Agent: Main | Model: Tier 1 | Files: `src/hfor/anomaly/matcher.py` | Verify: `docker compose run --rm lint`
- [x] **P3-3: Implement structural/geometric delta scoring, symmetry-aware FFT Procrustes rotation check & end-to-end `inspect_graph`/`inspect_image` pipeline (`src/hfor/anomaly/scorer.py`, `__init__.py`)** | Agent: Main | Model: Tier 1 | Files: `src/hfor/anomaly/scorer.py`, `src/hfor/anomaly/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P3-4: Implement pure-OpenCV pixel/contour micro-anomaly overlay renderer (`src/hfor/viz/`)** | Agent: Main | Model: Tier 2 | Files: `src/hfor/viz/__init__.py`, `src/hfor/viz/overlay.py` | Verify: `docker compose run --rm lint`
- [x] **P3-5: Add `hfor train-bank` and `hfor inspect` CLI commands & update top-level package exports** | Agent: Main | Model: Tier 2 | Files: `src/hfor/cli.py`, `src/hfor/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P3-6: Write comprehensive test suites for reference bank, slot matching, all 18 anomaly scenarios, overlays & CLI** | Agent: Main | Model: Tier 2 | Files: `tests/test_models.py`, `tests/test_anomaly.py`, `tests/test_viz.py`, `tests/test_smoke.py` | Verify: `docker compose run --rm lint && docker compose run --rm test`
- [x] **P3-7: Rebuild Docker images, verify runtime `generate-dataset` -> `train-bank` -> `inspect` end-to-end & commit Milestone 3** | Agent: Main | Model: Tier 2 | Files: `hfor-dev:local`, `hfor-runtime:local` | Verify: `docker compose build dev app` & runtime CLI pipeline exits 0 with valid JSON + PNG overlay and clean workspace
- [ ] **P3-8: Close Phase 3 (`architecture.md`, `master_plan.md`, `implementation_plan.md`, `status.md`), commit & push `firstpass`** | Agent: Main | Model: Tier 1 | Files: `docs/architecture.md`, `docs/master_plan.md`, `docs/phases/phase_3/implementation_plan.md`, `docs/phases/phase_3/status.md` | Verify: `git status -sb` clean, `docker compose run --rm lint`, `docker compose run --rm test`, `git push origin firstpass` exit 0

---

## Risks & Dependencies

1. **Parent & Child Rotational Symmetry Ambiguity**: `octagonal_sign` has 8-fold outer symmetry and 2-fold depth-1 symmetry (broken only at depth 2 by triangle vs. diamond), `circular_badge` has continuous $SO(2)$ outer symmetry, and `rectangular_plate` has 2-fold outer + depth-1 symmetry (broken at depth 2). Mitigated by solving global root orientation across **all depths simultaneously** via child-constellation candidate angles and Hungarian assignment, and measuring child rotation via symmetry-aware FFT Procrustes cyclic correlation peaks rather than raw `minAreaRect` angle differences.
2. **Small-Sample / Zero-Variance Nominal Regime ($n \ll d$)**: Clean golden splits (`RenderConfig.clean()`) produce near-identical feature vectors across samples, causing singular sample covariance matrices for Mahalanobis distance and degenerate boundaries for Isolation Forest / One-Class SVM. Mitigated by per-feature variance flooring (`sigma_floor`), `LedoitWolf` shrinkage + ridge regularization, and deterministic micro-jitter augmentation fallback when training matrices have zero variance.
3. **Discontinuous Higher-Order Log Hu Moments on Symmetric Shapes**: In `geometric.py`, theoretical zero Hu moments (`hu[2..6]`) snap to `0.0` below `1e-12` and jump to `±11` under tiny noise perturbations. Mitigated by using the smooth 42-D descriptor vector (`efd_coefficients + persoon_fu + circularity/solidity/eccentricity/aspect_ratio`) by default in `src/hfor/models/features.py` (with `include_hu_moments=False` configurable).
4. **Root-Angle Bias Under `SPATIAL_DRIFT`**: An unweighted least-squares root-angle estimate could be pulled by a single drifted child, creating secondary drift errors on nominal siblings. Mitigated by refining $\theta^*$ with an outlier-resistant circular median / trimmed mean over matched off-center nodes.
5. **Cross-Triggering Between `SCALE_SHIFT` and `SHAPE_DEFECT`**: A `notch`/`burr` slightly alters contour area (~2–5% linear scale) while a `0.68x` `SCALE_SHIFT` introduces mild raster quantization changes. Mitigated by separating geometric scale-shift floor (`>= 10%`) from statistical shape-defect thresholds (`sigma_floor` + rotation-free Procrustes disparity floor) and validating all 18 anomaly combinations under both `clean()` and `nominal_jitter()` renders.
6. **Strict Typing & Docker-Only Execution**: All `scipy.*` / `sklearn.*` imports must stay strictly typed under `mypy --strict` via `pyproject.toml` overrides, and every lint, test, build, and CLI command must execute solely inside Docker containers.
