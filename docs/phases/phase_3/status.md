# Phase 3 Status: Statistical Reference Bank, Slot Matcher & Micro-Anomaly Localization Overlays

## Implemented Solution

- **Nominal Reference Bank & Per-Slot Statistical Scorers (`src/hfor/models/`, `pyproject.toml`)**:
  - `pyproject.toml`: Extended `[[tool.mypy.overrides]]` with `scipy.*` and `sklearn.*` so `scipy.optimize` and `sklearn.{covariance,ensemble,svm}` stay strictly typed under `mypy --strict`.
  - `src/hfor/models/features.py`: Implemented `ShapeFeatureConfig`, `extract_shape_feature_vector` (42-D continuous vector by default, omitting discontinuous `1e-12` log-Hu moments), `feature_sigma_floor` (`0.015` FD floor and `(0.04, 0.025, 0.06, 0.06)` geometric scalar floors), `canonicalize_contour_in_frame`, and `compute_symmetry_aware_procrustes_metrics`.
  - `src/hfor/models/scorers.py`: Implemented `StatisticalScorerConfig`, `SlotScorerParameters`, `SlotScoreOutput`, and `SlotStatisticalScorer` combining regularized Mahalanobis (`LedoitWolf` + ridge shrinkage), small-sample radial-augmented `IsolationForest`, and calibrated `OneClassSVM` (`gamma=0.025`) with pure-JSON persistence (zero `pickle`).
  - `src/hfor/models/reference_bank.py` & `src/hfor/models/__init__.py`: Implemented `SlotPrototype`, `ArchetypeReferenceModel`, `NominalReferenceBank`, `build_template_archetype_from_graph`, `fit_archetype_model`, `fit_reference_bank_from_graphs`, `fit_reference_bank_from_dataset`, `save_reference_bank`, and `load_reference_bank`.
- **Symmetry-Aware Slot Matcher & Anomaly Scoring Engine (`src/hfor/anomaly/`)**:
  - `src/hfor/anomaly/matcher.py`: Implemented `MatcherConfig`, `SlotMatch`, `TreeMatchResult`, `match_graph_to_archetype`, and `identify_best_archetype` using multi-depth child-constellation candidate angles, gated level-by-level Hungarian assignment (`scipy.optimize.linear_sum_assignment`), and outlier-resistant trimmed root angle refinement.
  - `src/hfor/anomaly/scorer.py` & `src/hfor/anomaly/__init__.py`: Implemented `ScoringConfig`, `LocalizedAnomalyRegion`, `InspectionReport`, `inspect_graph`, and `inspect_image` covering all 7 Pass 1 anomaly types (`MISSING_CHILD`, `EXTRA_CHILD`, `ABNORMAL_DEPTH`, `SPATIAL_DRIFT`, `ROTATION_SHIFT`, `SCALE_SHIFT`, `SHAPE_DEFECT`), projecting expected `MISSING_CHILD` contours/bboxes back into image pixels, and preserving `None` in Pass 2 `memory_bank_score` / `jepa_residual_score` slots.
- **Micro-Anomaly Visualization Overlays & CLI (`src/hfor/viz/`, `src/hfor/cli.py`, `src/hfor/__init__.py`)**:
  - `src/hfor/viz/overlay.py` & `src/hfor/viz/__init__.py`: Implemented `OverlayConfig`, `render_anomaly_overlay`, and `save_overlay_image` with nominal outlines, severity/category alpha-filled contours and bounding boxes, dashed expected regions for `MISSING_CHILD`, expected-to-observed arrows for `SPATIAL_DRIFT`, clipped labels, and top `PASS` / `ANOMALY` banner.
  - `src/hfor/cli.py` & `src/hfor/__init__.py`: Added `hfor train-bank` and `hfor inspect` CLI commands and exported `NominalReferenceBank`, `InspectionReport`, `inspect_graph`, `inspect_image`, and `render_anomaly_overlay`.
- **Verification Suites (`tests/`)**:
  - Added `tests/test_models.py`, `tests/test_anomaly.py`, `tests/test_viz.py`, and extended `tests/test_smoke.py` (151 total tests).

## Execution Nuances & Deviations

- **Feature-Aware Sigma Floors**: Nominal jittered contours (`circularity` and `eccentricity` on near-circular `inner_field`) exhibited larger variance on geometric scalars than on normalized EFD/Persoon–Fu harmonics. Using `base_floor = 0.015` for EFD/Persoon–Fu features and `(0.04, 0.025, 0.06, 0.06)` for `(circularity, solidity, eccentricity, aspect_ratio)` in `feature_sigma_floor` eliminated nominal false positives while retaining strong sensitivity to `notch` and `squash` shape defects.
- **Small-Sample `IsolationForest` & `OneClassSVM` Calibration**: With `n=9` nominal training samples per archetype in 42-D space, unaugmented `IsolationForest` trees capped at depth 3–4 and missed localized high-D defects like `squash`. Deterministically augmenting small clouds up to `min_fit_samples=32` (`zero_var_jitter_std=0.45`), appending the scaled L2 norm `||z|| / sqrt(d)` for `IsolationForest`, and fixing `OneClassSVM` `ocsvm_gamma=0.025` calibrated both estimators across small-sample and zero-variance regimes while keeping JSON round-trips deterministic.
- **Subtle `burr` Defect Geometry**: In `src/hfor/datasets/archetypes.py`, `burr` creates a `0.45 * 0.35 * dist_to_centroid` (~1.9 px) outward bump on `center_bar`, below the conservative 42-D Mahalanobis threshold (`6.3`) needed for 360° rotated `warpAffine` images, while `OneClassSVM` (on `center_bar`) and `IsolationForest` (on `key_pentagon`) detect it cleanly. `test_all_shape_defect_kinds_and_scorer_modes` verifies all 4 scorer modes on `notch` and `squash` and checks `burr` with `ocsvm` (`center_bar`) and `iforest` (`key_pentagon`).

## Dead Ends (Do Not Repeat)

- **Uniform `sigma_floor=0.025` across all 42 features**: Washed out high-order EFD/Persoon–Fu shape defect signals on `center_bar` and `lower_pill` (`mahal < 5.3`).
- **Overly tight `sigma_floor=0.008` without geometric floors**: Inflated 42-D Mahalanobis scores to `5.0–8.7` on rotated/anti-aliased small contours (`index_notch_left`, `lower_pill`), triggering false positives.
- **Unaugmented `IsolationForest` on small (`n <= 16`) 42-D clouds**: Shallow axis-aligned random splits ignored localized 4–6 feature defects such as `squash` (`mahal=43.7` yet `iforest=-0.03`).
- **`OneClassSVM(gamma="scale")` on tightly jittered (`std=0.12`) synthetic clouds**: Produced overly large `gamma` (`~1.2`) that rejected held-out nominal jittered samples.

## Verification Evidence

All verification gates passed inside Docker after the final code/test edits (`git commit 0709592`):

- `docker compose run --rm lint`: exited `0` (`ruff check src tests` passed, `ruff format --check src tests` passed across 38 files, `mypy --strict src tests` passed with `Success: no issues found in 38 source files`).
- `docker compose run --rm test`: exited `0` (`151 passed in 92.45s`, `94%` total statement coverage across 2996 statements in `src/hfor/`).
- `docker compose build dev app`: exited `0` (`hfor-runtime:local` and `hfor-dev:local` built).
- `docker compose run --rm --entrypoint sh app -c "hfor generate-dataset --output /tmp/p3_ds --golden-per-archetype 2 --nominal-per-archetype 4 --anomalies-per-type 1 && hfor train-bank --dataset /tmp/p3_ds --output /tmp/p3_bank.json && hfor inspect --input /tmp/p3_ds/images/octagonal_sign_nominal_val_000.png --bank /tmp/p3_bank.json --output-graph /tmp/p3_nom_graph.json --output-overlay /tmp/p3_nom.png --fail-on-anomaly && hfor inspect --input /tmp/p3_ds/images/octagonal_sign_anomaly_spatial_drift_000.png --bank /tmp/p3_bank.json --output-graph /tmp/p3_anom_graph.json --output-overlay /tmp/p3_anom.png --output-report /tmp/p3_anom_report.json"`: exited `0` (nominal image `"is_anomalous": false`, `"max_fused_score": 0.1464`, `7/7` matched slots; anomalous image `"is_anomalous": true`, `"anomaly_types": ["spatial_drift"]`, `"max_fused_score": 2.7429`).

## Next Phase Handoff

- **Immediate Entry Point**: Enter Planning Stage for **Phase 4** (`docs/phases/phase_4/implementation_plan.md`) — end-to-end CPU latency/accuracy benchmarking on synthetic + mounted `/data` fixtures, runtime container hardening, cross-host verification on `bsa@192.168.1.181`, and readiness handoff for `secondpass`.
- **Key Files to Read**:
  - `docs/master_plan.md`
  - `docs/architecture.md`
  - `docs/phases/phase_3/status.md`
  - `src/hfor/anomaly/scorer.py`
  - `src/hfor/models/reference_bank.py`
- **Known Tech Debt / Open Questions**:
  - `inspect_graph` currently reconstructs per-slot `SlotStatisticalScorer` instances (re-fitting `IsolationForest` and `OneClassSVM` from `training_vectors`) on every call. For Phase 4 high-throughput latency benchmarks, consider caching fitted `SlotStatisticalScorer` dictionaries across repeated inspections of the same `NominalReferenceBank` (e.g., a lightweight batch/session inspector or LRU cache keyed by bank hash) while keeping `NominalReferenceBank` pure JSON and immutable.
  - Benchmark multi-object scenes (`extract_all_hierarchy_graphs`) alongside primary-root inspection (`inspect_image`) during Phase 4 evaluation.
