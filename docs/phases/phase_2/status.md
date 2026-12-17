# Phase 2 Status: Classical Extraction Core (`RETR_TREE`, Pose Canonicalization & Vectorized FDs)

## Implemented Solution

- **Vectorized Shape Descriptors & Procrustes Alignment (`src/hfor/descriptors/`)**:
  - `src/hfor/descriptors/contour_utils.py`: Implemented `as_contour_xy`, `signed_polygon_area`, `ensure_ccw`, and `resample_contour` to normalize OpenCV `(N, 1, 2)` / `(N, 2)` / `Point2D` contours into deduplicated, counter-clockwise `float64` polygons uniformly resampled by arc length.
  - `src/hfor/descriptors/efd.py`: Implemented vectorized Kuhl & Giardina (1982) Elliptic Fourier Descriptors (`compute_efd_dc_locus`, `compute_efd_matrix`, `reconstruct_from_efd`) plus `compute_efd_invariants` using harmonic $2\times 2$ singular values normalized by $\sigma_{1,1}$ (length `2 * harmonics - 1`) to remain pose- and starting-point-invariant without $\theta_1$ phase degeneracy on circles or regular polygons.
  - `src/hfor/descriptors/persoon_fu.py`: Implemented vectorized Persoon–Fu complex FFT descriptors (`compute_persoon_fu_spectrum`, `compute_persoon_fu`, `persoon_fu_distance`) over resampled CCW contours retaining both positive and negative harmonics (`[-1, +2, -2, ..., +K, -K]`) normalized by $|Z[1]|$.
  - `src/hfor/descriptors/geometric.py`: Implemented version-independent `normalized_min_area_rect` (`width >= height`, major-axis `angle_deg in [-90, 90)` with `< 2%` near-square tie-breaking) and `compute_geometric_features` (`area`, `perimeter`, `circularity`, `solidity`, `eccentricity`, `aspect_ratio`, and 7 log-compressed Hu moments).
  - `src/hfor/descriptors/procrustes.py`: Implemented FFT-accelerated $O(N \log N)$ cyclic-shift 2D similarity Procrustes alignment (`procrustes_align`, `ProcrustesResult`).
  - `src/hfor/descriptors/payload.py` & `src/hfor/descriptors/__init__.py`: Implemented `DescriptorConfig` and `compute_descriptor_payload` producing complete `DescriptorPayload` vectors (default 49-D `raw_vector`).
- **Classical Extraction, Filtering & Canonicalization (`src/hfor/extraction/`)**:
  - `src/hfor/extraction/preprocess.py`: Implemented `PreprocessConfig`, `PreprocessResult`, `to_grayscale_uint8`, and `preprocess_image` supporting `otsu`, `fixed`, `adaptive`, and `canny` (with morphological closing), Gaussian blur, morphological open/close cleanup, and automatic 1-px border polarity inversion.
  - `src/hfor/extraction/contour_tree.py`: Implemented `ContourTreeConfig`, `ContourNode`, `ContourTree`, and `extract_contour_trees` extracting `cv2.RETR_TREE` hierarchies, pruning noise specks (`min_contour_area`, `min_perimeter`, optional `max_depth`), and collapsing concentric duplicate border contours (`area_ratio >= 0.85`, `bbox_iou >= 0.80`, `centroid_dist_ratio <= 0.08`) by re-parenting children upward.
  - `src/hfor/extraction/canonicalize.py`: Implemented `CanonicalizationConfig`, `normalize_angle_deg`, `compute_oriented_pose`, `canonicalize_parent_pose` (`"min_area_rect"` and `"procrustes"` modes), `compute_relative_geometry`, and `warp_to_canonical_frame` via `cv2.warpAffine`.
  - `src/hfor/extraction/pipeline.py` & `src/hfor/extraction/__init__.py`: Implemented `ExtractionConfig`, `extract_all_hierarchy_graphs`, and `extract_hierarchy_graph` emitting validated `HierarchyGraph` instances.
- **CLI, Exports & Test Suites**:
  - `src/hfor/cli.py` & `src/hfor/__init__.py`: Added `hfor extract` CLI command (`--input`, `--output`, `--method`, `--harmonics`, `--concentric-filter/--no-concentric-filter`, `--object-class`) and exported `extract_hierarchy_graph` / `extract_all_hierarchy_graphs`.
  - `tests/test_descriptors.py`, `tests/test_extraction.py`, `tests/test_smoke.py`: Added 42 new tests (84 total) covering contour normalization, EFD/Persoon–Fu/geometric pose invariances, shape-defect sensitivity, FFT Procrustes alignment, `clean()` and `nominal_jitter()` golden extraction across all 3 archetypes, all 18 anomaly combinations, concentric border collapsing, speck pruning, polarity auto-inversion, affine canonical warping, multi-object extraction, and `hfor extract` CLI verification.

## Execution Nuances & Deviations

- **Hu Moment Noise Floor (`1e-12` vs `1e-30`)**: In `src/hfor/descriptors/geometric.py`, theoretical zero Hu moments (`hu[2..6]`) on symmetric shapes such as rectangles and regular pentagons evaluate to `~1e-17` after `float32` OpenCV moment rounding when rotated. Using `1e-30` converted `1e-17` noise into `-17.0` spikes; raising the floor to `abs(fval) > 1e-12` preserves genuine asymmetric moments while keeping symmetric shapes at `0.0`.
- **Re-checked `pyproject.toml` Mypy Overrides**: `scipy.*` and `sklearn.*` were not needed in Phase 2 (numpy FFT and OpenCV/NumPy covered all Phase 2 descriptors), so `pyproject.toml` retains `module = ["scipy", "sklearn"]` cleanly without unused-override notes. Phase 3 will extend `pyproject.toml` overrides when `sklearn.*` submodules are imported.
- **Bright-on-Dark `adaptive` Thresholding Parameters**: Under `cv2.THRESH_BINARY`, `cv2.adaptiveThreshold` evaluates `src > mean - C`; positive `adaptive_c=5.0` maps flat dark backgrounds to `255`. Tests for bright-on-dark `adaptive` segmentation pass `PreprocessConfig(method="adaptive", adaptive_block_size=151, adaptive_c=-5.0)`.

## Dead Ends (Do Not Repeat)

- **Comparing `procrustes_align(rolled, base)` directly against `base` when `base` was pre-resampled**: `procrustes_align` resamples both `source` and `target` internally via `resample_contour`, so passing an already-resampled `base` rounds corners a second time and shifts boundary sample coordinates slightly. Compare `res.aligned_source` against `resample_contour(base, num_points=64)` or pass unresampled raw polygons.
- **Using `1e-30` as the zero-moment floor for log Hu moments on `float32` OpenCV contours**: Produces spurious `±17` values under rotation on symmetric contours; keep `1e-12` or higher.

## Verification Evidence

All verification gates passed inside Docker after the final code edit:

- `docker compose run --rm lint`: exited `0` (`ruff check src tests` passed, `ruff format --check src tests` passed across 26 files, `mypy --strict src tests` passed with `Success: no issues found in 26 source files`).
- `docker compose run --rm test`: exited `0` (`84 passed in 2.99s`, `94%` total statement coverage across 1768 statements in `src/hfor/`).
- `docker compose build dev app`: exited `0` (`hfor-runtime:local` and `hfor-dev:local` built).
- `docker compose run --rm --entrypoint sh app -c "hfor generate-dataset --output /tmp/p2_verify --golden-per-archetype 1 --nominal-per-archetype 1 --anomalies-per-type 1 && hfor extract --input /tmp/p2_verify/images/octagonal_sign_golden_000.png --output /tmp/p2_verify/out_graph.json"`: exited `0` (`"status": "ok"`, `"node_count": 7`, `"max_depth": 2`, `"preprocess_method": "otsu"`, `"collapsed_concentric_count": 0`).
- `git status -sb`: confirmed clean workspace with zero stray cache or temporary files (`dev_12_17_2026/` untouched and ignored).

## Next Phase Handoff

- **Immediate Entry Point**: Enter Planning Stage for **Phase 3** (`docs/phases/phase_3/implementation_plan.md`) — implement the nominal statistical reference bank (`src/hfor/models/`: Mahalanobis, Isolation Forest, One-Class SVM via `scikit-learn`), hierarchical slot matcher & structural/geometric delta scoring (`src/hfor/anomaly/`), pixel/contour anomaly overlay renderer (`src/hfor/viz/`), and end-to-end CLI anomaly scoring/inspection.
- **Key Files to Read**:
  - `docs/master_plan.md`
  - `docs/architecture.md`
  - `docs/phases/phase_2/status.md`
  - `src/hfor/schema/graph.py`
  - `src/hfor/extraction/pipeline.py`
- **Known Tech Debt / Open Questions**:
  - `extract_hierarchy_graph` assigns structural default `node_id` (`node_0`, `node_1`, ...) and `class_label` (`parent_contour`, `child_cutout`, `child_island`) with `slot_id=None`. Phase 3's slot matcher must align extracted trees against golden archetype prototypes (`slot_id` assignment, handling `missing_child` and `extra_child` structurally) before computing per-slot statistical anomaly scores.
  - Rotational symmetry on regular polygons (`octagonal_sign` 8-fold / near-square `minAreaRect` tie-breaking, `circular_badge` 64-gon circle) means Phase 3's slot matcher should resolve parent rotational alignment via child-constellation or multi-angle / Procrustes matching rather than assuming a single `minAreaRect` angle uniquely aligns symmetric parents.
  - Add `sklearn.*` (and `scipy.*` if used) overrides in `pyproject.toml` when Phase 3 imports `scikit-learn` submodules under `mypy --strict`.
