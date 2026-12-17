# Phase 2 Implementation Plan: Classical Extraction Core (`RETR_TREE`, Pose Canonicalization & Vectorized FDs)

## Objective & Scope

**Objective**: Implement the classical computer-vision extraction core (`src/hfor/extraction/`) and vectorized shape descriptor suite (`src/hfor/descriptors/`) that convert raw grayscale/color assembly images into fully populated, pose-canonicalized `HierarchyGraph` instances verified against both crisp (`RenderConfig.clean()`) and perturbed (`RenderConfig.nominal_jitter()`) synthetic splits inside Docker.

**In-Scope**:
- **Image Preprocessing (`src/hfor/extraction/preprocess.py`)**:
  - Strictly typed `PreprocessConfig` (`frozen=True, extra="forbid"`): grayscale conversion (`uint8`), optional mild Gaussian/median denoising, binary/edge segmentation (`otsu`, `adaptive`, `fixed`, `canny` with optional morphological close), optional gentle morphological open/close cleanup, and automatic border-polarity detection (`invert: bool | None = None`, ensuring foreground objects are bright `255` on dark `0` background).
  - Returns a structured `PreprocessResult` (grayscale image, binary mask, effective threshold/polarity metadata) without merging concentric `RETR_TREE` contours across both `clean()` and `nominal_jitter()` datasets.
- **`RETR_TREE` Contour Tree Builder & Concentric Border Filtering (`src/hfor/extraction/contour_tree.py`)**:
  - Extract full OpenCV `cv2.findContours(..., cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)` hierarchy (`[next, prev, first_child, parent]`) into a typed intermediate `ContourNode` / `ContourTree` representation with standardized counter-clockwise (positive signed area) contour orientation so foreground borders and inner cutouts yield consistent shape descriptors.
  - Configurable `ContourTreeConfig` (`min_contour_area`, `min_perimeter`, `max_depth`, and concentric border filter thresholds `concentric_filter_enabled`, `concentric_min_area_ratio=0.85`, `concentric_min_bbox_iou=0.80`, `concentric_max_centroid_dist_ratio=0.08`).
  - Prune noise specks below `min_contour_area` / `min_perimeter` and collapse duplicate concentric inner-stroke contours (e.g., Canny/thin-border double edges) by **re-parenting their children** directly to the outer contour so nesting depth is preserved rather than artificially inflated, while leaving legitimate structural cutouts (e.g. `octagonal_sign` `0.46`, `circular_badge` `0.41`, `rectangular_plate` `0.32` area ratios) untouched.
  - Support extracting all valid root trees sorted by root area descending (`extract_contour_trees`) and selecting the primary root object.
- **Parent Pose Canonicalization & Relative Geometry (`src/hfor/extraction/canonicalize.py`)**:
  - Version-independent `compute_oriented_pose(contour)` deriving normalized `OrientedPose` (`width >= height`, major-axis `angle_deg` in `[-90, 90)` computed from `cv2.boxPoints(cv2.minAreaRect(...))` with deterministic tie-breaking near-square shapes and spatial-moment centroid).
  - `CanonicalizationConfig` and `canonicalize_parent_pose(...)` supporting `"min_area_rect"` mode and `"procrustes"` reference-contour mode, plus `warp_to_canonical_frame(image, pose, output_size)` using `cv2.warpAffine` to emit canonicalized parent crops.
  - `compute_relative_geometry(...)` implementing the exact Phase 1 contract (`offset` rotated into parent canonical frame and normalized by `sqrt(parent_area)`, `scale_ratio = sqrt(child_area / parent_area)`, `orientation_delta_deg`, `area_ratio = child_area / parent_area`).
- **Vectorized Shape Descriptors & Procrustes Alignment (`src/hfor/descriptors/`)**:
  - `contour_utils.py`: `as_contour_xy`, `signed_polygon_area`, `ensure_ccw`, and vectorized uniform arc-length closed-contour resampling (`resample_contour`).
  - `efd.py`: Fully vectorized Kuhl & Giardina (1982) Elliptic Fourier Descriptors (`compute_efd_matrix`, `reconstruct_from_efd`, and `compute_efd_invariants` using harmonic $2\times 2$ singular values / signed minor-major semi-axes normalized by the fundamental semi-major axis so invariants stay strictly invariant to translation, scale, rotation, and starting point even on circular/regular-polygon shapes where $\theta_1$ is degenerate).
  - `persoon_fu.py`: Vectorized Persoon–Fu (1977) complex FFT descriptors (`compute_persoon_fu`, `persoon_fu_distance`) over uniformly arc-length-resampled CCW contours, retaining both negative and positive harmonics (`[-1, +2, -2, ..., +K, -K]`) normalized by the fundamental `|Z[1]|` so polygon-dominant negative frequencies and ellipticity are preserved.
  - `geometric.py`: `compute_geometric_features` populating `GeometricFeatures` (`area`, `perimeter`, `circularity`, `solidity`, `eccentricity` from central-moment inertia eigenvalues, `aspect_ratio` from normalized `minAreaRect`, and 7 log-compressed Hu moments).
  - `procrustes.py`: Fast $O(N \log N)$ FFT-accelerated cyclic-shift 2D Procrustes alignment (`procrustes_align`, `ProcrustesResult`) finding globally optimal starting point, rotation, isotropic scale, translation, and Procrustes disparity between closed contours.
  - `payload.py`: `DescriptorConfig` and `compute_descriptor_payload` populating `DescriptorPayload` (`efd_coefficients`, `persoon_fu`, `geometric_moments`, and strictly pose-invariant `raw_vector`).
- **End-to-End Extraction Pipeline & CLI (`src/hfor/extraction/pipeline.py`, `src/hfor/cli.py`)**:
  - `ExtractionConfig`, `extract_hierarchy_graph`, and `extract_all_hierarchy_graphs` combining preprocessing, `RETR_TREE` + concentric filtering, pose canonicalization, relative geometry, and full descriptor payloads into validated `HierarchyGraph` outputs.
  - Add `hfor extract` CLI command in `src/hfor/cli.py` (accepting `--input`, optional `--output`, `--method`, `--harmonics`, `--no-concentric-filter`) and update `pyproject.toml` mypy overrides for `scipy.*` / `sklearn.*` if needed.
- **Verification Suite (`tests/test_descriptors.py`, `tests/test_extraction.py`, `tests/test_smoke.py`)**:
  - Comprehensive unit and integration tests covering descriptor mathematics, pose/starting-point/winding invariances, micro-anomaly sensitivity (`notch`/`burr`/`squash`), concentric border collapsing, noise pruning, `clean()` and `nominal_jitter()` exact `RETR_TREE` recovery across all 3 archetypes and 18 anomaly combinations, canonical warping, and `hfor extract` CLI execution inside Docker.

**Out-of-Scope**:
- Statistical reference bank fitting (Mahalanobis, Isolation Forest, One-Class SVM), hierarchical slot matching, anomaly flag scoring, and visual anomaly overlay rendering (`src/hfor/models/`, `src/hfor/anomaly/`, `src/hfor/viz/` — scheduled for Phase 3).
- End-to-end latency/accuracy benchmarking and remote GPU host (`bsa@192.168.1.181`) verification (scheduled for Phase 4).
- Pass 2 neural segmentation, dense visual embeddings, or JEPA predictors (`secondpass`).

---

## Task Breakdown & Routing Table

- [x] **P2-1: Implement contour geometry utilities & vectorized descriptors (`src/hfor/descriptors/`)** | Agent: Main | Model: Tier 1 | Files: `src/hfor/descriptors/__init__.py`, `src/hfor/descriptors/contour_utils.py`, `src/hfor/descriptors/efd.py`, `src/hfor/descriptors/persoon_fu.py`, `src/hfor/descriptors/geometric.py`, `src/hfor/descriptors/procrustes.py`, `src/hfor/descriptors/payload.py`, `pyproject.toml` | Verify: `docker compose run --rm lint`
- [x] **P2-2: Implement image preprocessing & `RETR_TREE` contour tree builder with concentric border filtering (`src/hfor/extraction/preprocess.py`, `contour_tree.py`)** | Agent: Main | Model: Tier 2 | Files: `src/hfor/extraction/__init__.py`, `src/hfor/extraction/preprocess.py`, `src/hfor/extraction/contour_tree.py` | Verify: `docker compose run --rm lint`
- [x] **P2-3: Implement pose canonicalization, affine warping & end-to-end `extract_hierarchy_graph` pipeline (`src/hfor/extraction/canonicalize.py`, `pipeline.py`)** | Agent: Main | Model: Tier 1 | Files: `src/hfor/extraction/canonicalize.py`, `src/hfor/extraction/pipeline.py`, `src/hfor/extraction/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P2-4: Add `hfor extract` CLI command & update top-level exports** | Agent: Main | Model: Tier 2 | Files: `src/hfor/cli.py`, `src/hfor/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P2-5: Write descriptor invariance, concentric filtering, canonicalization, full-dataset extraction & CLI test suites** | Agent: Main | Model: Tier 2 | Files: `tests/test_descriptors.py`, `tests/test_extraction.py`, `tests/test_smoke.py` | Verify: `docker compose run --rm lint && docker compose run --rm test`
- [x] **P2-6: Rebuild Docker images, verify runtime `hfor extract` end-to-end & commit Milestone 2** | Agent: Main | Model: Tier 2 | Files: `hfor-dev:local`, `hfor-runtime:local` | Verify: `docker compose build dev app` & runtime `hfor generate-dataset` -> `hfor extract` pipeline exits 0 with clean workspace
- [x] **P2-7: Close Phase 2 (`architecture.md`, `master_plan.md`, `implementation_plan.md`, `status.md`), commit & push `firstpass`** | Agent: Main | Model: Tier 1 | Files: `docs/architecture.md`, `docs/master_plan.md`, `docs/phases/phase_2/implementation_plan.md`, `docs/phases/phase_2/status.md` | Verify: `git status -sb` clean, `docker compose run --rm lint`, `docker compose run --rm test`, `git push origin firstpass` exit 0

---

## Risks & Dependencies

1. **Kuhl–Giardina EFD Phase Degeneracy on Symmetric Shapes**: On circles and regular polygons (`outer_ring`, `outer_octagon`, `mount_hole`), the first-harmonic ellipse is nearly circular so the standard starting-point angle $\theta_1$ is numerically unstable under rotation. Mitigated by storing harmonic $2\times 2$ singular-value invariants (major/signed-minor semi-axes normalized by $\sigma_{1,1}$) in `DescriptorPayload.efd_coefficients` while also exposing the full `(H, 4)` Kuhl–Giardina matrix and reconstruction helper.
2. **OpenCV Contour Winding Direction (CW vs. CCW)**: `cv2.findContours` traces outer foreground boundaries and inner hole cutouts in opposite directions. Mitigated by standardizing every extracted contour to counter-clockwise (positive shoelace signed area) via `ensure_ccw` prior to descriptor and Procrustes computation.
3. **Concentric Border Over-Pruning vs. Under-Pruning**: Aggressive area-ratio thresholds could accidentally collapse legitimate inner cutouts (`octagonal_sign` `inner_field` has area ratio `0.46`, `circular_badge` `0.41`, `rectangular_plate` `0.32`), whereas weak thresholds would leave Canny/thin-stroke double contours uncollapsed. Mitigated by requiring simultaneous high area ratio (`>= 0.85`), high bbox IoU (`>= 0.80`), and small centroid offset (`<= 0.08 * parent_equiv_radius`), plus explicit unit tests for both legitimate cutouts and synthetic double-stroke borders.
4. **OpenCV `minAreaRect` Angle & Square-Tie Ambiguity**: OpenCV `minAreaRect` angle conventions vary across versions and square bounding boxes (`octagonal_sign`) have equal side lengths. Mitigated by deriving `width >= height` and `angle_deg in [-90, 90)` directly from `cv2.boxPoints(rect)` edges with deterministic tie-breaking near-square aspect ratios (`< 2%` diff), and supporting reference-contour Procrustes alignment for full $360^\circ$ disambiguation.
5. **Strict Static Typing (`mypy --strict`) & Docker-Only Execution**: Any `scipy.*` submodule imports require `scipy.*` in `pyproject.toml` mypy overrides; all lint, typecheck, test, and CLI checks must execute solely inside Docker containers without polluting the workspace.
