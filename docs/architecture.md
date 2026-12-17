# System Architecture (`firstpass` — Pass 1)

## 1. High-Level Pipeline

Pass 1 preserves the explicit parent–child contour hierarchy of the 2016 thesis while replacing legacy C++ scaffolding with vectorized Python geometry, pose canonicalization, and statistical anomaly scoring inside a Dockerized runtime.

```mermaid
flowchart LR
    A["Input Image"] --> B["Preprocess & Edge/Binary Map"]
    B --> C["OpenCV RETR_TREE Contour Tree"]
    C --> D["Parent Detection & Pose Canonicalization"]
    D --> E["Vectorized EFD / Persoon-Fu & Geometric Moments"]
    E --> F["Per-Node Statistical Model & Slot Matcher"]
    F --> G["Canonical Parent-Child JSON Graph"]
    F --> H["Pixel-Level Anomaly Overlay"]
```

---

## 2. Planned Python Package Layout (`src/hfor/`)

```text
src/hfor/
├── __init__.py          # Package metadata & version
├── cli.py               # Typer CLI entrypoint (`hfor`)
├── schema/              # Phase 1: Canonical Pydantic parent-child graph & anomaly contracts
├── datasets/            # Phase 1: Deterministic synthetic golden/micro-anomaly generator & loaders
├── extraction/          # Phase 2: Preprocessing, RETR_TREE builder, concentric filtering, canonicalization
├── descriptors/         # Phase 2: Vectorized Elliptic FD, Persoon-Fu FD, geometric & Procrustes invariants
├── models/              # Phase 3: Nominal reference bank & statistical scorers (Mahalanobis, IForest, OCSVM)
├── anomaly/             # Phase 3-4: Hierarchical slot matcher, structural/geometric delta scoring & BankInspector
├── benchmark/           # Phase 4: Offline synthetic, multi-object & /data benchmark suite
└── viz/                 # Phase 3: Annotated bounding-box, contour, and anomaly reason overlays
```

---

## 3. Core Architectural Invariants

1. **Hierarchy Preservation**: Every detected parent object maintains an explicit tree of child nodes (`parent_id`, `depth`, `relative_offset`, `scale_ratio`, `orientation_delta`, `contour_points`, `bbox`). Flattening into a single global feature vector is prohibited.
2. **Pass 1 / Pass 2 Schema Continuity**: The canonical JSON/graph schema defined in Phase 1 includes extensible node payload slots (`descriptor_vector`, `statistical_scores`, `anomaly_flags`, and optional Pass 2 `embedding_ref` / `jepa_residual` metadata) so `secondpass` can plug directly into downstream consumers and evaluation harnesses.
3. **Offline Reproducibility**: Tests and CI checks MUST NOT depend on legacy `master` assets or external downloads. All unit/integration tests use deterministic synthetic fixtures generated in-memory or mounted at `/data` via Docker volumes.
4. **Docker-First Isolation**:
   - Multi-stage `Dockerfile`: `base` (Python 3.11 slim + minimal OpenCV runtime shared libs, non-root `appuser`, pre-created `/data`), `dev` (editable install + `pytest`, `ruff`, `mypy`), `builder` (wheel builder), `runtime` (wheel-installed site-packages, `HOME=/tmp`, `HEALTHCHECK`, `ENTRYPOINT ["hfor"]`).
   - `docker-compose.yml` hardens `app` with `read_only: true`, `/tmp` `tmpfs` (`noexec,nosuid`), `cap_drop: [ALL]`, and `no-new-privileges:true`.
   - Tool caches (`.pytest_cache`, `.ruff_cache`, `.mypy_cache`, `.coverage`) are routed to `/tmp` inside containers to keep bind-mounted workspaces clean and avoid UID permission conflicts.
5. **Strict Static Guarantees**: `mypy --strict` and `ruff check` + `ruff format --check` must pass with zero warnings across `src/` and `tests/`.

---

## 4. Compute & Deployment Topology

| Environment | Host / Access | Hardware | Container Runtime | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Local Dev Host** | WSL2 Linux (`x86_64`) | 12 vCPU, 31 GB RAM (CPU-only) | Docker `29.10.2`, Compose `v5.8.1` | Primary Pass 1 development, linting, unit tests, CPU benchmarks |
| **Remote GPU Host** | `bsa@192.168.1.181` (`/home/bsa/development/bsa_dev/Nested_Contour_FD_based_Object_Recognition`) | Pop!_OS 24.04, NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM) | Docker `29.10.2`, `nvidia-container-runtime` | Pass 1 cross-host verification; primary GPU training/inference target for Pass 2 (`secondpass`) |

---

## 5. Phase 0 Resolved Defaults & Decisions

1. **Package, Stack & Strict Static Tooling**:
   - Python `3.11` (`python:3.11-slim`), `src/hfor` layout using `setuptools` build backend and PEP 561 `py.typed` marker.
   - Runtime dependencies: `opencv-python-headless`, `numpy`, `scipy`, `scikit-learn`, `pydantic>=2`, `typer`.
   - Dev dependencies: `pytest`, `pytest-cov`, `ruff`, `mypy --strict` enforced across `src/` and `tests/`.
2. **Docker Topology & Cache Isolation**:
   - Multi-stage `Dockerfile` (`base`, `dev`, `runtime`) running as non-root `appuser` (UID/GID `1000`).
   - `docker-compose.yml` services: `dev`, `lint`, `test` (bind-mounting `.:/app`) and `app` (running the self-contained `runtime` image with `ENTRYPOINT ["hfor"]` and no workspace bind mount).
   - Tool caches routed to `/tmp` inside containers (`PYTEST_ADDOPTS`, `RUFF_CACHE_DIR`, `MYPY_CACHE_DIR`, `COVERAGE_FILE`) to prevent bind-mount clutter and permission issues.
3. **Pass 1 Target Domain & Offline Fixtures**:
   - Deterministic synthetic structured assemblies (nested outer polygon/circle parents with depth 1–2 geometric/symbol children) generated offline with fixed seeds in Phase 1, plus optional user images mounted at `/data`.
   - Zero dependency on legacy `master` assets or external downloads.
4. **Pass 1 / Pass 2 Branch & Schema Governance**:
   - Clean orphan branches (`firstpass`, future `secondpass`) sharing a versioned Pydantic v2 parent–child JSON graph contract (`schema_version`, extensible optional `embedding_ref` / `jepa_residual` slots).
   - Local `dev_12_17_2026/` planning workspace preserved untracked on disk and ignored via `.gitignore` and `.dockerignore`.

---

## 6. Phase 1 Resolved Schema & Dataset Contracts

1. **Canonical Hierarchical Graph Contract (`src/hfor/schema/`)**:
   - `SCHEMA_VERSION = "1.0.0"` with immutable Pydantic v2 models (`ConfigDict(frozen=True, extra="forbid")`, zero `Any` types): `Point2D`, `BoundingBox`, `OrientedPose`, `RelativeGeometry`, `GeometricFeatures`, `DescriptorPayload`, `StatisticalScores`, `AnomalyFlag`, `EmbeddingRef`, `JepaResidual`, `HierarchyNode`, `HierarchyGraph`.
   - `HierarchyGraph` validates unique `node_id`s, single root (`parent_id is None`, `depth == 0`), exact depth progression (`node.depth == parent.depth + 1`), and bidirectional `parent_id`/`child_ids` consistency, plus JSON round-tripping (`save_graph` / `load_graph`) and JSON Schema export (`export_json_schema`).
   - Pass 2 continuity is guaranteed via optional `EmbeddingRef` (inline vector or FAISS/Qdrant pointer) and `JepaResidual` (`l2_residual`, `cosine_distance`, `context_node_ids`, `predicted_embedding_ref`) slots on every `HierarchyNode`, plus `memory_bank_score` / `jepa_residual_score` / `fused_anomaly_score` fields in `StatisticalScores` and `appearance_defect` / `jepa_context_mismatch` in `AnomalyType`.
2. **Dataset Contract & Deterministic Generator (`src/hfor/datasets/`)**:
   - Dataset models (`AnomalySpec`, `SampleRecord`, `SampleIndexEntry`, `DatasetManifest`) index `golden`, `nominal_val`, and `anomaly_test` splits with manifest count integrity validation.
   - Three depth-2 assembly archetypes (`octagonal_sign` with 7 nodes, `circular_badge` with 6 nodes, `rectangular_plate` with 9 nodes) use alternating foreground/cutout polarity and explicit geometric clearances verified to preserve exact `cv2.RETR_TREE` contour counts and `max_depth == 2`.
   - Six deterministic Pass 1 micro-anomaly injectors (`missing_child`, `extra_child`, `spatial_drift`, `rotation_shift`, `scale_shift`, `shape_defect` with `"notch"`/`"burr"`/`"squash"` modes) synchronize pixel rendering with ground-truth `HierarchyGraph`, `anomaly_flags`, and localized `anomaly_regions`.
   - `RelativeGeometry` (`offset`, `scale_ratio`, `orientation_delta_deg`, `area_ratio`) is computed in each direct parent's canonical frame and verified invariant under `RenderConfig` global translation, rotation, and scale.

---

## 7. Phase 2 Resolved Extraction & Descriptor Contracts

1. **Vectorized Shape Descriptors & Procrustes Alignment (`src/hfor/descriptors/`)**:
   - **Contour Standardization (`contour_utils.py`)**: All extracted or supplied contours are converted to deduplicated `(N, 2)` `float64` polygons, normalized to counter-clockwise winding (`signed_polygon_area >= 0` via `ensure_ccw`), and uniformly arc-length resampled (`resample_contour`).
   - **Elliptic Fourier Descriptors (`efd.py`)**: Vectorized Kuhl & Giardina (1982) `(H, 4)` EFD computation and contour reconstruction (`compute_efd_matrix`, `reconstruct_from_efd`), plus `compute_efd_invariants` emitting length `2 * H - 1` harmonic $2\times 2$ singular-value invariants normalized by the fundamental semi-major axis $\sigma_{1,1}$ to avoid $\theta_1$ phase degeneracy on circular/regular-polygon parents.
   - **Persoon–Fu Complex FFT (`persoon_fu.py`)**: Uniformly resampled CCW complex FFT spectrum normalized by $|Z[1]|$, retaining interleaved positive and negative harmonics (`[-1, +2, -2, ..., +H, -H]`) of length `2 * H - 1`.
   - **Geometric & Hu Features (`geometric.py`)**: Version-independent `normalized_min_area_rect` (`width >= height`, major-axis `angle_deg in [-90, 90)` with `< 2%` near-square tie-breaking toward horizontal) and `compute_geometric_features` (`area`, `perimeter`, `circularity`, `solidity`, `eccentricity`, `aspect_ratio`, and 7 log-compressed Hu moments with a `1e-12` noise floor so `float32` moment rounding on symmetric shapes does not trigger spurious `-17` log spikes).
   - **FFT-Accelerated 2D Procrustes (`procrustes.py`)**: $O(N \log N)$ cyclic-shift similarity Procrustes alignment (`procrustes_align`) recovering optimal cyclic index shift, isotropic scale, rotation, translation, and disparity.
   - **Unified Payload (`payload.py`)**: `DescriptorConfig` and `compute_descriptor_payload` assemble `DescriptorPayload` with a 49-D default pose-invariant `raw_vector` (`19` EFD + `19` Persoon–Fu + `4` scalar shape ratios + `7` Hu moments).
2. **Preprocessing, `RETR_TREE` & Pose Canonicalization (`src/hfor/extraction/`)**:
   - **Preprocessing (`preprocess.py`)**: `PreprocessConfig` (`otsu`, `fixed`, `adaptive`, `canny`) with grayscale `uint8` conversion, optional Gaussian blur, optional morphological open/close, and automatic 1-px border polarity inversion (`invert=None`, non-Canny). Note: for bright-on-dark targets under `adaptive` thresholding, use negative `adaptive_c` (e.g. `-5.0`) and a block size exceeding feature thickness so flat backgrounds remain `0`.
   - **`RETR_TREE` & Concentric Border Filtering (`contour_tree.py`)**: `extract_contour_trees` builds validated `ContourTree` instances, prunes noise specks (`min_contour_area`, `min_perimeter`), and collapses duplicate concentric border rings (`area_ratio >= 0.85`, `bbox_iou >= 0.80`, `centroid_dist_ratio <= 0.08`) by re-parenting their children upward while preserving legitimate structural cutouts.
   - **Canonicalization & Pipeline (`canonicalize.py`, `pipeline.py`, `cli.py`)**: Supports `"min_area_rect"` and `"procrustes"` parent pose canonicalization, `warp_to_canonical_frame` affine crop alignment, exact parent-frame `RelativeGeometry`, and end-to-end `extract_hierarchy_graph` / `extract_all_hierarchy_graphs` exposed via `hfor extract`.

---

## 8. Phase 3 Resolved Statistical Bank, Slot Matcher & Overlay Contracts

1. **Nominal Reference Bank & Per-Slot Statistical Scorers (`src/hfor/models/`)**:
   - **Smooth Feature Extraction (`features.py`)**: `ShapeFeatureConfig` and `extract_shape_feature_vector` extract the 42-D continuous pose-invariant descriptor vector (`19` EFD invariants + `19` Persoon–Fu magnitudes + `circularity`, `solidity`, `eccentricity`, `aspect_ratio`, excluding discontinuous `1e-12` log-Hu moments by default). `feature_sigma_floor` applies `0.015` to FD coordinates and `(0.04, 0.025, 0.06, 0.06)` to geometric scalars.
   - **Regularized Statistical Scorers (`scorers.py`)**: `SlotStatisticalScorer` combines `LedoitWolf` + ridge-regularized Mahalanobis distance (`mahalanobis_min_threshold=6.3`), deterministic small-sample-augmented `IsolationForest` with a scaled L2 radial feature (`min_fit_samples=32`), and `OneClassSVM(kernel="rbf", gamma=0.025)`. State persists as pure JSON (`SlotScorerParameters`, zero `pickle`) with deterministic estimator reconstruction via `from_parameters`.
   - **Reference Bank & Fitting (`reference_bank.py`)**: `NominalReferenceBank`, `ArchetypeReferenceModel`, and `SlotPrototype` support both labeled dataset training (`fit_reference_bank_from_dataset`) and unlabeled golden graph training (`fit_reference_bank_from_graphs`), storing medoid canonical contours (`64` CCW points in root frame), parent/root canonical offsets, and nominal geometric/Procrustes variance statistics.
2. **Symmetry-Aware Slot Matcher & Micro-Anomaly Scoring (`src/hfor/anomaly/`)**:
   - **Hierarchical Slot Matcher (`matcher.py`)**: Resolves parent rotational symmetries (`octagonal_sign`, `circular_badge`, `rectangular_plate`) across all depths using child-constellation candidate angles, top-down level-by-level gated Hungarian assignment (`scipy.optimize.linear_sum_assignment` with `max_match_cost=1.85`), and outlier-resistant trimmed root-angle refinement. `identify_best_archetype` ranks candidate archetypes automatically.
   - **Symmetry-Aware Procrustes & Scoring (`features.py`, `scorer.py`)**: `compute_symmetry_aware_procrustes_metrics` uses non-circular harmonic FFT cyclic correlation peaks and zero-rotation disparity gain to detect `ROTATION_SHIFT` cleanly on asymmetric/polygon/star parts while ignoring isotropic circles. `inspect_graph` and `inspect_image` populate `StatisticalScores` (leaving Pass 2 `memory_bank_score` / `jepa_residual_score` as `None`), detect all 7 Pass 1 anomaly types (`MISSING_CHILD`, `EXTRA_CHILD`, `ABNORMAL_DEPTH`, `SPATIAL_DRIFT`, `ROTATION_SHIFT`, `SCALE_SHIFT`, `SHAPE_DEFECT`), and project expected `MISSING_CHILD` contours/bboxes back into image coordinates.
3. **Visualization Overlays & CLI (`src/hfor/viz/`, `src/hfor/cli.py`)**:
   - **Overlay Renderer (`overlay.py`)**: `render_anomaly_overlay` and `save_overlay_image` draw nominal outlines, severity/category alpha-highlighted contours and bounding boxes, dashed expected contours/bboxes for `MISSING_CHILD`, expected-to-observed arrows for `SPATIAL_DRIFT`, clipped callout badges, and a top `PASS` / `ANOMALY` status banner.
   - **CLI Commands (`cli.py`)**: `hfor train-bank` fits and persists a `NominalReferenceBank` from a dataset directory; `hfor inspect` runs end-to-end recognition, scoring, graph/report JSON export, PNG overlay rendering, and optional `--fail-on-anomaly` exit code `2`.

---

## 9. Phase 4 Resolved Benchmarking, Caching & Hardened Runtime Contracts

1. **Cached Inspection & Multi-Object Scenes (`src/hfor/anomaly/scorer.py`)**:
   - `compile_bank_scorers` and `BankInspector` pre-compile per-archetype, per-slot `SlotStatisticalScorer` estimators once per `NominalReferenceBank` while preserving bit-for-bit identical `InspectionReport` outputs and pure-JSON bank immutability.
   - `inspect_scene` and `BankInspector.inspect_scene` inspect multi-object scenes built on `extract_all_hierarchy_graphs`.
2. **Offline Benchmarking Suite (`src/hfor/benchmark/`, `src/hfor/cli.py`)**:
   - `run_synthetic_benchmark` (disjoint `train_seed != eval_seed`), `run_multi_object_benchmark`, and `run_data_dir_benchmark` (`manifest` and `raw_images` modes on `/data:ro` mounts) emit immutable `BenchmarkReport` JSON and Markdown summaries via `hfor benchmark`.
3. **Hardened Runtime & Cross-Host Verification (`Dockerfile`, `docker-compose.yml`, `Makefile`)**:
   - Wheel-installed `runtime` container runs under `read_only: true`, `/tmp` `tmpfs` (`rw,noexec,nosuid`), `cap_drop: [ALL]`, `no-new-privileges:true`, `HOME=/tmp`, and `HEALTHCHECK`, verified identically on WSL2 (`12 vCPU`) and Pop!_OS (`bsa@192.168.1.181`, `24 vCPU`, `RTX 4070` / `nvidia-container-runtime` ready for `secondpass`).
   - Full baseline metrics and Pass 2 continuity guidance recorded in [secondpass_handoff.md](research/secondpass_handoff.md).
