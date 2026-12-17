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
├── anomaly/             # Phase 3: Hierarchical slot matcher & structural/geometric delta scoring
└── viz/                 # Phase 3: Annotated bounding-box, contour, and anomaly reason overlays
```

---

## 3. Core Architectural Invariants

1. **Hierarchy Preservation**: Every detected parent object maintains an explicit tree of child nodes (`parent_id`, `depth`, `relative_offset`, `scale_ratio`, `orientation_delta`, `contour_points`, `bbox`). Flattening into a single global feature vector is prohibited.
2. **Pass 1 / Pass 2 Schema Continuity**: The canonical JSON/graph schema defined in Phase 1 includes extensible node payload slots (`descriptor_vector`, `statistical_scores`, `anomaly_flags`, and optional Pass 2 `embedding_ref` / `jepa_residual` metadata) so `secondpass` can plug directly into downstream consumers and evaluation harnesses.
3. **Offline Reproducibility**: Tests and CI checks MUST NOT depend on legacy `master` assets or external downloads. All unit/integration tests use deterministic synthetic fixtures generated in-memory or mounted at `/data` via Docker volumes.
4. **Docker-First Isolation**:
   - Multi-stage `Dockerfile`: `base` (Python 3.11 slim + minimal OpenCV runtime shared libs, non-root `appuser`), `dev` (editable install + `pytest`, `ruff`, `mypy`), `runtime` (minimal install, `ENTRYPOINT ["hfor"]`).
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
