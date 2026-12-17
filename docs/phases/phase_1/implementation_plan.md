# Phase 1 Implementation Plan: Canonical Parent–Child Schema & Deterministic Golden/Anomaly Dataset

## Objective & Scope

**Objective**: Define the versioned, strictly typed Pydantic v2 canonical parent–child hierarchical graph schema (`src/hfor/schema/`, forward-compatible with Pass 2 embeddings and JEPA residuals) and build an offline, deterministic synthetic generator and loader (`src/hfor/datasets/`) for golden multi-level assemblies and 6 representative micro-anomaly modes, verified against OpenCV `RETR_TREE` inside Docker.

**In-Scope**:
- **Canonical Hierarchical Schema (`src/hfor/schema/`)**:
  - `SCHEMA_VERSION = "1.0.0"` versioned contract with immutable Pydantic v2 models (`ConfigDict(frozen=True, extra="forbid")`) and zero `Any` types.
  - Geometry & pose primitives: `Point2D`, `BoundingBox`, `OrientedPose`, `RelativeGeometry` (`offset`, `scale_ratio`, `orientation_delta_deg`, `area_ratio`).
  - Pass 1 descriptor & scoring slots: `GeometricFeatures`, `DescriptorPayload` (`efd_coefficients`, `persoon_fu`, `geometric_moments`, `raw_vector`), `StatisticalScores` (Mahalanobis, Isolation Forest, OCSVM, structural delta, plus Pass 2 `memory_bank_score`, `jepa_residual_score`, `fused_anomaly_score`).
  - Pass 2 forward-compatible node slots: `EmbeddingRef` (inline vector or FAISS/Qdrant pointer) and `JepaResidual` (`predictor_name`, `l2_residual`, `cosine_distance`, `context_node_ids`, `predicted_embedding_ref`).
  - Anomaly & tree models: `AnomalyType(StrEnum)` (`missing_child`, `extra_child`, `abnormal_depth`, `spatial_drift`, `rotation_shift`, `scale_shift`, `shape_defect`, `appearance_defect`, `jepa_context_mismatch`), `AnomalySeverity(StrEnum)`, `AnomalyFlag`, `HierarchyNode`, `HierarchyGraph`.
  - Strict graph-integrity validator on `HierarchyGraph` enforcing unique `node_id`s, single root (`parent_id is None`, `depth == 0`), valid `parent_id` edges with `depth == parent.depth + 1` (acyclic by construction), consistent `child_ids`, traversal helpers, JSON file round-trip (`save_graph` / `load_graph`), and JSON Schema export (`export_json_schema`).
  - Dataset contract models: `AnomalySpec`, `SampleRecord`, `SampleIndexEntry`, `DatasetManifest`.
- **Deterministic Synthetic Golden & Micro-Anomaly Generator + Loaders (`src/hfor/datasets/`)**:
  - Three depth-2 structured assembly archetypes (`octagonal_sign`, `circular_badge`, `rectangular_plate`) rendered with alternating foreground/cutout/island polarity and guaranteed inter-sibling clearance so `cv2.findContours(..., cv2.RETR_TREE)` recovers the exact 3-level contour tree (depths 0, 1, 2).
  - Configurable `RenderConfig` supporting clean prototypes and controlled nominal perturbations (global translation, rotation, scale, mild Gaussian blur/noise) with exact synchronized affine transforms between rendered pixels and ground-truth `HierarchyGraph` / `anomaly_regions`.
  - Six deterministic Pass 1 micro-anomaly injectors: `MISSING_CHILD`, `EXTRA_CHILD`, `SPATIAL_DRIFT`, `ROTATION_SHIFT`, `SCALE_SHIFT`, and `SHAPE_DEFECT` (non-self-intersecting notch/burr/aspect deformations).
  - In-memory generation (`generate_sample`, `generate_dataset`) plus optional on-disk export (PNG + JSON + `manifest.json`) and loaders (`load_manifest`, `load_sample`, `iter_dataset`, `load_image_file`).
- **CLI & Verification**:
  - Add `hfor schema` (emit canonical `HierarchyGraph` JSON Schema) and `hfor generate-dataset` (deterministic export to target directory) to `src/hfor/cli.py`.
  - Full unit/integration test suite (`tests/test_schema.py`, `tests/test_datasets.py`, plus `tests/test_smoke.py` updates covering empty `RETR_TREE` depth helper and new CLI commands).
  - All linting (`ruff check`, `ruff format --check`, `mypy --strict`), tests (`pytest --cov=hfor`), and runtime container verification executed inside Docker.

**Out-of-Scope**:
- Classical extraction, contour filtering, pose canonicalization, and Fourier descriptor computation (`src/hfor/extraction/`, `src/hfor/descriptors/` — scheduled for Phase 2).
- Statistical reference bank fitting, slot matching, anomaly scoring, and visual overlay rendering (`src/hfor/models/`, `src/hfor/anomaly/`, `src/hfor/viz/` — scheduled for Phase 3).
- Committing generated image/dataset binaries to git or auto-mounting non-existent `./data` or `./artifacts` directories in `docker-compose.yml`.
- Remote GPU host verification (scheduled for Phase 4) or Pass 2 neural/JEPA implementations.

---

## Task Breakdown & Routing Table

- [x] **P1-1: Implement canonical parent–child graph & dataset schema (`src/hfor/schema/`)** | Agent: Main | Model: Tier 1 | Files: `src/hfor/schema/__init__.py`, `src/hfor/schema/graph.py`, `src/hfor/schema/dataset.py` | Verify: `docker compose run --rm lint`
- [x] **P1-2: Implement deterministic depth-2 assembly archetypes & shape/defect geometry primitives (`src/hfor/datasets/archetypes.py`)** | Agent: Main | Model: Tier 2 | Files: `src/hfor/datasets/__init__.py`, `src/hfor/datasets/archetypes.py` | Verify: `docker compose run --rm lint`
- [x] **P1-3: Implement synthetic golden/micro-anomaly generator & disk/in-memory loaders (`src/hfor/datasets/generator.py`, `loader.py`)** | Agent: Main | Model: Tier 2 | Files: `src/hfor/datasets/generator.py`, `src/hfor/datasets/loader.py`, `src/hfor/datasets/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P1-4: Add `hfor schema` and `hfor generate-dataset` CLI commands & update package exports** | Agent: Main | Model: Tier 2 | Files: `src/hfor/cli.py`, `src/hfor/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P1-5: Write schema, dataset determinism, OpenCV `RETR_TREE` topology, and CLI test suites** | Agent: Main | Model: Tier 2 | Files: `tests/test_schema.py`, `tests/test_datasets.py`, `tests/test_smoke.py` | Verify: `docker compose run --rm lint && docker compose run --rm test`
- [x] **P1-6: Rebuild Docker images, verify runtime CLI (`health`, `schema`, `generate-dataset`) & commit Milestone 1** | Agent: Main | Model: Tier 2 | Files: `hfor-dev:local`, `hfor-runtime:local` | Verify: `docker compose build dev app` & `docker compose run --rm app schema` & `docker compose run --rm app generate-dataset --output /tmp/p1_verify` exit 0 with clean workspace
- [ ] **P1-7: Close Phase 1 (`architecture.md`, `master_plan.md`, `implementation_plan.md`, `status.md`), commit & push `firstpass`** | Agent: Main | Model: Tier 1 | Files: `docs/architecture.md`, `docs/master_plan.md`, `docs/phases/phase_1/implementation_plan.md`, `docs/phases/phase_1/status.md` | Verify: `git status -sb` clean, `docker compose run --rm lint`, `docker compose run --rm test`, `git push origin firstpass` exit 0

---

## Risks & Dependencies

1. **Contour Merging / Topology Drift under `RETR_TREE`**: If sibling cutouts/islands or drifted/extra/scaled shapes touch or cross a parent boundary, OpenCV `RETR_TREE` will merge contours or alter nesting depth. Mitigated by enforcing explicit geometric clearances in `archetypes.py`, bounding drift/scale/extra-child offsets within parent containment margins, and asserting exact `RETR_TREE` contour counts and `max_depth == 2` across all golden archetypes in `tests/test_datasets.py`.
2. **OpenCV Type Stubs & `mypy --strict`**: OpenCV Python typing (`cv2.fillPoly`, `cv2.GaussianBlur`, `cv2.imread`, `cv2.imwrite`) can trigger strict mypy overload errors (seen with `cv2.rectangle` in Phase 0). Mitigated by using typed `NDArray[np.int32]` / `NDArray[np.uint8]` helpers and running `docker compose run --rm lint` after each module.
3. **Ruff `B008` with Typer CLI Options**: Using `typer.Option(...)` as a default argument value fails Ruff `B008`. Mitigated by using `typing.Annotated[T, typer.Option(...)]` for all new CLI options.
4. **Workspace Cleanliness & Non-Root Docker Writes**: Tests and runtime CLI verification must write generated datasets exclusively to `tmp_path` or `/tmp/...` inside containers—never into the bind-mounted workspace—to prevent stray files or root-owned folders.
5. **Sandbox Constraints**: Docker socket and git write commands may require `BypassSandbox: true` if blocked in standard sandbox mode; never execute Python/pytest/ruff/mypy directly on the host.
