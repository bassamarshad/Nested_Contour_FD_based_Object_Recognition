# Phase 1 Status: Canonical Parent–Child Schema & Deterministic Golden/Anomaly Dataset

## Implemented Solution

- **Canonical Hierarchical Schema (`src/hfor/schema/`)**:
  - `src/hfor/schema/graph.py`: Defined `SCHEMA_VERSION = "1.0.0"` and immutable, strict (`frozen=True`, `extra="forbid"`, zero `Any`) Pydantic v2 models (`Point2D`, `BoundingBox`, `OrientedPose`, `RelativeGeometry`, `GeometricFeatures`, `DescriptorPayload`, `StatisticalScores`, `AnomalyFlag`, `EmbeddingRef`, `JepaResidual`, `HierarchyNode`, `HierarchyGraph`) plus `AnomalyType` and `AnomalySeverity` `StrEnum`s.
  - Enforced strict tree integrity in `HierarchyGraph` (unique `node_id`s, single `depth == 0` root, valid `parent_id` edges with `depth == parent.depth + 1`, and bidirectional `parent_id`/`child_ids` consistency), traversal helpers (`get_node`, `children_of`, `ancestors_of`, `nodes_at_depth`, `max_depth`), JSON round-trip (`save_graph`, `load_graph`), and JSON Schema export (`export_json_schema`).
  - `src/hfor/schema/dataset.py` & `src/hfor/schema/__init__.py`: Defined `AnomalySpec`, `SampleRecord`, `SampleIndexEntry`, and `DatasetManifest` with split-count consistency validation.
- **Deterministic Synthetic Golden & Micro-Anomaly Dataset (`src/hfor/datasets/`)**:
  - `src/hfor/datasets/archetypes.py`: Implemented 3 depth-2 assembly archetypes (`octagonal_sign` with 7 nodes, `circular_badge` with 6 nodes, `rectangular_plate` with 9 nodes), polygon builders (`build_local_polygon`), and non-self-intersecting defect primitives (`apply_shape_defect` supporting `"notch"`, `"burr"`, `"squash"`).
  - `src/hfor/datasets/generator.py` & `src/hfor/datasets/loader.py`: Implemented `RenderConfig` (`clean()` and `nominal_jitter()` presets), `generate_sample`, `make_default_anomaly_spec`, and `generate_dataset` across all 6 Pass 1 anomaly types (`missing_child`, `extra_child`, `spatial_drift`, `rotation_shift`, `scale_shift`, `shape_defect`), plus disk loaders (`load_image_file`, `load_manifest`, `load_sample`, `iter_dataset`).
- **CLI & Test Suites**:
  - `src/hfor/cli.py` & `src/hfor/__init__.py`: Added `hfor schema` and `hfor generate-dataset` commands using `typing.Annotated` Typer options and exported `SCHEMA_VERSION`.
  - `tests/test_schema.py`, `tests/test_datasets.py`, `tests/test_smoke.py`: Added 38 new tests (42 total) covering schema validation, Pass 2 `EmbeddingRef`/`JepaResidual` round-trips, OpenCV `RETR_TREE` exact topology across all 3 golden archetypes and all 18 `(archetype, anomaly_type)` pairs, global pose invariance of `RelativeGeometry`, disk export/loader round-trips, and CLI commands.

## Execution Nuances & Deviations

- Fixed initial `test_shape_defect_variants_and_generation` assertion for `"notch"` and `"burr"` variants: since longest-edge notch/burr injection inserts 3 intermediate vertices (expanding a 5-vertex pentagon to 8 vertices), the test now asserts `deformed.shape[0] == poly.shape[0] + 3` for `"notch"`/`"burr"` and `not np.allclose(deformed, poly)` for `"squash"`.
- Added targeted validation-guard tests (`RenderConfig` bounds, invalid `AnomalySpec` cases, `apply_shape_defect` guards, and in-memory `generate_dataset(output_dir=None)`) to bring total line coverage across `src/hfor` to `96%` (`100%` on `cli.py`, `__init__.py`, `datasets/loader.py`, and `schema/dataset.py`).

## Dead Ends (Do Not Repeat)

- **Comparing deformed notch/burr polygons directly via `np.allclose(deformed, poly)`**: Fails with NumPy broadcast `ValueError` because edge subdivision adds 3 vertices (`N + 3`). Check vertex count `N + 3` instead.
- **Running Docker or git index/push inside standard sandbox**: Both `/var/run/docker.sock`, `~/.docker/buildx`, and `.git/index.lock` writes fail in the sandbox; attempt sandboxed first per policy if needed, then run with `BypassSandbox: true` and never execute Python tools directly on the host.

## Verification Evidence

All verification gates passed inside Docker after the final code edit:

- `docker compose run --rm lint`: exited `0` (`ruff check src tests` passed, `ruff format --check src tests` passed on 12 files, `mypy --strict src tests` passed with `Success: no issues found in 12 source files`).
- `docker compose run --rm test`: exited `0` (`42 passed in 2.50s`, `96%` total statement coverage across 908 statements in `src/hfor/`).
- `docker compose build dev app`: exited `0` (`hfor-runtime:local` and `hfor-dev:local` built).
- `docker compose run --rm app health`: exited `0` (`"status": "ok"`, `"retr_tree_ok": true`, `"retr_tree_contours": 3`, `"retr_tree_max_depth": 2`).
- `docker compose run --rm app schema`: exited `0` (emitted valid JSON Schema for `HierarchyGraph` including `EmbeddingRef` and `JepaResidual` definitions).
- `docker compose run --rm app generate-dataset --output /tmp/p1_verify --golden-per-archetype 1 --nominal-per-archetype 1 --anomalies-per-type 1`: exited `0` (`"sample_count": 24`, `"golden_count": 3`, `"nominal_val_count": 3`, `"anomaly_count": 18`).
- `git status -sb`: confirmed clean workspace with zero stray `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.coverage`, `data/`, or `artifacts/` artifacts, and `dev_12_17_2026/` untouched and ignored.

## Next Phase Handoff

- **Immediate Entry Point**: Enter Planning Stage for **Phase 2** (`docs/phases/phase_2/implementation_plan.md`) — implement the classical extraction core (`src/hfor/extraction/`: binary/edge preprocessing, `RETR_TREE` contour tree builder with concentric border filtering, `minAreaRect`/Procrustes parent canonicalization) and vectorized descriptors (`src/hfor/descriptors/`: normalized Elliptic Fourier Descriptors, Persoon–Fu invariants, geometric moments) emitting populated `HierarchyGraph` instances.
- **Key Files to Read**:
  - `docs/master_plan.md`
  - `docs/architecture.md`
  - `docs/phases/phase_1/status.md`
  - `src/hfor/schema/graph.py`
  - `src/hfor/datasets/generator.py`
- **Known Tech Debt / Open Questions**:
  - Synthetic dataset currently renders crisp/noisy grayscale assemblies on dark backgrounds (`background_intensity=20`, `foreground_intensity=235`); Phase 2 preprocessing should validate both crisp (`RenderConfig.clean()`) and blurred/noisy (`RenderConfig.nominal_jitter()`) splits via adaptive/Otsu thresholding plus optional Canny/morphological cleanup without merging concentric `RETR_TREE` contours.
  - When `scipy.*` submodules (e.g., `scipy.spatial`, `scipy.linalg`) are imported in Phase 2, add missing stub overrides in `pyproject.toml` if required by `mypy --strict`.
