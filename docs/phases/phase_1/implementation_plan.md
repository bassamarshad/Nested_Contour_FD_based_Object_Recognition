# Phase 1 Implementation Plan: Rich Textured/Cluttered Synthetic Dataset & Appearance/JEPA Micro-Anomaly Suite

## Objective & Scope

### In Scope

Build `src/hfor/datasets/` for Pass 2 (`secondpass`) while preserving 100% wire compatibility with the frozen `HierarchyGraph` (`schema_version = "1.0.0"`), `SampleRecord`, and `DatasetManifest` contracts in `src/hfor/schema/` (zero schema edits):

- **`src/hfor/datasets/archetypes.py`**: Preserve the 3 canonical depth-2 assembly archetypes (`octagonal_sign`, `circular_badge`, `rectangular_plate`), their exact Pass 1 `slot_id` trees (`outer_octagon` / `inner_field` / `top_mount_hole` / `bottom_mount_hole` / `center_bar` / `upper_emblem` / `lower_emblem`, `outer_ring` / `center_aperture` / `index_notch_left` / `index_notch_right` / `core_star` / `lower_pill`, `plate_body` / `central_bay` / `bolt_tl` / `bolt_tr` / `bolt_bl` / `bolt_br` / `key_pentagon` / `fiducial_circle` / `fiducial_diamond`), `extra_child_blueprint` definitions, and polygon/shape-defect primitives (`notch`, `burr`, `squash`). Extend with multi-colorway nominal `MaterialProfile` / `ColorwayPalette` definitions (at least 2–3 distinct valid nominal colorways per archetype) and default targets for all 8 `AnomalyType` categories (`missing_child`, `extra_child`, `spatial_drift`, `rotation_shift`, `scale_shift`, `shape_defect`, `appearance_defect`, `jepa_context_mismatch`).
- **`src/hfor/datasets/textures.py`**: Deterministic, vectorized pure-NumPy/OpenCV procedural RGB (`uint8`, `H x W x 3`) rendering primitives (zero external downloads):
  - Surface material textures: `brushed_metal`, `anodized_grain`, `powder_coat`, `matte_enamel`, `machined_radial`.
  - Cluttered/textured backgrounds: `workbench_wood`, `concrete_speckle`, `grid_mat`, `cluttered_shapes` (distractor shapes/debris composited behind the parent assembly), plus `clean_studio` for Pass 1 ablation parity.
  - Photometric & optical perturbations: directional illumination gradient, subtle edge bevel shading, vignette, Gaussian blur (`blur_sigma`), additive sensor noise (`noise_std`), and a low-contrast subtle `shape_defect` stress regime (directly addressing Pass 1 Gap #1).
  - `APPEARANCE_DEFECT` injectors (`stain`, `micro_scratch`, `discoloration`) clipped strictly inside the target node mask (preserving exact contour/bbox geometry) and returning exact localized `BoundingBox`es.
  - `JEPA_CONTEXT_MISMATCH` injectors (`colorway_mismatch`, `material_mismatch`, `motif_swap`) rendering locally clean, valid child parts that violate parent-conditioned colorway/material/context expectations (e.g., a valid child rendered using an alternate nominal colorway of the same archetype placed into the parent).
- **`src/hfor/datasets/generator.py`**: Deterministic RGB single-object (`generate_sample`), multi-object cluttered scene (`generate_multi_object_scene`), split builder (`generate_dataset_splits`), and disk writer (`write_dataset_to_disk`) with `RenderConfig`, `GeneratedSample`, and `GeneratedScene`, emitting valid `HierarchyGraph` v1.0.0 (`nodes`, `RelativeGeometry`, `OrientedPose`, `BoundingBox`, `contour_points`, `AnomalyFlag`s, `metadata`), `SampleRecord` (`injected_anomalies`, `anomaly_regions`), and `DatasetManifest` (`images/`, `records/`, `graphs/`, `manifest.json`).
- **`src/hfor/datasets/loader.py`**: Read-only `/data` dataset loader (`load_image_file` with `"rgb"` / `"grayscale"` mode and explicit BGR↔RGB boundary handling, `load_manifest`, `load_sample`, `iter_dataset` with split/archetype/anomaly filters, `render_node_masks` reconstructing binary node masks from `contour_points`, and `DatasetSummary` / `summarize_dataset` integrity validator).
- **`src/hfor/datasets/__init__.py`, `src/hfor/__init__.py`, and `src/hfor/cli.py`**: Public exports plus Typer `hfor dataset generate` and `hfor dataset inspect` subcommands using `Annotated[..., typer.Option(...)]` (to satisfy Ruff `B008`).
- **`tests/test_datasets.py`, `tests/test_schema.py`, and `tests/test_smoke.py`**: Full CPU-deterministic test suite covering all 3 archetypes, all 8 anomaly types & sub-modes, `APPEARANCE_DEFECT` geometry invariance, `JEPA_CONTEXT_MISMATCH` colorway validity, RGB disk round-trip, multi-object scenes, `/data` loader filters & error handling, CLI commands, and Phase 0 carried-over coverage gaps (`src/hfor/cli.py` degraded exit path and `src/hfor/schema/graph.py` defensive tree validation branches).
- **Docker & Cross-Host Verification**: Verify local WSL2 CPU (`make build-app`, `make check`, `make verify-hardened`, plus hardened `/data:ro` `hfor dataset inspect`) and remote Pop!_OS GPU host (`bsa@192.168.1.181`: `make build-gpu`, `make check-gpu`, `make verify-hardened-gpu`), followed by Phase 1 closure docs.

### Out of Scope

- Modifying `HierarchyGraph` v1.0.0 wire schema (`src/hfor/schema/{graph,dataset}.py`).
- External dataset downloads or new third-party dependencies in `Dockerfile` / `pyproject.toml`.
- Neural parent/child detectors (YOLO / Grounding DINO + SAM 2), pose canonicalization networks, or high-res patch tiling (Phase 2).
- DINOv2 embeddings & FAISS nominal memory bank (Phase 3).
- PyTorch JEPA predictor training, fused scoring, residual heatmaps, and Pass 2 vs. Pass 1 benchmarks (Phase 4).

---

## Key Design Contracts & Invariants

1. **RGB Internal Convention**: All generated images and textures are RGB `uint8` (`(H, W, 3)`); explicit BGR↔RGB conversion happens strictly at OpenCV disk I/O boundaries (`cv2.imwrite` / `cv2.imread`).
2. **Strict Determinism**: All procedural generation uses explicit `seed: int` and local `np.random.default_rng(seed)` instances with zero global RNG state mutation.
3. **`APPEARANCE_DEFECT` Geometry Invariance**: `stain`, `micro_scratch`, and `discoloration` are clipped strictly to the target node's raster mask so `contour_points`, `bbox`, and `relative_geometry` remain bit-for-bit identical to the matching nominal sample at the same seed/pose.
4. **`JEPA_CONTEXT_MISMATCH` Local Plausibility**: `colorway_mismatch`, `material_mismatch`, and `motif_swap` render valid nominal child parts that appear clean in isolation yet violate parent-conditioned colorway/material/context expectations.
5. **Docker-Only Execution**: Zero host mutations; all linting (`ruff`, `mypy --strict`), tests (`pytest`), builds, and `/data:ro` inspection checks run inside Docker containers.

---

## Task Breakdown & Routing Table

- [x] `P1-T1` Implement Pass 2 assembly archetypes, multi-colorway nominal material palettes, and geometry/defect primitives | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/datasets/archetypes.py` | Verify: `make lint`
- [x] `P1-T2` Implement deterministic RGB procedural textures, cluttered backgrounds, lighting/photometric perturbations, and `APPEARANCE_DEFECT` / `JEPA_CONTEXT_MISMATCH` injectors | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/datasets/textures.py` | Verify: `make lint`
- [x] `P1-T3` Implement deterministic single-object, multi-object scene, and split/manifest disk generator emitting `HierarchyGraph` v1.0.0 ground truth | Agent: Main | Model: Tier 1 | Files: `src/hfor/datasets/generator.py` | Verify: `make lint`
- [x] `P1-T4` Implement read-only `/data` dataset loader, mask reconstruction utility, `DatasetSummary` validator, and package exports | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/datasets/loader.py`, `src/hfor/datasets/__init__.py`, `src/hfor/__init__.py` | Verify: `make lint`
- [x] `P1-T5` Wire `hfor dataset generate` and `hfor dataset inspect` Typer CLI subcommands (`Annotated` `typer.Option`) | Agent: Subagent | Model: Tier 2 | Files: `src/hfor/cli.py` | Verify: `make lint`
- [x] `P1-T6` Add comprehensive dataset/anomaly/loader/CLI tests plus Phase 0 schema & CLI degraded-path coverage tests | Agent: Subagent | Model: Tier 2 | Files: `tests/test_datasets.py`, `tests/test_schema.py`, `tests/test_smoke.py` | Verify: `make lint && make test`
- [x] `P1-T7` Rebuild runtime image and verify local WSL2 CPU gates plus hardened `/data:ro` dataset inspection | Agent: Main | Model: Tier 2 | Files: `Makefile` (optional `/data:ro` smoke target) | Verify: `make build-app && make check && make verify-hardened`
- [ ] `P1-T8` Commit & push Phase 1 to `origin/secondpass`, verify CUDA/GPU gates on `bsa@192.168.1.181`, and complete Phase 1 closure docs | Agent: Main | Model: Tier 2 | Files: `docs/master_plan.md`, `docs/architecture.md`, `docs/phases/phase_1/implementation_plan.md`, `docs/phases/phase_1/status.md` | Verify: `ssh bsa@192.168.1.181 "... make build-gpu && make check-gpu && make verify-hardened-gpu"`

---

## Risks & Dependencies

1. **OpenCV BGR vs. RGB Channel Order**: Image generation produces RGB arrays while `cv2.imread` / `cv2.imwrite` expect BGR; enforce explicit conversion at I/O boundaries and test pixel RGB round-trips.
2. **CPU Texture Generation Latency**: Procedural `512x512` RGB textures and cluttered backgrounds must remain fully vectorized in NumPy/OpenCV so `pytest` and multi-sample generation run rapidly on CPU.
3. **Static Guarantees (`mypy --strict` & Ruff `B008`)**: Maintain strict NumPy/OpenCV typing (`NDArray[np.uint8]`, `NDArray[np.float64]`) and use `Annotated[..., typer.Option(...)]` for all new Typer CLI flags.
4. **Hardened Read-Only Runtime (`/data:ro`)**: `hfor dataset inspect` must perform zero writes outside `/tmp` so it runs cleanly inside the hardened `runtime` container (`read_only: true`, `cap_drop: [ALL]`).
5. **Untracked Directory Preservation**: Preserve local `dev_12_17_2026/` and remote `Nested_FD_python_impl/` untouched across all builds, commits, and syncs.
