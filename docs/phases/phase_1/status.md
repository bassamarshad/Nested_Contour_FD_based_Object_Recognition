# Phase 1 Status: Rich Textured/Cluttered Synthetic Dataset & Appearance/JEPA Micro-Anomaly Suite

## Implemented Solution

- **Archetypes, Nominal Colorways & Motif Candidates (`src/hfor/datasets/archetypes.py`)**:
  - Preserved all 3 Pass 1 canonical depth-2 assembly archetypes (`octagonal_sign`, `circular_badge`, `rectangular_plate`), exact `slot_id` trees, `extra_child_blueprint` definitions, `default_drift_offsets`, and geometric defect primitives (`notch`, `burr`, `squash`).
  - Added 3 distinct high-contrast nominal `ColorwayPalette` definitions per archetype (`MaterialAppearance` across `brushed_metal`, `anodized_grain`, `powder_coat`, `matte_enamel`, `machined_radial`), `motif_swap_candidates`, and `default_anomaly_targets` covering all 8 synthetic `AnomalyType` categories.
- **Vectorized RGB Procedural Textures & Anomaly Injectors (`src/hfor/datasets/textures.py`)**:
  - Implemented deterministic NumPy/OpenCV procedural backgrounds (`clean_studio`, `workbench_wood`, `concrete_speckle`, `grid_mat`, `cluttered_shapes`), surface material textures, distance-transform/Sobel rim bevel compositing, directional lighting + vignette, and optical blur/sensor noise (`apply_camera_degradation`).
  - Implemented `inject_appearance_defect` (`stain`, `micro_scratch`, `discoloration`) strictly clipped to the target node mask with tight `BoundingBox` localization, and `resolve_jepa_mismatch_appearance` (`colorway_mismatch`, `material_mismatch`, `motif_swap`).
- **Single-Object, Multi-Object Scene & Disk Generator (`src/hfor/datasets/generator.py`)**:
  - Implemented `RenderConfig` (`clean`, `nominal_textured`, `cluttered_stress` including `low_contrast_mode`), `generate_sample`, `generate_multi_object_scene`, `write_dataset_to_disk`, `generate_dataset`, and `generate_dataset_splits` emitting wire-compatible `HierarchyGraph` v1.0.0, `SampleRecord`, and `DatasetManifest` files (`images/`, `records/`, `graphs/`, `manifest.json`) with explicit RGB→BGR boundary conversion.
- **Read-Only `/data` Loader, Mask Reconstructor & CLI (`src/hfor/datasets/loader.py`, `src/hfor/datasets/__init__.py`, `src/hfor/__init__.py`, `src/hfor/cli.py`, `Makefile`)**:
  - Implemented `load_image_file` (`rgb`/`grayscale`), `load_manifest`, `load_sample`, `iter_dataset` (split/archetype/anomaly/is_anomalous filters), `render_node_masks`, and read-only `DatasetSummary` / `summarize_dataset`.
  - Wired `hfor dataset generate` and `hfor dataset inspect` Typer subcommands and added hardened `/data:ro` dataset inspection verification to `verify-hardened` and `verify-hardened-gpu` in `Makefile`.
- **Tests (`tests/test_datasets.py`, `tests/test_schema.py`, `tests/test_smoke.py`)**:
  - Added 8 comprehensive dataset/anomaly/loader/CLI test functions verifying RGB determinism, geometry & exterior pixel invariance for `APPEARANCE_DEFECT`, local plausibility for `JEPA_CONTEXT_MISMATCH`, multi-object scenes, disk round-trips, and CLI commands, plus Phase 0 defensive validation tests for `HierarchyGraph` and `hfor health` degraded exit codes.

## Execution Nuances & Deviations

- **Independent `SeedSequence` RNG Streams (`src/hfor/datasets/generator.py`)**: Spawned 5 child RNG streams (`pose`, `bg`, `tex`, `defect`, `cam`) from `np.random.SeedSequence(seed)` so `APPEARANCE_DEFECT` samples preserve identical backgrounds, poses, `contour_points`, `bbox`, and `relative_geometry` compared to nominal samples at the same seed.
- **Visible Target Mask Occlusion Guard (`src/hfor/datasets/generator.py`)**: When injecting `APPEARANCE_DEFECT` onto depth-1 slots (such as `central_bay` in `rectangular_plate`), higher-depth descendant masks are subtracted from the target mask before defect anchoring so localized defects are never occluded by depth-2 emblems.
- **Exception Hierarchy in `hfor dataset inspect` (`src/hfor/cli.py`)**: `inspect_dataset_command` catches `(FileNotFoundError, ValueError, pydantic.ValidationError)` explicitly; `Annotated[..., typer.Option(...)]` satisfied Ruff `B008` cleanly across all new CLI options.
- **Test Assertion Adjustment (`tests/test_datasets.py`)**: Used `AnomalyType.ABNORMAL_DEPTH` (instead of a non-existent `AnomalyType.UNKNOWN`) to verify `make_default_anomaly_spec` rejection of unsupported synthetic types.

## Dead Ends (Do Not Repeat)

- **Reusing `pts` across float64 and float32 branches in `textures.py`**: Triggers `mypy --strict` `assignment` errors; keep distinct typed variables (`bar_pts`) for float32 polygons.
- **Wrapping `round(...)` in `int(...)` on Python 3.11**: Triggers Ruff `RUF046` because `round(x)` already returns `int`.
- **Running Docker, git commit/push, or SSH inside the standard sandbox**: Blocked by `/var/run/docker.sock`, `.git/index.lock`, `.docker/buildx`, and `/etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf`; try sandboxed first if required, then retry with `BypassSandbox: true` using the identical `toolSummary`.

## Verification Evidence

All build, lint, typecheck, test, and hardened runtime gates passed inside Docker on both hosts:

- **Local WSL2 CPU Host (`12 vCPU`)**:
  - `make build-app`: exited `0` (`hfor-p2-runtime:local` built).
  - `make check` (`lint` + `test` + `health`): exited `0` (`All checks passed!`, `14 files already formatted`, `Success: no issues found in 14 source files`, `19 passed in 10.62s`, `92%` coverage across `1759` statements, `hfor health` `"status": "ok"` on `cpu`).
  - `make verify-hardened`: exited `0` (verified read-only `/app`, `hfor version`, `hfor schema --output /tmp/vh_schema.json`, and `hfor dataset inspect --dataset-dir /data --verify-files` against a generated 256×256 dataset mounted `:ro` inside hardened `app`).
- **Remote Pop!_OS GPU Host (`bsa@192.168.1.181`, `NVIDIA GeForce RTX 4070 Laptop GPU`)**:
  - `make build-gpu`: exited `0` (`hfor-p2-gpu-dev:local` and `hfor-p2-gpu-runtime:local` built cleanly on commit `9188df0`).
  - `make check-gpu`: exited `0` (`All checks passed!`, `14 files already formatted`, `Success: no issues found in 14 source files`, `19 passed in 8.68s`, `92%` coverage, `hfor health --require-cuda` `"status": "ok"` with `"selected_device": "cuda:0"`, `"device_name": "NVIDIA GeForce RTX 4070 Laptop GPU"`, `"vram_total_mb": 7805`).
  - `make verify-hardened-gpu`: exited `0` (verified CUDA initialization, read-only `/app`, and `/data:ro` `hfor dataset inspect --dataset-dir /data --verify-files` inside hardened `app`).

## Next Phase Handoff

- **Immediate Entry Point**: Enter Planning Stage for **Phase 2** (`docs/phases/phase_2/implementation_plan.md`) — implement `src/hfor/localization/` for neural parent/child detection & mask localization (YOLO / Grounding DINO + SAM 2), canonicalized parent frame alignment, and high-resolution multi-scale patch tiling inside parent masks.
- **Key Files to Read**:
  - `docs/master_plan.md`
  - `docs/architecture.md`
  - `docs/phases/phase_1/status.md`
  - `src/hfor/schema/graph.py`
  - `src/hfor/datasets/generator.py`
  - `src/hfor/datasets/loader.py`
- **Known Tech Debt / Open Questions**:
  - Phase 2 neural dependencies (`ultralytics`, `transformers` / Grounding DINO, `sam2`) need to be evaluated against the 8 GB RTX 4070 VRAM budget and added to `Dockerfile` (`deps`) + `pyproject.toml` with offline CPU unit-test stubs so `make test` remains 100% offline/CPU-deterministic on WSL2.
  - Ensure all Phase 2 model weights / caches route through `/models:ro` or `/tmp/.cache` (`HF_HOME`, `TORCH_HOME`) to preserve `read_only: true` runtime compatibility.
