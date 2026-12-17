# Phase 4 Implementation Plan: Benchmarking, Runtime Container Hardening & Remote Host Verification

## Objective & Scope

**Objective**: Deliver a high-throughput cached inspection path and multi-object scene inspection API, build an offline end-to-end accuracy/localization/latency benchmarking suite (synthetic, multi-object, and mounted `/data` fixtures) exposed via `hfor benchmark`, harden the `runtime` Docker container (`read_only`, `cap_drop: ALL`, `no-new-privileges`, `HEALTHCHECK`, clean wheel install, `/data:ro` mount readiness), verify identical accuracy and runtime behavior across both the local WSL2 host and the remote Pop!_OS GPU host (`bsa@192.168.1.181`), and produce the `secondpass` readiness handoff.

**In-Scope**:
- **Cached Inspection & Multi-Object Scene API (`src/hfor/anomaly/scorer.py`, `src/hfor/anomaly/__init__.py`, `src/hfor/__init__.py`)**:
  - Add `compile_bank_scorers(bank)` to pre-compile per-archetype, per-slot `SlotStatisticalScorer` maps once per `NominalReferenceBank` while keeping `NominalReferenceBank` pure JSON and immutable.
  - Add optional `compiled_scorers` / `compiled_bank` support to `inspect_graph` and `inspect_image` (100% backwards-compatible with existing signatures) so repeated inspections avoid per-call `IsolationForest`/`OneClassSVM` refitting while producing bit-for-bit identical `InspectionReport` outputs.
  - Add `BankInspector` (holding a bank + pre-compiled scorers + `compile_time_ms`) and `inspect_scene(...) -> list[InspectionReport]` built on `extract_all_hierarchy_graphs` to inspect multi-object scenes.
  - Export `BankInspector`, `compile_bank_scorers`, and `inspect_scene` from `hfor.anomaly` and top-level `hfor`.
- **End-to-End Benchmarking & Evaluation Harness (`src/hfor/benchmark/`)**:
  - `metrics.py`: Immutable Pydantic v2 benchmark contracts (`BenchmarkEnvironment`, `LatencyStats`, `PipelineLatencyBreakdown`, `AnomalyTypeMetrics`, `SyntheticBenchmarkResult`, `MultiObjectBenchmarkResult`, `DataFixtureSampleSummary`, `DataDirBenchmarkResult`, `BenchmarkReport`), localization IoU & center-hit helpers (`compute_bbox_iou`, `evaluate_localization_match`), JSON persistence (`save_benchmark_report`, `load_benchmark_report`), and Markdown report formatter (`format_benchmark_markdown`).
  - `runner.py`:
    - `run_synthetic_benchmark`: trains a bank on `train_seed` (`golden` + `nominal_val`), evaluates on a **disjoint** `eval_seed` (clean + `nominal_jitter` nominal validation and all 3 archetypes × 6 Pass 1 anomaly types), reports FPR, TPR, precision, F1, archetype accuracy, slot recall, per-anomaly-type detection & localization IoU/center-hit rates, and cold vs. warm stage latency breakdowns (`bank_compile_ms`, `extract`, `match_and_score`, `overlay`, `total_warm`, `cold_sample_mean_ms`, `throughput_fps`).
    - `run_multi_object_benchmark` + `compose_multi_object_scene`: deterministically tiles multiple distinct archetypes onto multi-object canvases (nominal-only and mixed nominal+anomalous), evaluating `BankInspector.inspect_scene` count accuracy, class accuracy, anomaly detection accuracy, and per-scene/per-object latency.
    - `run_data_dir_benchmark`: evaluates a mounted `/data` directory in either `manifest` mode (contains `manifest.json` with ground-truth records) or `raw_images` mode (arbitrary `.png`/`.jpg`/`.jpeg`/`.bmp`/`.tif`/`.tiff` files inspected against a supplied or default bank), supporting read-only `/data:ro` mounts.
  - `__init__.py`: clean public exports.
- **CLI Integration (`src/hfor/cli.py`)**:
  - Add `hfor benchmark` (`--mode synthetic|data|all`, `--data-dir`, `--bank`, `--output-json`, `--output-md`, `--train-seed`, `--eval-seed`, `--nominal-per-archetype`, `--anomalies-per-type`, `--include-multi-object/--no-multi-object`, `--include-overlay/--no-overlay`).
- **Runtime Container Hardening & Workflow (`Dockerfile`, `docker-compose.yml`, `Makefile`, `README.md`)**:
  - `Dockerfile`: Add a `builder` stage building a clean wheel so `runtime` contains only installed site-packages (no leftover build sources in `/app`), pre-create `/data` mountpoint owned by `appuser`, set `HOME=/tmp` for read-only rootfs compatibility, add OCI labels and `HEALTHCHECK CMD ["hfor", "health"]`.
  - `docker-compose.yml`: Harden `app` service with `read_only: true`, `tmpfs: ["/tmp:rw,noexec,nosuid,size=512m"]`, `cap_drop: [ALL]`, and `security_opt: ["no-new-privileges:true"]`.
  - `Makefile` & `README.md`: Add `benchmark` and `verify-hardened` targets and document the full Pass 1 Dockerized CLI workflow and `/data:ro` fixture mounting.
- **Verification Suite (`tests/test_benchmark.py`, `tests/test_anomaly.py`, `tests/test_smoke.py`)**:
  - Unit and integration tests covering `BankInspector` parity and speedup, multi-object `inspect_scene`, `run_synthetic_benchmark`, `run_multi_object_benchmark`, `run_data_dir_benchmark` (`manifest` and `raw_images` modes), report JSON/Markdown serialization, and `hfor benchmark` CLI.
- **Cross-Host Verification (`bsa@192.168.1.181`) & `secondpass` Handoff (`docs/research/secondpass_handoff.md`)**:
  - Sync `firstpass` on `bsa@192.168.1.181`, run Docker-only `make build`, `make check`, hardened runtime checks, and `hfor benchmark` (synthetic + mounted `/data:ro` fixture), plus read-only GPU runtime checks (`nvidia-smi`, `docker info`) confirming readiness for `secondpass`.
  - Document side-by-side WSL2 vs. Pop!_OS Pass 1 benchmark baselines, shared `HierarchyGraph` v1.0.0 schema continuity contract, classical Pass 1 limitations, and `secondpass` bootstrap instructions in `docs/research/secondpass_handoff.md`.

**Out-of-Scope**:
- Creating or committing code on the `secondpass` branch (bootstrap happens in the next session after `firstpass` closes).
- Neural detectors, PyTorch, `timm`/`transformers`, FAISS/Qdrant, or GPU container builds (all belong to `secondpass`).
- Modifying or importing any files from legacy `master` or `core` branches.

---

## Task Breakdown & Routing Table

- [x] **P4-1: Implement `compile_bank_scorers`, `BankInspector` & multi-object `inspect_scene` (`src/hfor/anomaly/scorer.py`, `__init__.py`, `src/hfor/__init__.py`)** | Agent: Main | Model: Tier 1 | Files: `src/hfor/anomaly/scorer.py`, `src/hfor/anomaly/__init__.py`, `src/hfor/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P4-2: Implement benchmark schemas, localization/latency metrics, Markdown formatter & synthetic/multi-object/`/data` runners (`src/hfor/benchmark/`)** | Agent: Main | Model: Tier 1 | Files: `src/hfor/benchmark/__init__.py`, `src/hfor/benchmark/metrics.py`, `src/hfor/benchmark/runner.py` | Verify: `docker compose run --rm lint`
- [x] **P4-3: Add `hfor benchmark` CLI command & update top-level exports (`src/hfor/cli.py`, `src/hfor/__init__.py`)** | Agent: Main | Model: Tier 2 | Files: `src/hfor/cli.py`, `src/hfor/__init__.py` | Verify: `docker compose run --rm lint`
- [x] **P4-4: Harden `Dockerfile` runtime stage, `docker-compose.yml` security profile, `Makefile` targets & `README.md`** | Agent: Main | Model: Tier 2 | Files: `Dockerfile`, `docker-compose.yml`, `Makefile`, `README.md` | Verify: `make build && make health && make verify-hardened`
- [x] **P4-5: Write comprehensive test suites for `BankInspector`, multi-object scenes, benchmark runners, `/data` modes & CLI (`tests/`)** | Agent: Main | Model: Tier 2 | Files: `tests/test_benchmark.py`, `tests/test_anomaly.py`, `tests/test_smoke.py` | Verify: `docker compose run --rm lint && docker compose run --rm test`
- [x] **P4-6: Run local WSL2 hardened runtime verification, `/data:ro` fixture benchmark & capture baseline report; commit Milestone 4** | Agent: Main | Model: Tier 2 | Files: `hfor-dev:local`, `hfor-runtime:local` | Verify: `make check && make verify-hardened && make benchmark` exit 0 with clean workspace
- [x] **P4-7: Push `firstpass`, verify build/lint/test/hardened-runtime/benchmarks on `bsa@192.168.1.181` & check NVIDIA Docker readiness for `secondpass`** | Agent: Main | Model: Tier 1 | Files: remote workspace `/home/bsa/development/bsa_dev/Nested_Contour_FD_based_Object_Recognition` | Verify: remote `make build`, `make check`, `make verify-hardened`, `make benchmark`, and read-only `nvidia-smi` / `docker info` exit 0
- [x] **P4-8: Author `docs/research/secondpass_handoff.md`, sync `docs/architecture.md`, `docs/master_plan.md`, `docs/phases/phase_4/{implementation_plan,status}.md`, commit & push `firstpass`** | Agent: Main | Model: Tier 1 | Files: `docs/research/secondpass_handoff.md`, `docs/architecture.md`, `docs/master_plan.md`, `docs/phases/phase_4/implementation_plan.md`, `docs/phases/phase_4/status.md` | Verify: `git status -sb` clean, `make check` exit 0, `git push origin firstpass` exit 0

---

## Risks & Dependencies

1. **Read-Only Root Filesystem (`read_only: true`) with `noexec` `/tmp`**: OpenCV, NumPy/OpenBLAS, or scikit-learn occasionally probe `$HOME` or `/tmp` for temporary buffers/caches. Mitigated by setting `HOME=/tmp` in the `runtime` image, mounting `/tmp` as writable `tmpfs`, and explicitly testing `health`, `generate-dataset`, `train-bank`, `inspect`, and `benchmark` inside the hardened container with `read_only: true`, `cap_drop: [ALL]`, and `no-new-privileges:true`.
2. **Data Leakage in Synthetic Benchmarks**: Evaluating on the same seeds used to fit the `NominalReferenceBank` would artificially inflate accuracy and hide nominal variance edge cases. Mitigated by enforcing disjoint `train_seed` (default `42`) and `eval_seed` (default `1042`) in `run_synthetic_benchmark`.
3. **Multi-Object Scene Contour Separation**: Placing tiled objects too close together or across a low-contrast seam could merge outer contours under `RETR_TREE` or Otsu thresholding. Mitigated by rendering all tiled objects onto a unified uniform background (`background_intensity`) with generous inter-object margins (`>= 48 px` padding) and validating extracted tree counts match object counts.
4. **Remote Host Network / SSH Access**: Cross-host verification on `bsa@192.168.1.181` requires SSH access outside the local sandbox. Mitigated by completing and verifying all local WSL2 gates first, pushing to `origin/firstpass`, and running only the minimal SSH verification commands against the remote workspace while keeping all Python execution strictly inside Docker on the remote host.
5. **Strict Static Typing & Docker-Only Invariant**: All new benchmark modules (`platform`, `datetime`, `time`, `pathlib`, `pydantic`) and tests must pass `ruff check`, `ruff format --check`, and `mypy --strict` inside Docker with zero host Python mutations.
