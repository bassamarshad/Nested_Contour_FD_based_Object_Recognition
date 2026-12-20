# Hierarchical Feature Object Recognition (`hfor` — Pass 1 / `firstpass`)

Modernized classical/geometric hierarchical contour recognition and micro-anomaly localization pipeline built on Python 3.11, OpenCV (`RETR_TREE`), vectorized Fourier Descriptors, and scikit-learn statistical scoring.

> **CPU-only pipeline:** Pass 1 uses pure CPU classical computer vision (OpenCV, NumPy, SciPy, scikit-learn) and has no GPU image or CUDA dependency. For the neural CPU/CUDA pipeline, see the `secondpass` branch.

## Documentation

- [Master Plan](docs/master_plan.md)
- [System Architecture](docs/architecture.md)
- [Modernization Blueprint](docs/research/modernization_blueprint.md)
- [Pass 2 Handoff](docs/research/secondpass_handoff.md)

## Docker-Only Workflow

All builds, linting, typechecking, tests, benchmarks, and CLI executions run inside Docker containers with zero host Python mutations:

```bash
make build            # Build dev and hardened runtime Docker images (hfor-dev:local, hfor-runtime:local)
make lint             # Run ruff check, ruff format --check, and mypy --strict
make test             # Run pytest with coverage
make health           # Run the hardened runtime container health check
make benchmark        # Run offline synthetic + multi-object CPU benchmark
make verify-hardened  # Verify read-only rootfs, cap_drop=ALL, and E2E CLI pipeline
make check            # Run lint, test, and health in sequence
```

## Sample Test Images

Clean, repo-native sample images are included under [`samples/`](samples/) for verifying the pipeline immediately after `make build`. They were generated with `--seed 1042` so they are out-of-sample relative to the walkthrough's `--seed 42` reference bank:

| File | Role |
| :--- | :--- |
| [`samples/octagonal_sign_nominal.png`](samples/octagonal_sign_nominal.png) | Nominal `octagonal_sign` sample with jitter/noise (512×512) |
| [`samples/octagonal_sign_anomaly_missing_child.png`](samples/octagonal_sign_anomaly_missing_child.png) | Anomalous `octagonal_sign` sample (`missing_child` defect, 512×512) |

## Minimal Pipeline Walkthrough (Test Image)

Every command below runs inside the hardened `app` container (`read_only: true`, non-root `appuser` UID/GID `1000`, `cap_drop: [ALL]`) and completes in under 30 seconds total.

> **Note on bind-mount directories:** Create host output directories with `mkdir -p` before running `docker compose run` so Docker does not auto-create them owned by `root`.

### Step 0: Verify Installation

```bash
docker compose run --rm app version
docker compose run --rm app health
```

Verified outputs:
- `version`: `hfor 0.1.0`
- `health`: `"status": "ok"`, `"retr_tree_ok": true`, `"retr_tree_contours": 3`, `"retr_tree_max_depth": 2`

### Step 1: Standalone Single-Image Extraction (No Training Required)

Extract a pose-canonicalized `HierarchyGraph` v1.0.0 and Fourier/geometric descriptors directly from the nominal sample image:

```bash
mkdir -p /tmp/hfor_p1_demo

docker compose run --rm \
  -v "$PWD/samples:/samples:ro" \
  -v /tmp/hfor_p1_demo:/work \
  app extract \
  --input /samples/octagonal_sign_nominal.png \
  --output /work/extracted_graph.json
```

Verified output: `"status": "ok"`, `"graph_id": "extracted_octagonal_sign_nominal"`, `"node_count": 7`, `"max_depth": 2`, `"preprocess_method": "otsu"`, `"collapsed_concentric_count": 0`.

| Key `extract` Option | Default | Description |
| :--- | :--- | :--- |
| `--input`, `-i` | *(required)* | Input grayscale or color image path |
| `--output`, `-o` | `None` | Output path for `HierarchyGraph` JSON (prints to stdout if omitted) |
| `--method` | `otsu` | Segmentation method: `otsu`, `adaptive`, `fixed`, or `canny` |
| `--harmonics` | `10` | Number of EFD and Persoon-Fu harmonics (`2`–`64`) |
| `--concentric-filter` / `--no-concentric-filter` | `True` | Collapse concentric duplicate border contours |
| `--object-class` | `unknown` | Optional object class label stored on the graph |

### Step 2: Generate a Minimal Synthetic Dataset

Generate a deterministic synthetic dataset (`--seed 42`, disjoint from `samples/`):

```bash
docker compose run --rm \
  -v /tmp/hfor_p1_demo:/work \
  app generate-dataset \
  --output /work/dataset \
  --seed 42 \
  --golden-per-archetype 2 \
  --nominal-per-archetype 2 \
  --anomalies-per-type 1
```

Verified output: `"dataset_name": "hfor_synthetic_v1"`, `"sample_count": 30`, `"golden_count": 6`, `"nominal_val_count": 6`, `"anomaly_count": 18`.

| Key `generate-dataset` Option | Default | Description |
| :--- | :--- | :--- |
| `--output`, `-o` | *(required)* | Output directory for `manifest.json`, `images/`, `records/`, `graphs/` |
| `--seed` | `42` | Base deterministic RNG seed |
| `--golden-per-archetype` | `3` | Clean golden samples per archetype (`>= 1`) |
| `--nominal-per-archetype` | `2` | Nominal jittered samples per archetype (`>= 0`) |
| `--anomalies-per-type` | `1` | Anomalous samples per anomaly type and archetype (`>= 0`) |

### Step 3: Train a Nominal Reference Bank

Fit a statistical `NominalReferenceBank` from the nominal splits (`golden,nominal_val`):

```bash
docker compose run --rm \
  -v /tmp/hfor_p1_demo:/work \
  app train-bank \
  --dataset /work/dataset \
  --output /work/bank.json
```

Verified output: `"status": "ok"`, `"archetypes": ["circular_badge", "octagonal_sign", "rectangular_plate"]`, `"slot_counts": {"circular_badge": 6, "octagonal_sign": 7, "rectangular_plate": 9}`, `"sample_counts": {"circular_badge": 4, "octagonal_sign": 4, "rectangular_plate": 4}`.

| Key `train-bank` Option | Default | Description |
| :--- | :--- | :--- |
| `--dataset`, `-d` | *(required)* | Dataset directory containing `manifest.json` |
| `--output`, `-o` | *(required)* | Output path for `NominalReferenceBank` JSON |
| `--splits` | `golden,nominal_val` | Comma-separated splits to fit (`golden`, `nominal_val`, `anomaly_test`) |
| `--method` | `otsu` | Segmentation method: `otsu`, `adaptive`, `fixed`, or `canny` |
| `--harmonics` | `10` | EFD and Persoon-Fu harmonic count (`2`–`64`) |

### Step 4: Inspect Nominal & Anomalous Test Images

Inspect both committed sample images against `/work/bank.json`:

```bash
# Nominal sample — exits 0
docker compose run --rm \
  -v "$PWD/samples:/samples:ro" \
  -v /tmp/hfor_p1_demo:/work \
  app inspect \
  --input /samples/octagonal_sign_nominal.png \
  --bank /work/bank.json \
  --output-graph /work/nominal_graph.json \
  --output-overlay /work/nominal_overlay.png \
  --output-report /work/nominal_report.json \
  --fail-on-anomaly

# Anomalous sample (missing child) — exits 2 because --fail-on-anomaly is set
docker compose run --rm \
  -v "$PWD/samples:/samples:ro" \
  -v /tmp/hfor_p1_demo:/work \
  app inspect \
  --input /samples/octagonal_sign_anomaly_missing_child.png \
  --bank /work/bank.json \
  --output-graph /work/anomaly_graph.json \
  --output-overlay /work/anomaly_overlay.png \
  --output-report /work/anomaly_report.json \
  --fail-on-anomaly
```

> **Expected exit code:** With `--fail-on-anomaly`, `inspect` exits `0` for nominal images and intentionally exits **`2`** when an anomaly is detected (useful for CI or automated gating).

Verified outputs:

| Sample Image | Exit Code | `status` | `object_class` | `is_anomalous` | `max_fused_score` | `matched_slot_count` | `anomaly_types` |
| :--- | ---: | :--- | :--- | :--- | ---: | :--- | :--- |
| `octagonal_sign_nominal.png` | `0` | `ok` | `octagonal_sign` | `false` | `0.2881` | `7 / 7` | `[]` |
| `octagonal_sign_anomaly_missing_child.png` | `2` | `anomalous` | `octagonal_sign` | `true` | `2.0000` | `6 / 7` | `["missing_child"]` |

| Key `inspect` Option | Default | Description |
| :--- | :--- | :--- |
| `--input`, `-i` | *(required)* | Input grayscale or color image path |
| `--bank`, `-b` | *(required)* | `NominalReferenceBank` JSON path |
| `--object-class` | `None` | Optional target class (auto-detected if omitted) |
| `--output-graph`, `-g` | `None` | Output path for scored `HierarchyGraph` JSON |
| `--output-overlay`, `-v` | `None` | Output path for annotated defect overlay PNG |
| `--output-report`, `-r` | `None` | Output path for detailed `InspectionReport` JSON |
| `--fail-on-anomaly` / `--no-fail-on-anomaly` | `False` | Exit with code `2` when an anomaly is detected |

**Inspecting your own image:** Mount its parent directory read-only (`-v /path/to/images:/data:ro`) and pass `--input /data/your_image.png`.

### Step 5: Benchmark the Generated Dataset & Clean Up

```bash
docker compose run --rm \
  -v /tmp/hfor_p1_demo/dataset:/data:ro \
  -v /tmp/hfor_p1_demo:/work \
  app benchmark \
  --mode data \
  --data-dir /data \
  --bank /work/bank.json \
  --output-json /work/benchmark.json \
  --output-md /work/benchmark.md
```

Verified output: `"mode": "manifest"`, `"sample_count": 30`, `"anomalous_predicted_count": 18`, `"archetype_accuracy": 1.0`, `"detection_accuracy": 1.0`, `"mean_ms": 55.708`.

| Key `benchmark` Option | Default | Description |
| :--- | :--- | :--- |
| `--mode`, `-m` | `synthetic` | `synthetic`, `data`, or `all` |
| `--data-dir`, `-d` | `None` | Mounted fixture directory (required for `data` or `all`) |
| `--bank`, `-b` | `None` | Optional `NominalReferenceBank` JSON path |
| `--output-json`, `-o` | `None` | Write full `BenchmarkReport` JSON |
| `--output-md` | `None` | Write Markdown benchmark summary |
| `--train-seed` / `--eval-seed` | `42` / `1042` | Disjoint seeds for synthetic evaluation |
| `--nominal-per-archetype` / `--anomalies-per-type` | `4` / `1` | Synthetic evaluation counts per class/type |
| `--include-multi-object` / `--no-multi-object` | `True` | Include multi-object scene benchmark |
| `--include-overlay` / `--no-overlay` | `True` | Measure overlay rendering latency |

**Clean up temporary demo files:**

```bash
rm -rf /tmp/hfor_p1_demo
```

## CLI Command Reference

| Command | Purpose |
| :--- | :--- |
| `version` | Print installed `hfor` version (`0.1.0`) |
| `health` | Run runtime stack and 3-level `RETR_TREE` contour hierarchy diagnostics |
| `schema` | Emit canonical `HierarchyGraph` v1.0.0 JSON Schema |
| `generate-dataset` | Generate a deterministic synthetic golden and micro-anomaly dataset |
| `extract` | Extract a pose-canonicalized `HierarchyGraph` and descriptors from one image |
| `train-bank` | Fit and persist a `NominalReferenceBank` from a dataset |
| `inspect` | Inspect an image against a `NominalReferenceBank` and localize micro-anomalies |
| `benchmark` | Run offline CPU accuracy, localization, and latency benchmarks |

## Hardened Runtime & `/data` Fixture Mounting

The `app` service runs as non-root `appuser` (`UID/GID 1000`) with a wheel-installed `runtime` stage (`read_only: true`, `/tmp` `tmpfs` with `noexec,nosuid`, `cap_drop: [ALL]`, `no-new-privileges:true`).

```bash
# Inspect an image or benchmark a mounted read-only /data fixture directory:
docker compose run --rm -v /path/to/fixtures:/data:ro app \
  benchmark --mode data --data-dir /data --output-json /tmp/data_bench.json
```

Use `docker compose run --rm app <command>` (`app` sets `ENTRYPOINT ["hfor"]`). When using the `dev` container, prefix commands with `hfor`.
