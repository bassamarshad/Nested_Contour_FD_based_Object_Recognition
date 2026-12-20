# HFOR (`secondpass` — Pass 2)

Hierarchical Feature Object Recognition & Micro-Anomaly Localization using neural parent/child localization, dense self-supervised embeddings (`timm` DINOv2), FAISS nominal memory banks, and a PyTorch JEPA latent predictor.

All development, linting, typechecking, testing, and inference run exclusively inside Docker containers (`docker compose` / `Makefile`).

## Documentation

- [Master Plan](docs/master_plan.md)
- [System Architecture](docs/architecture.md)
- [Post-Phase 4 Roadmap](docs/research/post_phase4_roadmap.md)
- [Pass 2 Handoff](docs/research/secondpass_handoff.md)

## Quick Start (CPU — Local Dev Host)

```bash
# Build dev and hardened runtime images (hfor-p2-dev:local, hfor-p2-runtime:local)
make build

# Run ruff lint/format checks, mypy --strict, pytest with coverage, and runtime health
make check

# Verify read-only hardened runtime container
make verify-hardened
```

## Quick Start (CUDA GPU — Remote Host `xxx@100.100.1.1`)

```bash
# Build CUDA 12.6 dev and hardened runtime images (hfor-p2-gpu-dev:local, hfor-p2-gpu-runtime:local)
make build-gpu

# Run lint, GPU tests, and CUDA-required runtime healthcheck
make check-gpu

# Verify read-only hardened GPU runtime container
make verify-hardened-gpu
```

## Sample Test Images

Clean, repo-native RGB sample images (and their paired `HierarchyGraph` v1.0.0 JSON files) are included under [`samples/`](samples/) for verifying the pipeline immediately after `make build` / `make build-gpu`. They were generated with `--base-seed 1042` (`--profile clean --image-size 256`) so they are out-of-sample relative to the walkthrough's `--base-seed 42` training set:

| File | Role |
| :--- | :--- |
| [`samples/octagonal_sign_nominal.png`](samples/octagonal_sign_nominal.png) | Nominal RGB sample (`octagonal_sign`, 256×256) |
| [`samples/octagonal_sign_nominal_graph.json`](samples/octagonal_sign_nominal_graph.json) | Paired ground-truth `HierarchyGraph` (for `--backend oracle`) |
| [`samples/octagonal_sign_anomaly_discoloration.png`](samples/octagonal_sign_anomaly_discoloration.png) | Anomalous RGB sample (`appearance_defect` discoloration, 256×256) |
| [`samples/octagonal_sign_anomaly_discoloration_graph.json`](samples/octagonal_sign_anomaly_discoloration_graph.json) | Paired ground-truth `HierarchyGraph` (for `--backend oracle`) |

## Minimal Pipeline Walkthrough (Test Image)

This walkthrough runs completely **offline** (zero internet downloads) using the lightweight `neural_fpn` localizer and `multiscale_patch` encoder, and has been verified on **both** the CPU build (`hfor-p2-runtime:local`) and the CUDA 12.6 GPU build (`hfor-p2-gpu-runtime:local`, RTX 4070).

> **CPU vs. CUDA GPU:** Use `docker compose` for CPU runs. For CUDA GPU runs, set:
> ```bash
> COMPOSE_GPU="docker compose -f docker-compose.yml -f docker-compose.gpu.yml"
> ```
> and substitute `$COMPOSE_GPU` for `docker compose` and add `--device cuda:0` to each `hfor` command (and `--require-cuda` to `health`).

> **Note on bind-mount directories:** The `app` service runs as non-root `appuser` (UID/GID `1000`) with a read-only root filesystem (`read_only: true`). Create host output directories with `mkdir -p` before running `docker compose run` so Docker does not auto-create them owned by `root`.

### Step 0: Verify Installation

```bash
# CPU
docker compose run --rm app version
docker compose run --rm app health

# CUDA GPU
$COMPOSE_GPU run --rm app health --require-cuda
```

Confirmed outputs:
- `version`: `hfor 0.2.0 (secondpass)`
- `health`: `"status": "ok"`, `"torch_smoke_ok": true`, `"faiss_ok": true`, `"schema_ok": true` (and on GPU: `"selected_device": "cuda:0"`, `"cuda_available": true`, `"torch_smoke_device": "cuda:0"`).

### Step 1: Instant Localization Smoke Test (No Training Required)

Run parent/child localization, canonical cropping, and multi-scale patch tiling on the nominal sample using its paired `HierarchyGraph`:

```bash
mkdir -p /tmp/hfor_p2_demo/data /tmp/hfor_p2_demo/models /tmp/hfor_p2_demo/out

docker compose run --rm \
  -v "$PWD/samples:/samples:ro" \
  -v /tmp/hfor_p2_demo/out:/out \
  app localize run \
  --image /samples/octagonal_sign_nominal.png \
  --backend oracle \
  --graph /samples/octagonal_sign_nominal_graph.json \
  --canvas-size 128 \
  --tile-scales 32,64 \
  --output-dir /out/loc_oracle
```

Verified output summary: `"object_count": 1`, `"object_class": "octagonal_sign"`, `"node_count": 7`, `"tile_count": 45`, `"confidence": 1.0` (CPU `6.3 ms`, GPU `4.5 ms`). Artifacts are written to `/tmp/hfor_p2_demo/out/loc_oracle/` (`*_obj_0.json`, `*_canonical.png`, `*_tiles.json`).

| Key `localize run` Option | Default | Description |
| :--- | :--- | :--- |
| `--image` | *(required)* | Input RGB image path |
| `--backend` | `neural_fpn` | `neural_fpn`, `gdino_sam2`, `yolo_sam2`, or `oracle` |
| `--graph` | `None` | Ground-truth `HierarchyGraph` JSON (required for `oracle`) |
| `--weights` / `--sam-weights` | `None` | Local checkpoint path(s) for neural localizers |
| `--model-dir` | `/models` | Mounted directory containing cached pretrained weights |
| `--parent-prompts` / `--child-prompts` | `None` | Comma-separated text prompts for `gdino_sam2` |
| `--canvas-size` | `256` | Canonical parent crop resolution in pixels (`64`–`2048`) |
| `--tile-scales` | `64,128` | Comma-separated canonical tile sizes (`>= 16`) |
| `--output-dir` | `None` | Write graph JSON, canonical crop PNG, and tile manifest |
| `--device` | `auto` | PyTorch device: `auto`, `cpu`, or `cuda:0` |

### Step 2: Generate & Inspect a Minimal Dataset

Generate a deterministic 256×256 training dataset (`--base-seed 42`, disjoint from `samples/`):

```bash
docker compose run --rm \
  -v /tmp/hfor_p2_demo/data:/out \
  app dataset generate \
  --output-dir /out \
  --base-seed 42 \
  --image-size 256 \
  --profile clean \
  --golden 6 \
  --nominal 2 \
  --anomalies 1 \
  --include-pass1 \
  --include-pass2

docker compose run --rm \
  -v /tmp/hfor_p2_demo/data:/data:ro \
  app dataset inspect \
  --dataset-dir /data \
  --verify-files
```

Verified `dataset inspect` summary: `"sample_count": 60`, `"golden_count": 18`, `"nominal_val_count": 6`, `"anomaly_count": 36`, `"verified_samples": 60`, `"image_shapes": [[256, 256, 3]]`.

> **Real-world datasets:** Replace `dataset generate` with `dataset ingest-folder`, `dataset ingest-mvtec`, or `dataset ingest-visa` (supports `--mask-mode full_frame`, `foreground_otsu`, or `localizer`).

| Key `dataset generate` Option | Default | Description |
| :--- | :--- | :--- |
| `--output-dir` | *(required)* | Output directory for `manifest.json`, `images/`, `records/`, `graphs/` |
| `--base-seed` | `42` | Base deterministic RNG seed |
| `--golden` | `3` | Golden nominal samples per archetype |
| `--nominal` | `2` | Nominal validation samples per archetype |
| `--anomalies` | `1` | Anomalous samples per anomaly type/mode |
| `--image-size` | `512` | Square RGB resolution (`256`–`2048`) |
| `--profile` | `nominal_textured` | `nominal_textured`, `cluttered_stress`, or `clean` |
| `--include-pass1` / `--no-pass1` | `True` | Include Pass 1 geometric anomaly types |
| `--include-pass2` / `--no-pass2` | `True` | Include Pass 2 appearance and JEPA anomalies |

### Step 3: Train the Lightweight Offline Localizer (`neural_fpn`)

Train `HierarchicalMaskNet` using default encoder width (`--base-channels 24`):

```bash
# CPU (~26s)
docker compose run --rm \
  -v /tmp/hfor_p2_demo/data:/data:ro \
  -v /tmp/hfor_p2_demo/models:/out \
  app localize train-fpn \
  --dataset-dir /data \
  --output-dir /out \
  --epochs 40 \
  --image-size 128 \
  --base-channels 24

# CUDA GPU (~3s) — add --device cuda:0 with $COMPOSE_GPU
```

Verified metrics:
- **CPU:** `"final_loss": 0.1901`, `"mean_parent_iou": 0.9963`, `"train_seconds": 26.44`, `"checkpoint_path": "/out/fpn_localizer.pt"`
- **GPU (RTX 4070):** `"final_loss": 0.1802`, `"mean_parent_iou": 0.9970`, `"train_seconds": 3.06`, `"checkpoint_path": "/out/fpn_localizer.pt"`

| Key `localize train-fpn` Option | Default | Description |
| :--- | :--- | :--- |
| `--output-dir` | *(required)* | Writes `fpn_localizer.pt` and `train_metrics.json` |
| `--dataset-dir` | `None` | Dataset directory with `manifest.json` (synthesizes on the fly if omitted) |
| `--epochs` | `6` | Number of training epochs (`1`–`500`) |
| `--image-size` | `256` | FPN square input resolution (`64`–`1024`) |
| `--base-channels` | `24` | Encoder base channel width (`8`–`64`) |
| `--seed` | `42` | Deterministic training seed |
| `--device` | `auto` | `auto`, `cpu`, or `cuda:0` |

### Step 4: Build & Verify the Unified Pipeline Bundle

Fit the FAISS nominal memory bank, PyTorch JEPA latent predictor, and structural model into a checksummed bundle, then verify SHA-256 integrity:

```bash
docker compose run --rm \
  -v /tmp/hfor_p2_demo/data:/data:ro \
  -v /tmp/hfor_p2_demo/models:/models \
  app pipeline build \
  --dataset-dir /data \
  --output-dir /models/pipeline \
  --backend neural_fpn \
  --fpn-weights /models/fpn_localizer.pt \
  --jepa-epochs 40 \
  --canvas-size 128 \
  --tile-scales 32,64

docker compose run --rm \
  -v /tmp/hfor_p2_demo/models:/models:ro \
  app pipeline verify \
  --model-dir /models/pipeline
```

Verified metrics:
- **CPU:** `"object_count": 24`, `"final_val_loss": 0.0039`, `"mean_val_l2_residual": 0.0840`, `"train_time_ms": 6691`, `"verified": true`, `"file_count": 218`
- **GPU (RTX 4070):** `"object_count": 24`, `"final_val_loss": 0.0041`, `"mean_val_l2_residual": 0.0795`, `"train_time_ms": 2957`, `"peak_vram_mb": 35.89`, `"verified": true`, `"file_count": 218`

| Key `pipeline build` Option | Default | Description |
| :--- | :--- | :--- |
| `--dataset-dir` | *(required)* | Dataset directory containing `manifest.json` |
| `--output-dir` | *(required)* | Target bundle directory (`pipeline_manifest.json` + sub-artifacts) |
| `--backend` | `oracle` | `oracle`, `neural_fpn`, `gdino_sam2`, or `yolo_sam2` |
| `--fpn-weights` / `--yolo-weights` / `--sam-weights` | `None` | Local checkpoint path(s) for the chosen localizer |
| `--encoder` | `multiscale_patch` | `multiscale_patch` (offline) or `dinov2` |
| `--dinov2-model` / `--pretrained` / `--model-dir` | `vit_small_patch14_dinov2.lvd142m` / `False` / `/models` | Pretrained DINOv2 options |
| `--jepa-epochs` | `80` | JEPA predictor training epochs (`1`–`1000`) |
| `--canvas-size` / `--tile-scales` | `256` / `64,128` | Canonical crop size and comma-separated tile scales |
| `--calibrate-thresholds` / `--target-fpr` | `False` / `0.05` | Fit per-category operating thresholds from golden holdout |
| `--mem-trigger` | `None` | Optional override for global memory bank trigger (`1.25`) |
| `--device` | `auto` | `auto`, `cpu`, or `cuda:0` |

### Step 5: Inspect Nominal & Anomalous Test Images

Run end-to-end fused inspection on both committed sample images (add `--device cuda:0` with `$COMPOSE_GPU` for GPU):

```bash
# Nominal sample
docker compose run --rm \
  -v "$PWD/samples:/samples:ro" \
  -v /tmp/hfor_p2_demo/models:/models:ro \
  -v /tmp/hfor_p2_demo/out:/out \
  app inspect \
  --model-dir /models/pipeline \
  --image /samples/octagonal_sign_nominal.png \
  --backend neural_fpn \
  --fpn-weights /models/fpn_localizer.pt \
  --output-dir /out/nominal \
  --save-overlay \
  --save-panel

# Anomalous sample (appearance discoloration)
docker compose run --rm \
  -v "$PWD/samples:/samples:ro" \
  -v /tmp/hfor_p2_demo/models:/models:ro \
  -v /tmp/hfor_p2_demo/out:/out \
  app inspect \
  --model-dir /models/pipeline \
  --image /samples/octagonal_sign_anomaly_discoloration.png \
  --backend neural_fpn \
  --fpn-weights /models/fpn_localizer.pt \
  --output-dir /out/anomalous \
  --save-overlay \
  --save-panel
```

Verified outputs across both builds:

| Sample Image | Runtime | `object_class` | `is_anomalous` | `primary_anomaly_type` | `max_fused_score` | `max_memory_score` | `max_jepa_score` | `max_structural_score` |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `octagonal_sign_nominal.png` | CPU | `octagonal_sign` | `false` | `null` | `0.4582` | `0.8074` | `0.4296` | `0.2339` |
| `octagonal_sign_nominal.png` | GPU | `octagonal_sign` | `false` | `null` | `0.5402` | `0.8805` | `0.4482` | `0.3601` |
| `octagonal_sign_anomaly_discoloration.png` | CPU | `octagonal_sign` | `true` | `appearance_defect` | `4.3542` | `10.4295` | `0.4499` | `0.3170` |
| `octagonal_sign_anomaly_discoloration.png` | GPU | `octagonal_sign` | `true` | `appearance_defect` | `4.0848` | `9.7992` | `0.4296` | `0.3742` |

Each output directory contains:
- `inspect_summary.json` — scene-level JSON verdict and per-object scores
- `*_obj_0_inspected.json` — scored `HierarchyGraph` v1.0.0 with anomaly flags
- `*_overlay.png` — spatial residual heatmap overlaid on the input image (`--save-overlay`)
- `*_obj_0_panel.png` — 4-panel canonical diagnostic strip (`--save-panel`)

> **Oracle mode note:** To test without `neural_fpn`, build with `--backend oracle` and pass `--backend oracle --graph /samples/octagonal_sign_nominal_graph.json` to `inspect` (verified on both CPU and GPU: nominal `max_memory_score: 0.8261`, anomalous `6.8272`, `max_structural_score: 0.0`).

| Key `inspect` Option | Default | Description |
| :--- | :--- | :--- |
| `--model-dir` | *(required)* | Persisted Pass 2 pipeline bundle directory |
| `--image` | *(required)* | Path to input RGB image |
| `--backend` | `oracle` | `oracle`, `neural_fpn`, `gdino_sam2`, or `yolo_sam2` |
| `--fpn-weights` / `--yolo-weights` / `--sam-weights` | `None` | Local weights for the selected localizer |
| `--weights-model-dir` | `/models` | Local cache dir for pretrained weights |
| `--parent-prompts` / `--child-prompts` | `None` | Comma-separated prompts for `gdino_sam2` |
| `--graph` | `None` | Ground-truth `HierarchyGraph` JSON (required for `oracle`) |
| `--output-dir` | `None` | Directory to write JSON graphs, overlays, and panels |
| `--save-overlay` / `--no-save-overlay` | `True` | Save spatial residual overlay PNG |
| `--save-panel` / `--no-save-panel` | `False` | Save canonical 4-panel diagnostic strip PNG |
| `--onnx-dir` | `None` | Optional exported ONNX directory for dense visual encoder |
| `--verify-checksums` / `--no-verify-checksums` | `True` | Verify SHA-256 bundle checksums before loading |
| `--device` | `auto` | `auto`, `cpu`, or `cuda:0` |

**Inspecting your own image:** Mount its parent directory read-only (`-v /path/to/images:/data:ro`) and pass `--image /data/your_image.png`.

### Step 6: Optional — Batch Worker, HTTP Serving, & Cleanup

**Batch directory worker (`--once`):**

```bash
docker compose run --rm \
  -v "$PWD/samples:/samples:ro" \
  -v /tmp/hfor_p2_demo/models:/models:ro \
  -v /tmp/hfor_p2_demo/out:/out \
  app worker \
  --model-dir /models/pipeline \
  --input-dir /samples \
  --output-dir /out/batch \
  --backend neural_fpn \
  --fpn-weights /models/fpn_localizer.pt \
  --once \
  --save-overlays
```

Verified output (both CPU & GPU): `"processed_count": 2`, `"skipped_count": 0`, `"error_count": 0`, `"anomalous_images": 1`, writing `batch_report.json` plus per-image `.graph.json`, `.overlay.png`, and `.summary.json`.

**Stateless HTTP inspection service (`serve`):**

```bash
# Start server (use $COMPOSE_GPU and add --device cuda:0 for GPU)
docker compose run -d --name hfor_serve_demo --rm \
  -p 18080:8000 \
  -v /tmp/hfor_p2_demo/models:/models:ro \
  app serve \
  --model-dir /models/pipeline \
  --host 0.0.0.0 \
  --port 8000 \
  --backend neural_fpn \
  --fpn-weights /models/fpn_localizer.pt

# Verify readiness and inspect an image
curl -sf http://127.0.0.1:18080/health
curl -sf -F "file=@samples/octagonal_sign_nominal.png" http://127.0.0.1:18080/inspect
curl -sf -F "file=@samples/octagonal_sign_anomaly_discoloration.png" http://127.0.0.1:18080/inspect

# Stop the test server
docker stop hfor_serve_demo
```

Verified responses:
- `GET /health`: `"status": "ok"`, `"checksums_verified": true`, `"ready": true` (`"device": "cpu"` or `"cuda:0"`)
- `POST /inspect`: nominal `"anomalous_count": 0` (`is_anomalous: false`), anomalous `"anomalous_count": 1` (`is_anomalous: true`, `"primary_anomaly_type": "appearance_defect"`).

**Pretrained backbones (optional, requires internet once to cache into `/models`):**

- `hfor models cache-dinov2` / `cache-gdino-sam2` / `cache-yolo` — cache pretrained weights for offline `/models:ro` runs
- `hfor models export-onnx` — export a DINOv2 encoder to ONNX Runtime format

**Clean up temporary demo files:**

```bash
rm -rf /tmp/hfor_p2_demo
```

## CLI Command Reference

| Command | Purpose |
| :--- | :--- |
| `version` | Print installed `hfor` version (`secondpass`) |
| `health` | Run PyTorch/CUDA, FAISS, and `HierarchyGraph` schema checks (`--require-cuda`) |
| `schema` | Export the shared `HierarchyGraph` v1.0.0 JSON Schema |
| `dataset generate` | Generate a deterministic synthetic RGB dataset on disk |
| `dataset inspect` | Validate dataset manifest, records, graphs, and RGB image shapes |
| `dataset ingest-mvtec` / `ingest-visa` / `ingest-folder` | Ingest industrial datasets into `HierarchyGraph` v1.0.0 layout |
| `localize train-fpn` | Train the offline `HierarchicalMaskNet` FPN localizer |
| `localize run` | Run parent/child localization, canonicalization, and patch tiling on an image |
| `bank build` / `bank score` | Build or score a standalone FAISS nominal memory bank |
| `jepa train` / `jepa score` | Train or score a standalone PyTorch JEPA latent predictor |
| `pipeline build` / `pipeline verify` | Fit or SHA-256 verify a unified Pass 2 anomaly bundle |
| `inspect` | Run end-to-end fused micro-anomaly inspection on a single image |
| `worker` | Run the idempotent batch directory worker (`--once` or `--watch`) |
| `serve` | Start the stateless FastAPI HTTP inspection service |
| `benchmark` / `benchmark-compare` / `benchmark-accel` | Run accuracy, comparative matrix, or acceleration benchmarks |
| `models cache-dinov2` / `cache-gdino-sam2` / `cache-yolo` / `export-onnx` | Cache pretrained weights or export DINOv2 to ONNX |

## Volume Conventions

- Mount external datasets read-only at `/data:ro` and pretrained model checkpoints/caches at `/models:ro`.
- Use `docker compose run --rm app <command>` (the `app` image sets `ENTRYPOINT ["hfor"]`). When using the `dev` container (`docker compose run --rm dev ...`), prefix commands with `hfor`.
