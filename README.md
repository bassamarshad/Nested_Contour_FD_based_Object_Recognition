# HFOR (`secondpass` — Pass 2)

Hierarchical Feature Object Recognition & Micro-Anomaly Localization using neural parent/child localization, dense self-supervised embeddings (`timm` DINOv2), FAISS nominal memory banks, and a PyTorch JEPA latent predictor.

All development, linting, typechecking, testing, and inference run exclusively inside Docker containers (`docker compose` / `Makefile`).

## Quick Start (CPU — Local Dev Host)

```bash
# Build dev and hardened runtime images (hfor-p2-dev:local, hfor-p2-runtime:local)
make build

# Run ruff lint/format checks, mypy --strict, pytest with coverage, and runtime health
make check

# Verify read-only hardened runtime container
make verify-hardened
```

## Quick Start (CUDA GPU — Remote Host `bsa@192.168.1.181`)

```bash
# Build CUDA 12.6 dev and hardened runtime images (hfor-p2-gpu-dev:local, hfor-p2-gpu-runtime:local)
make build-gpu

# Run lint, GPU tests, and CUDA-required runtime healthcheck
make check-gpu

# Verify read-only hardened GPU runtime container
make verify-hardened-gpu
```

## CLI & Volume Conventions

- Mount external datasets read-only at `/data:ro` and pretrained model checkpoints/caches at `/models:ro`.
- Inspect runtime environment and CUDA/FAISS/Schema health:
  ```bash
  docker compose run --rm app health
  ```
- Export the shared `HierarchyGraph` (`schema_version = "1.0.0"`) JSON Schema:
  ```bash
  docker compose run --rm app schema
  ```
