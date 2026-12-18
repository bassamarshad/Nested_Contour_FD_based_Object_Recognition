# System Architecture (`secondpass` — Pass 2)

## 1. High-Level Pipeline

Pass 2 preserves the explicit parent–child spatial hierarchy and `HierarchyGraph` (`schema_version = "1.0.0"`) contract from Pass 1 while replacing classical edge/contour extraction and 42-D Fourier Descriptor statistics with neural localization, dense self-supervised visual embeddings, FAISS nominal memory banks, and a PyTorch JEPA latent predictor inside a dual CPU/GPU Dockerized runtime.

```mermaid
flowchart LR
    A["Input Image"] --> B["Neural Parent & Child Localization (YOLO / DINO + SAM 2)"]
    B --> C["Canonical Parent Frame & High-Res Patch Tiling"]
    C --> D["Dense Self-Supervised Embeddings (timm DINOv2)"]
    D --> E["FAISS Nominal Memory Bank (S_mem)"]
    D --> F["PyTorch JEPA Predictor (S_JEPA)"]
    C --> G["Structural Hierarchy Delta (S_struct)"]
    E --> H["Fused Micro-Anomaly Scorer"]
    F --> H
    G --> H
    H --> I["HierarchyGraph v1.0.0 JSON"]
    H --> J["Spatial Residual Heatmap Overlay"]
```

---

## 2. Package Layout (`src/hfor/`)

Phase 0 establishes the shared schema, device/runtime diagnostics, and CLI entrypoint; Phases 1–4 populate the remaining modules:

```text
src/hfor/
├── __init__.py          # Package metadata (v0.2.0) & public exports
├── py.typed             # PEP 561 typed package marker
├── runtime.py           # Phase 0: CUDA/CPU device detection, PyTorch, FAISS & schema smoke checks
├── cli.py               # Phase 0: Typer CLI (`hfor version`, `hfor health`, `hfor schema`)
├── schema/              # Shared v1.0.0: Canonical Pydantic parent-child graph & dataset contracts
├── datasets/            # Phase 1 (planned): Textured/cluttered synthetic & appearance/JEPA anomaly datasets
├── localization/        # Phase 2 (planned): Neural parent/child detection, masks, pose canonicalization & tiling
├── embeddings/          # Phase 3 (planned): Dense DINOv2 feature extraction & EmbeddingRef builders
├── memory_bank/         # Phase 3 (planned): Per-slot FAISS nominal memory bank & S_mem scoring
├── jepa/                # Phase 4 (planned): PyTorch JEPA predictor, training loop & JepaResidual scoring
├── anomaly/             # Phase 4 (planned): Fused (S_mem + S_JEPA + S_struct) scorer
├── viz/                 # Phase 4 (planned): Spatial residual heatmap & bounding-box anomaly overlays
└── benchmark/           # Phase 4 (planned): Pass 2 vs. Pass 1 cross-host evaluation suite
```

---

## 3. Core Architectural Invariants

1. **Hierarchy Preservation**: Every detected parent object maintains an explicit tree of child nodes (`parent_id`, `depth`, `relative_geometry`, `pose`, `bbox`, `contour_points`). Flattening into a single global embedding is prohibited.
2. **Pass 1 / Pass 2 Schema Continuity (`HierarchyGraph` v1.0.0)**: `src/hfor/schema/` (`graph.py`, `dataset.py`) is kept wire-compatible with `firstpass`. Pass 2 populates `HierarchyNode.embedding_ref` (`EmbeddingRef`), `HierarchyNode.jepa_residual` (`JepaResidual`), `StatisticalScores` (`memory_bank_score`, `jepa_residual_score`, `structural_delta_score`, `fused_anomaly_score`), and Pass 2 `AnomalyType` values (`appearance_defect`, `jepa_context_mismatch`).
3. **Offline/CPU Testability & GPU Runtime Parity**: Unit and integration tests run deterministically on CPU inside `docker-compose.yml` (WSL2 dev host) with zero external downloads or `master` assets, while identical code executes CUDA-accelerated via `docker-compose.gpu.yml` on `bsa@192.168.1.181`.
4. **Docker-First Isolation**:
   - Multi-stage `Dockerfile` (`base`, `deps`, `dev`, `builder`, `runtime`) running as non-root `appuser` (UID/GID `1000`), pre-created `/data` and `/models`, `HOME=/tmp`, and `HEALTHCHECK`.
   - `docker-compose.yml` hardens `app` with `read_only: true`, `/tmp` `tmpfs` (`rw,noexec,nosuid,size=1g`), `cap_drop: [ALL]`, and `no-new-privileges:true`.
   - Tool and model caches (`.pytest_cache`, `.ruff_cache`, `.mypy_cache`, `.coverage`, `TORCH_HOME`, `HF_HOME`) are routed to `/tmp` inside containers to keep bind-mounted workspaces clean.
5. **Strict Static Guarantees**: `mypy --strict` and `ruff check` + `ruff format --check` must pass with zero warnings across `src/` and `tests/`.

---

## 4. Compute & Deployment Topology

| Environment | Host / Access | Hardware | Container Runtime | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Local Dev Host** | WSL2 Linux (`x86_64`) | 12 vCPU, 31 GB RAM (CPU-only) | Docker `29.10.2`, Compose `v5.8.1` | Authoring, linting, `mypy --strict`, CPU unit tests, CPU `runtime` hardening checks |
| **Remote GPU Host** | `bsa@192.168.1.181` (`/home/bsa/development/bsa_dev/Nested_Contour_FD_based_Object_Recognition`) | Pop!_OS 24.04, NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM, driver `580.178.04`) | Docker `29.10.2`, `nvidia-container-runtime` | Primary CUDA training/inference/benchmark execution via `docker-compose.gpu.yml` |

---

## 5. Phase 0 Resolved Defaults & Decisions

1. **Parameterized Dual CPU/CUDA Docker Build**:
   - Single multi-stage `Dockerfile` parameterized by `ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`.
   - `base` installs `torch>=2.5,<3` and `torchvision>=0.20,<1` once from `${TORCH_INDEX_URL}`; `deps` installs `timm`, `faiss-cpu`, `opencv-python-headless`, `pillow`, `numpy`, `pydantic`, `typer` without re-pulling PyPI CUDA wheels on CPU builds; `dev`, `builder`, and `runtime` install `hfor` with `--no-deps`.
   - `docker-compose.gpu.yml` overrides `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`, reserves 1 NVIDIA GPU via `deploy.resources.reservations.devices`, and tags non-colliding images (`hfor-p2-dev:local`, `hfor-p2-runtime:local` for CPU; `hfor-p2-gpu-dev:local`, `hfor-p2-gpu-runtime:local` for GPU).
2. **`faiss-cpu` for Memory Bank Indexing**:
   - `faiss-cpu` is used in Phase 0–3 to avoid `faiss-gpu` CUDA wheel packaging conflicts and preserve the full 8 GB RTX 4070 VRAM budget for vision backbones, SAM 2/detectors, and JEPA training/inference.
3. **Cache & Read-Only Mount Routing**:
   - Pre-created `/data` and `/models` directories in `base` support `:ro` volume mounts for datasets and model weights while `app` stays `read_only: true` with `TORCH_HOME=/tmp/.cache/torch` and `HF_HOME=/tmp/.cache/huggingface`.
4. **Clean Orphan Branch Governance**:
   - `secondpass` carries zero files from `master` or `core`, importing only `AGENTS.md`, `docs/research/{modernization_blueprint,secondpass_handoff}.md`, and `src/hfor/schema/{__init__,graph,dataset}.py` from `firstpass`.
   - Local untracked `dev_12_17_2026/` and remote untracked `Nested_FD_python_impl/` are preserved untouched.
5. **Static Tooling & Verified Dependency Versions**:
   - `pyproject.toml` configures `mypy --strict` with `ignore_missing_imports = true` strictly for `["faiss", "timm", "torchvision"]`, and `src/hfor/cli.py` uses `typing.Annotated[..., typer.Option(...)]` to satisfy Ruff `B008`.
   - Verified baseline stack: Python `3.11.18`, PyTorch `2.16.0+cpu` / `2.14.1+cu126`, TorchVision `0.29.2+cpu` / `0.29.1+cu126`, `timm` `1.0.32`, `faiss-cpu` `1.16.1`, NumPy `2.4.6`, OpenCV `4.14.0`, Pydantic `2.14.4`.
