# Phase 0 Status: Clean Orphan `secondpass` Branch Bootstrap & Dual CPU/GPU Harness

## Implemented Solution

- **Clean Orphan Branch (`secondpass`)**: Bootstrapped `secondpass` (`git checkout --orphan secondpass && git rm -rf .`) with zero files imported from `master` or `core`, carrying over only `AGENTS.md`, `docs/research/{modernization_blueprint,secondpass_handoff}.md`, and the shared `HierarchyGraph` (`schema_version = "1.0.0"`) contract (`src/hfor/schema/{__init__,graph,dataset}.py`) from `firstpass`. Preserved local untracked `dev_12_17_2026/` and remote untracked `Nested_FD_python_impl/` untouched.
- **Pass 2 Governance & Docs**: Authored `.gitignore`, `.dockerignore`, `README.md`, `docs/master_plan.md`, `docs/architecture.md`, and `docs/phases/phase_0/{implementation_plan,status}.md`.
- **Dual CPU/GPU Multi-Stage Docker Harness (`Dockerfile`, `docker-compose.yml`, `docker-compose.gpu.yml`, `Makefile`, `pyproject.toml`)**:
  - Parameterized `Dockerfile` (`ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`) installs `torch` + `torchvision` once in `base`, installs `timm`, `faiss-cpu`, `opencv-python-headless`, `pillow`, `numpy`, `pydantic`, `typer` in `deps`, and builds `dev` (`-e . --no-deps`) and wheel-installed hardened `runtime` (`--no-deps`) with non-root `appuser` (UID/GID `1000`), pre-created `/data` and `/models`, `TORCH_HOME` / `HF_HOME` routed to `/tmp`, `HOME=/tmp`, and `HEALTHCHECK`.
  - `docker-compose.yml` uses CPU images (`hfor-p2-dev:local`, `hfor-p2-runtime:local`) with `app` hardened via `read_only: true`, `/tmp` `tmpfs` (`rw,noexec,nosuid,size=1g`), `cap_drop: [ALL]`, and `no-new-privileges:true`.
  - `docker-compose.gpu.yml` switches `TORCH_INDEX_URL` to `https://download.pytorch.org/whl/cu126`, reserves 1 NVIDIA GPU, and tags non-colliding GPU images (`hfor-p2-gpu-dev:local`, `hfor-p2-gpu-runtime:local`).
- **Typed `hfor` v0.2.0 Package & Tests (`src/hfor/`, `tests/`)**:
  - `src/hfor/__init__.py`, `src/hfor/py.typed`, `src/hfor/runtime.py` (`DeviceInfo`, `detect_device`, `run_torch_smoke`, `run_faiss_smoke`, `run_schema_smoke`), and `src/hfor/cli.py` (`HealthReport`, `collect_health_report`, Typer commands `version`, `health [--require-cuda]`, `schema [--output]`).
  - `tests/test_smoke.py` and `tests/test_schema.py` covering CLI commands, CPU/CUDA device smoke tests, FAISS `IndexFlatL2` retrieval, and `HierarchyGraph` v1.0.0 + `DatasetManifest` validation.

## Execution Nuances & Deviations

- **Typer Options Under Ruff `B008` (`src/hfor/cli.py`)**: Ruff flagged `typer.Option(...)` in parameter defaults (`B008`); switched `health` and `schema` CLI parameters to `typing.Annotated[..., typer.Option(...)]` with plain Python defaults (`False` / `None`).
- **`torchvision` Mypy Override (`pyproject.toml`)**: `torchvision` lacks a PEP 561 `py.typed` marker, so `"torchvision"` was added alongside `"faiss"` and `"timm"` under `[[tool.mypy.overrides]]` (`ignore_missing_imports = true`) to satisfy `mypy --strict`.
- **Verified CPU vs. CUDA PyTorch Releases**: CPU index resolved `torch 2.16.0+cpu` / `torchvision 0.29.2+cpu`; CUDA 12.6 index resolved `torch 2.14.1+cu126` / `torchvision 0.29.1+cu126`. Both passed identical `hfor health` and `pytest` checks.

## Dead Ends (Do Not Repeat)

- **Using `typer.Option(...)` directly as a Python default value in `src/hfor/cli.py`**: Fails Ruff `B008`; always use `Annotated[..., typer.Option(...)]`.
- **Omitting `torchvision` from `[[tool.mypy.overrides]]`**: Fails `mypy --strict` with `import-untyped`.
- **Running Docker, git index locks, or SSH inside the standard sandbox**: Blocked by `/var/run/docker.sock`, `.git/index.lock`, and `/etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf` permissions; try sandboxed first if required, then run with `BypassSandbox: true`.

## Verification Evidence

All gates passed inside Docker on both hosts:

- **Local WSL2 CPU Host (`12 vCPU`)**:
  - `make build`: exited `0` (`hfor-p2-dev:local` and `hfor-p2-runtime:local` built).
  - `make lint`: exited `0` (`All checks passed!`, `8 files already formatted`, `Success: no issues found in 8 source files`).
  - `make test`: exited `0` (`9 passed in 4.05s`, `93%` total coverage across `420` statements).
  - `make health`: exited `0` (`"status": "ok"`, `"pass_track": "secondpass"`, `"torch_version": "2.16.0+cpu"`, `"torchvision_version": "0.29.2+cpu"`, `"timm_version": "1.0.32"`, `"faiss_version": "1.16.1"`, `"selected_device": "cpu"`, `"cuda_available": false`, `"torch_smoke_ok": true`, `"faiss_ok": true`, `"schema_ok": true`).
  - `make verify-hardened`: exited `0` (verified read-only `/app` via `(! touch /app/.ro_probe)`, `hfor version`, and `hfor schema --output /tmp/vh_schema.json`).
  - `git status -sb` & `ls -la`: confirmed clean workspace with zero stray caches and `dev_12_17_2026/` preserved untouched.
- **Remote Pop!_OS GPU Host (`bsa@192.168.1.181`, `NVIDIA GeForce RTX 4070 Laptop GPU`)**:
  - `make build-gpu`: exited `0` (`hfor-p2-gpu-dev:local` and `hfor-p2-gpu-runtime:local` built with `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`).
  - `docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm dev nvidia-smi`: exited `0` (`Driver Version: 580.178.04`, `CUDA Version: 13.0`, `NVIDIA GeForce RTX 4070 Laptop GPU`, `8188MiB`).
  - `make check-gpu` (`lint-gpu` + `test-gpu` + `health-gpu`): exited `0` (`All checks passed!`, `Success: no issues found in 8 source files`, `9 passed in 3.05s`, `93%` coverage, `hfor health --require-cuda` exited `0` with `"torch_version": "2.14.1+cu126"`, `"cuda_available": true`, `"cuda_version": "12.6"`, `"device_name": "NVIDIA GeForce RTX 4070 Laptop GPU"`, `"vram_total_mb": 7805`, `"torch_smoke_device": "cuda:0"`, `"torch_smoke_ok": true`, `"faiss_ok": true`, `"schema_ok": true`).
  - `make verify-hardened-gpu`: exited `0` (confirmed CUDA initialization and `hfor` CLI work under `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`), and `Nested_FD_python_impl/` preserved untouched.

## Next Phase Handoff

- **Immediate Entry Point**: Enter Planning Stage for **Phase 1** (`docs/phases/phase_1/implementation_plan.md`) — build the Pass 2 rich textured/cluttered synthetic dataset generator (`src/hfor/datasets/`) introducing `APPEARANCE_DEFECT` (surface stains, micro-scratches, discoloration) and `JEPA_CONTEXT_MISMATCH` anomalies alongside blurred/cluttered geometric anomalies, plus `/data:ro` dataset loaders emitting `HierarchyGraph` v1.0.0 ground truth.
- **Key Files to Read**:
  - `docs/master_plan.md`
  - `docs/architecture.md`
  - `docs/research/secondpass_handoff.md`
  - `src/hfor/schema/graph.py`
  - `src/hfor/schema/dataset.py`
- **Known Tech Debt / Open Questions**:
  - Phase 2/3/4 dependencies (`ultralytics`, `transformers` / Grounding DINO, `sam2`) will be added incrementally to `Dockerfile` (`deps`) and `pyproject.toml` when those phases begin so Phase 0/1 image rebuilds stay lightweight.
  - Line `114` of `src/hfor/cli.py` (`if report.status != "ok": raise typer.Exit(code=1)`) and lines `219-300` defensive branches in `src/hfor/schema/graph.py` can be covered via unit tests in Phase 1 as dataset/pipeline modules exercise degraded paths.
