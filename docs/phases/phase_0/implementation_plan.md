# Phase 0 Implementation Plan: Clean Orphan `secondpass` Branch Bootstrap

## Objective & Scope

Bootstrap the clean orphan `secondpass` branch (Pass 2) with zero files imported from `master` or `core`, carry over `AGENTS.md`, Pass 1 research/handoff documentation, and the shared `HierarchyGraph` (`schema_version = "1.0.0"`) schema contract from `firstpass`, and stand up a dual CPU/GPU Dockerized `hfor` v0.2.0 scaffold verified on both local WSL2 (CPU) and `bsa@192.168.1.181` (NVIDIA RTX 4070 Laptop GPU, 8 GB VRAM).

**Out of Scope**: Synthetic dataset generation (Phase 1), YOLO/Grounding DINO/SAM 2 neural detectors (Phase 2), DINOv2/FAISS memory bank implementation (Phase 3), and JEPA predictor training/fused scoring (Phase 4).

---

## Task Breakdown & Routing Table

- [x] `P0-T1` Create clean orphan `secondpass` branch & extract governance, research docs, and shared `src/hfor/schema/` v1.0.0 from `firstpass` | Agent: Main | Model: Tier 2 | Files: `AGENTS.md`, `docs/research/*`, `src/hfor/schema/*` | Verify: `git status -sb && ls -d dev_12_17_2026`
- [x] `P0-T2` Author `.gitignore`, `.dockerignore`, `docs/master_plan.md`, `docs/architecture.md`, `docs/phases/phase_0/implementation_plan.md`, `README.md` | Agent: Main | Model: Tier 2 | Files: `.gitignore`, `.dockerignore`, `docs/*`, `README.md` | Verify: `ls -la docs/ docs/phases/phase_0/`
- [x] `P0-T3` Author `pyproject.toml`, dual CPU/GPU multi-stage `Dockerfile`, `docker-compose.yml`, `docker-compose.gpu.yml`, and `Makefile` | Agent: Main | Model: Tier 2 | Files: `pyproject.toml`, `Dockerfile`, `docker-compose*.yml`, `Makefile` | Verify: `make build`
- [x] `P0-T4` Implement `src/hfor/{__init__.py,py.typed,runtime.py,cli.py}` and `tests/{test_smoke.py,test_schema.py}` | Agent: Main | Model: Tier 2 | Files: `src/hfor/*`, `tests/*` | Verify: `make lint && make test`
- [x] `P0-T5` Verify local WSL2 CPU Docker build, lint (`ruff` + `mypy --strict`), pytest, `health`, and hardened `runtime` container | Agent: Main | Model: Tier 2 | Files: N/A | Verify: `make check && make verify-hardened`
- [x] `P0-T6` Commit and push `secondpass` to `origin`, then sync and verify CUDA GPU (`nvidia-smi`, `make build-gpu`, `make check-gpu`, `make verify-hardened-gpu`) on `bsa@192.168.1.181` | Agent: Main | Model: Tier 2 | Files: N/A | Verify: `ssh bsa@192.168.1.181 "... make check-gpu && make verify-hardened-gpu"`
- [x] `P0-T7` Sync `docs/master_plan.md`, `docs/architecture.md`, write `docs/phases/phase_0/status.md`, and push closure docs | Agent: Main | Model: Tier 2 | Files: `docs/master_plan.md`, `docs/architecture.md`, `docs/phases/phase_0/status.md`, `docs/phases/phase_0/implementation_plan.md` | Verify: `git status -sb && git log -n 2`

---

## Risks & Dependencies

1. **PyTorch CUDA Wheel Resolution**: `https://download.pytorch.org/whl/cu126` must resolve Python 3.11 `torch>=2.5` and `torchvision>=0.20` cleanly and initialize CUDA on driver `580.178.04` inside Docker.
2. **Hardened Runtime vs. CUDA Driver**: `read_only: true`, `cap_drop: [ALL]`, and `noexec` on `/tmp` must allow `torch.cuda.is_available()` and `torch.matmul` on `cuda:0` under `nvidia-container-runtime`.
3. **Untracked Directory Preservation**: Do not run `git clean`; keep `dev_12_17_2026/` locally and `Nested_FD_python_impl/` on `bsa@192.168.1.181` intact.
