# Phase 0 Implementation Plan: Clean Branch Bootstrap, Governance & Dockerized Scaffold

## Objective & Scope

**Objective**: Establish a clean orphan `firstpass` branch, bootstrap the `docs/` governance structure per `AGENTS.md`, and stand up a verified multi-stage Dockerized Python 3.11 scaffold (`hfor`) with strict linting, typechecking, smoke tests, and runtime health verification.

**In-Scope**:
- Creating clean orphan branch `firstpass` with zero files carried over from `master` or `core`.
- Preserving untracked `dev_12_17_2026/` locally while ignoring it via `.gitignore` and `.dockerignore`.
- Bootstrapping `AGENTS.md`, `docs/research/modernization_blueprint.md`, `docs/master_plan.md`, `docs/architecture.md`, and `docs/phases/phase_0/{implementation_plan.md,status.md}`.
- Creating the multi-stage `Dockerfile`, `docker-compose.yml`, `Makefile`, `pyproject.toml`, `README.md`, `src/hfor/{__init__.py,cli.py}`, and `tests/test_smoke.py`.
- Verifying all builds, `ruff`, `mypy --strict`, `pytest`, and runtime container execution inside Docker.
- Committing local milestones and pushing `firstpass` to `origin`.

**Out-of-Scope**:
- Creating or building `secondpass` (deferred until `firstpass` Pass 1 is complete or explicitly kicked off).
- Implementing Phase 1+ domain schemas, synthetic datasets, Fourier descriptors, or statistical models.
- Modifying any host Python/pip environment.

---

## Task Breakdown & Routing Table

- [x] **P0-1: Create clean orphan branch `firstpass`** | Agent: Main | Model: Tier 2 | Files: git working tree | Verify: `ls -la` shows only `.git` and `dev_12_17_2026`
- [x] **P0-2: Bootstrap `.gitignore`, `.dockerignore`, `AGENTS.md`, and `docs/` hierarchy** | Agent: Main | Model: Tier 1 | Files: `.gitignore`, `.dockerignore`, `AGENTS.md`, `docs/master_plan.md`, `docs/architecture.md`, `docs/research/modernization_blueprint.md`, `docs/phases/phase_0/implementation_plan.md` | Verify: `git status` clean of unwanted files + local commit M1
- [x] **P0-3: Create `pyproject.toml`, `README.md`, `Dockerfile`, `docker-compose.yml`, and `Makefile`** | Agent: Main | Model: Tier 2 | Files: `pyproject.toml`, `README.md`, `Dockerfile`, `docker-compose.yml`, `Makefile` | Verify: `docker compose build dev app` exits 0
- [x] **P0-4: Implement `hfor` package scaffold (`__init__.py`, `cli.py`) and smoke tests (`test_smoke.py`)** | Agent: Main | Model: Tier 2 | Files: `src/hfor/__init__.py`, `src/hfor/cli.py`, `tests/test_smoke.py` | Verify: `docker compose run --rm lint` & `docker compose run --rm test` exit 0
- [x] **P0-5: Verify runtime container health check & commit Milestone 2** | Agent: Main | Model: Tier 2 | Files: `src/hfor/cli.py`, `tests/test_smoke.py` | Verify: `docker compose run --rm app health` outputs `"status": "ok"` & `"retr_tree_ok": true`
- [x] **P0-6: Close Phase 0 (`master_plan.md`, `implementation_plan.md`, `status.md`) & commit Milestone 3** | Agent: Main | Model: Tier 1 | Files: `docs/master_plan.md`, `docs/phases/phase_0/implementation_plan.md`, `docs/phases/phase_0/status.md` | Verify: `git status` clean
- [x] **P0-7: Push `firstpass` branch to `origin`** | Agent: Main | Model: Tier 2 | Files: remote `origin/firstpass` | Verify: `git push -u origin firstpass` exits 0

---

## Risks & Dependencies

1. **OpenCV Headless Runtime Dependencies in `python:3.11-slim`**: `opencv-python-headless` requires `libglib2.0-0` (and `libgomp1` for scikit-learn/OpenMP). Mitigated by installing both explicitly in the `base` stage of `Dockerfile`.
2. **Bind-Mount File Permissions**: Running `pytest`/`ruff`/`mypy` as non-root `appuser` (UID 1000) against bind-mounted `.:/app` can fail if host UID differs or pollute the workspace with cache files. Mitigated by directing `pytest`, `coverage`, `ruff`, and `mypy` caches to `/tmp` inside the container.
3. **Sandbox Socket/Git Lock Constraints**: Docker socket (`/var/run/docker.sock`) and `.git/index.lock` writes require running Docker and git write commands outside the standard sandbox (`BypassSandbox: true`).
4. **Preserving `dev_12_17_2026/`**: Must remain untouched on disk and ignored in `.gitignore` and `.dockerignore`.
