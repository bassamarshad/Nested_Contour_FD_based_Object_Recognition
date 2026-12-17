# Hierarchical Feature Object Recognition (`hfor` — Pass 1 / `firstpass`)

Modernized classical/geometric hierarchical contour recognition and micro-anomaly localization pipeline built on Python 3.11, OpenCV (`RETR_TREE`), vectorized Fourier Descriptors, and scikit-learn statistical scoring.

## Documentation

- [Master Plan](docs/master_plan.md)
- [System Architecture](docs/architecture.md)
- [Modernization Blueprint](docs/research/modernization_blueprint.md)
- [Pass 2 Handoff](docs/research/secondpass_handoff.md)

## Docker-Only Workflow

All builds, linting, typechecking, tests, benchmarks, and CLI executions run inside Docker containers with zero host Python mutations:

```bash
make build            # Build dev and hardened runtime Docker images
make lint             # Run ruff check, ruff format --check, and mypy --strict
make test             # Run pytest with coverage
make health           # Run the hardened runtime container health check
make benchmark        # Run offline synthetic + multi-object CPU benchmark
make verify-hardened  # Verify read-only rootfs, cap_drop=ALL, and E2E CLI pipeline
make check            # Run lint, test, and health in sequence
```

## Hardened Runtime & `/data` Fixture Mounting

The `app` service runs as non-root `appuser` (`UID/GID 1000`) with a wheel-installed `runtime` stage (`read_only: true`, `/tmp` `tmpfs` with `noexec,nosuid`, `cap_drop: [ALL]`, `no-new-privileges:true`).

```bash
# Inspect an image or benchmark a mounted read-only /data fixture directory:
docker compose run --rm -v /path/to/fixtures:/data:ro app \
  benchmark --mode data --data-dir /data --output-json /tmp/data_bench.json
```
