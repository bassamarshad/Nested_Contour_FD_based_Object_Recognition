# Hierarchical Feature Object Recognition (`hfor` — Pass 1 / `firstpass`)

Modernized classical/geometric hierarchical contour recognition and micro-anomaly localization pipeline built on Python 3.11, OpenCV (`RETR_TREE`), vectorized Fourier Descriptors, and scikit-learn statistical scoring.

## Documentation

- [Master Plan](docs/master_plan.md)
- [System Architecture](docs/architecture.md)
- [Modernization Blueprint](docs/research/modernization_blueprint.md)

## Docker-Only Workflow

All builds, linting, typechecking, tests, and CLI executions run inside Docker containers with zero host Python mutations:

```bash
make build   # Build dev and runtime Docker images
make lint    # Run ruff check, ruff format --check, and mypy --strict
make test    # Run pytest with coverage
make health  # Run the self-contained runtime container health check
make check   # Run lint, test, and health in sequence
```
