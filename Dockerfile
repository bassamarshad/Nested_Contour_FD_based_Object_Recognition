FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser

WORKDIR /app
RUN mkdir -p /app /data && chown appuser:appuser /app /data


FROM base AS dev

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e ".[dev]"

ENV PYTEST_ADDOPTS="-o cache_dir=/tmp/.pytest_cache" \
    RUFF_CACHE_DIR="/tmp/.ruff_cache" \
    MYPY_CACHE_DIR="/tmp/.mypy_cache" \
    COVERAGE_FILE="/tmp/.coverage"

USER appuser
CMD ["bash"]


FROM base AS builder

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip wheel --no-cache-dir --wheel-dir /wheels .


FROM base AS runtime

LABEL org.opencontainers.image.title="hfor" \
      org.opencontainers.image.description="Hierarchical Feature Object Recognition and Micro-Anomaly Localization (Pass 1)" \
      org.opencontainers.image.version="0.1.0"

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels hfor \
    && rm -rf /wheels

ENV HOME="/tmp"

USER appuser
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 CMD ["hfor", "health"]
ENTRYPOINT ["hfor"]
CMD ["health"]
