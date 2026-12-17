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
RUN chown appuser:appuser /app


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


FROM base AS runtime

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

USER appuser
ENTRYPOINT ["hfor"]
CMD ["health"]
