ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

FROM python:3.11-slim AS base

ARG TORCH_INDEX_URL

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
RUN mkdir -p /app /data /models && chown appuser:appuser /app /data /models

RUN pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" \
    "torch>=2.5.0,<3.0.0" \
    "torchvision>=0.20.0,<1.0.0"


FROM base AS deps

RUN pip install --no-cache-dir \
    "timm>=1.0.0,<2.0.0" \
    "faiss-cpu>=1.8.0,<2.0.0" \
    "opencv-python-headless>=4.10.0,<5.0.0" \
    "pillow>=10.0.0,<12.0.0" \
    "numpy>=1.26.0,<3.0.0" \
    "pydantic>=2.7.0,<3.0.0" \
    "typer>=0.12.0,<1.0.0" \
    "transformers>=4.48.0,<6.0.0" \
    "ultralytics>=8.3.0,<9.0.0" \
    "fastapi>=0.115.0,<1.0.0" \
    "uvicorn>=0.30.0,<1.0.0" \
    "python-multipart>=0.0.9,<1.0.0" \
    "onnx>=1.16.0,<2.0.0" \
    "onnxruntime>=1.19.0,<2.0.0" \
    && if pip show opencv-python >/dev/null 2>&1; then pip uninstall -y opencv-python; fi \
    && pip install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless>=4.10.0,<5.0.0"


FROM deps AS dev

RUN pip install --no-cache-dir \
    "pytest>=8.2.0,<9.0.0" \
    "pytest-cov>=5.0.0,<6.0.0" \
    "ruff>=0.5.0,<1.0.0" \
    "mypy>=1.10.0,<2.0.0" \
    "httpx>=0.27.0,<1.0.0"

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps -e .

ENV PYTEST_ADDOPTS="-o cache_dir=/tmp/.pytest_cache" \
    RUFF_CACHE_DIR="/tmp/.ruff_cache" \
    MYPY_CACHE_DIR="/tmp/.mypy_cache" \
    COVERAGE_FILE="/tmp/.coverage" \
    TORCH_HOME="/tmp/.cache/torch" \
    HF_HOME="/tmp/.cache/huggingface" \
    YOLO_CONFIG_DIR="/tmp/.config/Ultralytics" \
    MPLCONFIGDIR="/tmp/.config/matplotlib" \
    TORCHINDUCTOR_CACHE_DIR="/tmp/.cache/torch_inductor" \
    TRITON_CACHE_DIR="/tmp/.cache/triton"

USER appuser
CMD ["bash"]


FROM deps AS builder

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .


FROM deps AS runtime

LABEL org.opencontainers.image.title="hfor-secondpass" \
      org.opencontainers.image.description="Hierarchical Feature Object Recognition and Micro-Anomaly Localization (Pass 2)" \
      org.opencontainers.image.version="0.2.0"

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-deps /wheels/*.whl \
    && rm -rf /wheels

ENV HOME="/tmp" \
    TORCH_HOME="/tmp/.cache/torch" \
    HF_HOME="/tmp/.cache/huggingface" \
    YOLO_CONFIG_DIR="/tmp/.config/Ultralytics" \
    MPLCONFIGDIR="/tmp/.config/matplotlib" \
    TORCHINDUCTOR_CACHE_DIR="/tmp/.cache/torch_inductor" \
    TRITON_CACHE_DIR="/tmp/.cache/triton"

USER appuser
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 CMD ["hfor", "health"]
ENTRYPOINT ["hfor"]
CMD ["health"]
