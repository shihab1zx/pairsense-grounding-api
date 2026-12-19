# syntax=docker/dockerfile:1.6
# PairSense Grounding API - CPU image (TF-IDF primary, heuristic fallback).
# For the DeBERTa primary use Dockerfile.gpu or build with --build-arg INSTALL_DEBERTA=1.
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --prefix=/install .
ARG INSTALL_DEBERTA=0
RUN if [ "$INSTALL_DEBERTA" = "1" ]; then \
      pip install --prefix=/install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu" && \
      pip install --prefix=/install --index-url https://pypi.org/simple "transformers>=4.40,<5" sentencepiece protobuf; \
    fi

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_VERSION=track1-cons-l1.0-2026-12 \
    PRIMARY_KIND=tfidf \
    PRIMARY_PATH=/app/models/tfidf_directional.joblib \
    FALLBACK_KIND=heuristic \
    HEURISTIC_ENABLED=true \
    CACHE_ENABLED=true \
    ACCESS_LOG=false \
    PORT=8000
WORKDIR /app
RUN useradd --create-home --uid 10001 app
COPY --from=builder /install /usr/local
COPY models ./models
RUN chown -R app:app /app
USER app
EXPOSE 8000
# Respect the port assigned by the hosting platform (Render, Cloud Run, etc.).
# Docker's HEALTHCHECK uses the same variable so non-8000 deployments stay healthy.
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import os,urllib.request,sys; port=os.getenv('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/readyz', timeout=2).status==200 else 1)"
CMD ["sh", "-c", "exec python -m uvicorn pairsense.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-access-log"]
