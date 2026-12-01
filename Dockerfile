# syntax=docker/dockerfile:1
#
# Build:  docker build -t fraud-detection .
# Run:    docker run -p 8000:8000 fraud-detection
#
# The trained model (models/model_<version>.json + metadata) is baked into the
# image when present at build time - run `python -m src.train` first.

# ---------- build stage: install dependencies into a virtualenv ----------
FROM python:3.13-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install -r /tmp/requirements.txt

# ---------- runtime stage: slim image with only the app and its venv ----------
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    LOG_FORMAT=json \
    API_WORKERS=1

# libgomp1: OpenMP runtime required by XGBoost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 fraudapi

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
# .dockerignore limits this to src/, requirements.txt and native model files
COPY --chown=fraudapi:fraudapi . .
RUN mkdir -p logs data models && chown fraudapi:fraudapi logs data models

USER fraudapi
EXPOSE 8000

# No curl in the image; use Python's standard library for the probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/', timeout=3).status == 200 else 1)"

# One worker per container: Prometheus metrics, rate limits and drift stats
# are kept per process, so scale by running more containers instead.
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers ${API_WORKERS} --proxy-headers"]
