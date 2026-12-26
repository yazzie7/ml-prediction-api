# syntax=docker/dockerfile:1
#
# Multi-stage build:
#   base    - Python + runtime dependencies, shared by the next two stages
#   train   - downloads the dataset and trains the model
#   runtime - the API, with the trained model copied in (the final image)
#
# Training and serving use the same `base` layer, so the model is always
# loaded by the exact scikit-learn version that saved it.

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first: this layer is reused until the requirements change.
# The lock pins every package to an exact version, so rebuilding the image
# later installs the same versions instead of whatever is newest that day.
COPY requirements.txt requirements.lock ./
RUN pip install -r requirements.txt -c requirements.lock

COPY src/ src/


FROM base AS train

# Needs network access to download the California Housing dataset.
RUN python -m ml_api.train --output /app/models/model.joblib


FROM base AS runtime

# Run as an unprivileged user; the app only needs to read its files.
RUN useradd --create-home --uid 10001 app
# The whole directory: the model and its metadata (model.json) travel together.
COPY --from=train /app/models/ /app/models/

ENV MODEL_PATH=/app/models/model.joblib
# Numeric UID so orchestrators (e.g. Kubernetes runAsNonRoot) can verify it.
USER 10001
EXPOSE 8000

# /health returns 503 when the model is unusable, so this marks such a
# container unhealthy too, not only one whose server is down.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-m", "ml_api.healthcheck"]

# Exec form: uvicorn runs as PID 1 and receives SIGTERM from `docker stop`
# directly, so it can finish in-flight requests before exiting.
# The log config replaces uvicorn's access log with the app's own, which also
# has the request ID and duration (see src/ml_api/request_log.py).
CMD ["uvicorn", "ml_api.api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--log-config", "src/ml_api/log_config.json"]
