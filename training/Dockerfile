# syntax=docker/dockerfile:1.7
# Image du trainer : duels champion / challenger, suivis dans MLflow (DagsHub).
# Construction (depuis la racine du projet) :
# docker build -f training/Dockerfile -t attrition-trainer .

FROM python:3.12.15-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv "$VIRTUAL_ENV" && pip install --upgrade pip
COPY training/requirements_train.txt /tmp/requirements_train.txt
RUN pip install -r /tmp/requirements_train.txt "psycopg[binary]==3.2.12"

FROM python:3.12.15-slim-bookworm AS runtime

ARG VERSION=dev
LABEL org.opencontainers.image.title="attrition-trainer" \
      org.opencontainers.image.description="Réentraînement champion / challenger du projet Attrition" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="MIT"

# data/ et models/ sont montés en volume : l'image ne contient que le code.
# MLFLOW_TRACKING_URI, _USERNAME et _PASSWORD viennent de l'environnement (docker compose).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    JOBLIB_TEMP_FOLDER=/tmp

RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 app && \
    useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app && \
    mkdir -p /app/models /app/data

COPY --from=builder /opt/venv /opt/venv
COPY attrition/ /app/attrition/
COPY training/*.py /app/training/

WORKDIR /app
USER 10001:10001

HEALTHCHECK --interval=30s --timeout=15s --start-period=30s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8095/health', timeout=10)"]

EXPOSE 8095
STOPSIGNAL SIGTERM
CMD ["python", "-m", "training.retrain_service"]
