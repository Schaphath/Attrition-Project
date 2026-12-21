# syntax=docker/dockerfile:1.7
# Job de surveillance du modèle : dérive des données (Evidently) et performance réelle.
# Construction depuis la racine du projet.
# docker build -f monitoring/evidently/Dockerfile -t attrition-evidently .

FROM python:3.12.15-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv "$VIRTUAL_ENV" && pip install --upgrade pip
COPY monitoring/evidently/requirements_evidently.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

FROM python:3.12.15-slim-bookworm AS runtime

ARG VERSION=dev
LABEL org.opencontainers.image.title="attrition-evidently" \
      org.opencontainers.image.description="Surveillance du modèle Attrition (dérive et performance réelle)" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    REFERENCE_PATH=/app/reference/churn_clean.csv \
    REPORTS_DIR=/app/reports

RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 app && \
    useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app && \
    mkdir -p /app/reports /app/reference && chown app:app /app/reports

COPY --from=builder /opt/venv /opt/venv
# Du paquet partagé : calcul de rentabilité et correspondance variables / colonnes en base
COPY attrition/__init__.py attrition/business.py attrition/config.py /app/attrition/
COPY monitoring/evidently/drift_job.py /app/drift_job.py

WORKDIR /app
USER 10001:10001

HEALTHCHECK --interval=30s --timeout=15s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8085/metrics', timeout=10)"]

EXPOSE 8085
STOPSIGNAL SIGTERM
CMD ["python", "drift_job.py"]
