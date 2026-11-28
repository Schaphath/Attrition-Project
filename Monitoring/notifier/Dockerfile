# syntax=docker/dockerfile:1.7
# Service d'envoi des emails : alertes, résultats de réentraînement, rapport hebdomadaire.
# Construction (depuis la racine du projet) :
#   docker build -f Monitoring/notifier/Dockerfile -t attrition-notifier .

FROM python:3.12.12-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv "$VIRTUAL_ENV" && pip install --upgrade pip
COPY Monitoring/notifier/requirements_notifier.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt


FROM python:3.12.12-slim-bookworm AS runtime

ARG VERSION=dev
LABEL org.opencontainers.image.title="attrition-notifier" \
      org.opencontainers.image.description="Emails d'alerte et rapport hebdomadaire du projet Attrition" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app

RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 app && \
    useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv
COPY attrition/__init__.py attrition/business.py /app/attrition/
COPY Monitoring/notifier/notifier.py Monitoring/notifier/emails.py /app/

WORKDIR /app
USER 10001:10001

HEALTHCHECK --interval=30s --timeout=15s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=10)"]

EXPOSE 8090
STOPSIGNAL SIGTERM
CMD ["python", "notifier.py"]
