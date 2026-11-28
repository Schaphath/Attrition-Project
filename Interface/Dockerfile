# syntax=docker/dockerfile:1.7
# Image de l'interface des conseillers (Shiny for Python).
# Elle ne contient pas le modèle : elle passe toujours par l'API.
#
# Construction (depuis la racine du projet) :
#   docker build -f Interface/Dockerfile -t attrition-app .

FROM python:3.12.12-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv "$VIRTUAL_ENV" && pip install --upgrade pip
COPY Interface/requirements_interface.txt /tmp/requirements_interface.txt
RUN pip install -r /tmp/requirements_interface.txt


FROM python:3.12.12-slim-bookworm AS runtime

ARG VERSION=dev
LABEL org.opencontainers.image.title="attrition-app" \
      org.opencontainers.image.description="Interface web des conseillers du projet Attrition" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 app && \
    useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

# Seules les parties du paquet partagé utiles à l'interface : pas besoin de scikit-learn ici
COPY attrition/__init__.py attrition/config.py attrition/schema.py attrition/business.py /app/attrition/
COPY Interface/ /app/interface/

WORKDIR /app/interface
USER 10001:10001

HEALTHCHECK --interval=30s --timeout=15s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8511/', timeout=10)"]

EXPOSE 8511
STOPSIGNAL SIGTERM
# --proxy-headers : prêt pour un reverse proxy HTTPS placé devant en production
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8511", "--no-server-header", "--proxy-headers"]
