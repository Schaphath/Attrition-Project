# syntax=docker/dockerfile:1.7
# Image de l'API d'inférence (FastAPI). Le modèle fait partie de l'image :
# un tag d'image correspond à un modèle précis, que l'on peut tracer et redéployer.
#
# Construction (depuis la racine du projet) :
#   docker build -f Api/Dockerfile -t attrition-api .

# --------------------------------------------------------------------------
#  Étape 1 : installation des dépendances dans un environnement virtuel.
#  Cette étape n'est pas gardée dans l'image finale (plus légère, sans outils de build).
# --------------------------------------------------------------------------
FROM python:3.12.16-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv "$VIRTUAL_ENV" && pip install --upgrade pip
COPY Api/requirements_api.txt /tmp/requirements_api.txt
RUN pip install -r /tmp/requirements_api.txt

# --------------------------------------------------------------------------
#  Étape 2 : image d'exécution
# --------------------------------------------------------------------------
FROM python:3.12.16-slim-bookworm AS runtime

ARG VERSION=dev
LABEL org.opencontainers.image.title="attrition-api" \
      org.opencontainers.image.description="API d'inférence du projet Attrition (modèle inclus)" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="MIT"

# PYTHONPATH : le paquet partagé attrition/ est importable sans être installé.
# Les caches de numba (utilisé par SHAP) et de matplotlib vont dans /tmp :
# le reste du système de fichiers est en lecture seule (voir docker-compose).
# OMP_NUM_THREADS=1 : chaque requête calcule sur un seul cœur. Sans cela, des requêtes
# simultanées lancent chacune plusieurs threads et se gênent (bien plus lent sous charge).
ENV PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    MODEL_DIR=/app/Save_models \
    VERSION=${VERSION} \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/matplotlib

# Correctifs de sécurité Debian + libgomp (calcul parallèle d'XGBoost / LightGBM)
# + utilisateur sans privilèges, avec un identifiant fixe
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y --no-install-recommends libgomp1 ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 app && \
    useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

# Le venv appartient à root : l'utilisateur de l'application ne peut pas le modifier
COPY --from=builder /opt/venv /opt/venv

COPY attrition/ /app/attrition/
COPY Api/api.py Api/schemas.py Api/model_service.py /app/api/
COPY Save_models/attrition_pipeline.joblib Save_models/attrition_pipeline.json \
     Save_models/attrition_explainer.joblib /app/Save_models/

WORKDIR /app/api
USER 10001:10001

# La préparation de SHAP prend du temps au démarrage : on laisse 3 minutes avant
# de considérer le conteneur en échec (un premier test réussi le passe « healthy » aussitôt).
HEALTHCHECK --interval=30s --timeout=15s --start-period=180s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=10)"]

EXPOSE 8000
STOPSIGNAL SIGTERM
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
