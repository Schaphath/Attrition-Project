"""API d'inférence du projet Attrition.

Routes :
    GET / nom, --version, statut
    GET /health --état du service (utilisé par le healthcheck Docker)
    GET /model --fiche du modèle servi (métriques, seuil, équité…)
    POST /predict --score d'un client (clé API requise)
    POST /predict/batch --score d'un lot de clients + bilan de campagne (clé API requise)
    POST /explain --score + facteurs explicatifs + actions de rétention (clé API requise)
    GET /metrics --métriques Prometheus

Lancer en local :
    uvicorn api:app --app-dir Api --port 8000
    uvicorn api:app --port 8000
puis ouvrir http://127.0.0.1:8000/docs
"""

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import sklearn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from model_service import IntegrityError, ModelService
from prometheus_client import Counter, Histogram, Info
from prometheus_fastapi_instrumentator import Instrumentator
from schemas import (
    BatchRequest,
    BatchResponse,
    Client,
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
)

import attrition
from attrition import business
from attrition.config import MODELS_DIR
from attrition.schema import consistency_errors

# ==========================================================================
#  Configuration
# ==========================================================================
# En local, on lit le .env à la racine du projet. Dans Docker il n'existe pas
# (exclu par .dockerignore) et les variables viennent de docker compose.
# override=False : une variable déjà définie n'est jamais écrasée.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("attrition_api")

MODEL_DIR = Path(os.getenv("MODEL_DIR") or MODELS_DIR)
MODEL_VERSION = os.getenv("VERSION") or attrition.__version__
API_KEY = os.getenv("API_KEY")
# Empreinte attendue du modèle, facultative. Si elle est fournie (par la CI ou le
# docker-compose), un modèle modifié est refusé même si sa fiche l'a été aussi.
MODEL_SHA256 = os.getenv("MODEL_SHA256") or None
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "true").lower() == "true"

# Taille maximale d'une requête : un lot de 1 000 clients pèse environ 600 Ko
MAX_BODY_BYTES = 2 * 1024 * 1024
MIN_API_KEY_LENGTH = 24


def check_api_key_configuration(key: str | None) -> None:
    """Refuse de démarrer avec une clé absente, trop courte ou laissée à sa valeur d'exemple."""
    if not key:
        raise RuntimeError("La variable API_KEY n'est pas définie.")
    if len(key) < MIN_API_KEY_LENGTH or key.lower().startswith("change-me"):
        raise RuntimeError(
            f"API_KEY est trop faible (au moins {MIN_API_KEY_LENGTH} caractères aléatoires). "
            'Générez-en une avec : python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )


# ==========================================================================
#  Métriques Prometheus (uniquement des agrégats, jamais de donnée client)
# ==========================================================================
PREDICTIONS_TOTAL = Counter(
    "attrition_predictions_total", "Clients scorés, par décision", ["decision", "model_version"]
)
CHURN_PROBABILITY = Histogram(
    "attrition_churn_probability",
    "Probabilité de départ renvoyée",
    ["model_version"],
    buckets=[0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
INFERENCE_SECONDS = Histogram(
    "attrition_inference_seconds",
    "Temps de calcul du modèle seul (hors réseau et validation)",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
BATCH_SIZE = Histogram(
    "attrition_batch_size", "Nombre de clients par lot", buckets=[1, 10, 50, 100, 250, 500, 1000]
)
VALIDATION_ERRORS = Counter(
    "attrition_validation_errors_total", "Requêtes refusées pour données incohérentes", ["endpoint"]
)
MODEL_INFO = Info("attrition_model", "Modèle actuellement servi par l'API")


# ==========================================================================
#  Démarrage
# ==========================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    check_api_key_configuration(API_KEY)

    # La version de scikit-learn est loguée exprès : un écart avec celle de
    # l'entraînement est la première chose à vérifier si les prédictions dérapent.
    logger.info("Chargement du modèle depuis %s (scikit-learn %s)", MODEL_DIR, sklearn.__version__)
    try:
        app.state.service = ModelService.load(MODEL_DIR, pinned_sha256=MODEL_SHA256)
    except IntegrityError:
        logger.critical("Contrôle d'intégrité du modèle échoué : démarrage annulé.")
        raise

    card = app.state.service.card
    MODEL_INFO.info({
        "version": MODEL_VERSION,
        "algorithm": str(card.get("model", "inconnu")),
        "threshold": str(card.get("decision_threshold", "")),
        "trained_at": str(card.get("trained_at", "")),
    })
    logger.info("Modèle prêt : %s, seuil %.2f, version %s.", card.get("model"), app.state.service.threshold,
                MODEL_VERSION)
    yield
    app.state.service = None


app = FastAPI(
    title="Attrition API",
    description="Prédiction du risque de départ des clients d'un opérateur télécom.",
    version=MODEL_VERSION,
    lifespan=lifespan,
    # La documentation interactive peut être coupée en production (ENABLE_DOCS=false)
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url=None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

# /metrics n'est pas protégé par la clé : le port de l'API n'est ouvert que sur le
# réseau Docker interne et sur 127.0.0.1. On exclut /health, appelé toutes les 30 s
# par le healthcheck, pour ne pas noyer les vraies requêtes dans les statistiques.
Instrumentator(excluded_handlers=["/metrics", "/health"]).instrument(app).expose(app, include_in_schema=False)


# ==========================================================================
#  Protections transversales
# ==========================================================================
@app.middleware("http")
async def limit_body_and_add_security_headers(request: Request, call_next):
    """Deux protections appliquées à toutes les requêtes.

    1. Taille : une requête POST doit annoncer sa taille, et celle-ci est plafonnée.
       Sans cela, un seul envoi de plusieurs centaines de Mo suffirait à saturer la mémoire.
    2. En-têtes de sécurité : la réponse n'est jamais mise en cache (elle peut contenir
       des scores clients) et le navigateur ne doit pas deviner le type de contenu.
    """
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length is None:
            return JSONResponse({"detail": "En-tête Content-Length requis."}, status_code=411)
        if not length.isdigit() or int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "Requête trop volumineuse (2 Mo maximum)."}, status_code=413)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    """Toute erreur imprévue devient une réponse 500 neutre.

    Le détail technique part dans les logs du serveur, jamais dans la réponse :
    une trace d'erreur renseigne un attaquant sur le code et les versions utilisées.
    """
    logger.exception("Erreur inattendue sur %s", request.url.path)
    return JSONResponse({"detail": "Erreur interne."}, status_code=500)


# Authentification : APIKeyHeader ajoute le bouton « Authorize » dans /docs
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(x_api_key: Annotated[str | None, Security(api_key_header)]) -> None:
    # compare_digest : comparaison en temps constant, la durée ne trahit pas la clé
    is_valid = bool(API_KEY) and bool(x_api_key) and secrets.compare_digest(x_api_key.encode(), API_KEY.encode())
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Clé API invalide ou manquante.")


def get_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Modèle non disponible.")
    return service


# Raccourci : dans une route, « service: ServiceDep » donne le modèle chargé (ou une 503)
ServiceDep = Annotated[ModelService, Depends(get_service)]


def to_validated_frame(clients: list[Client], endpoint: str) -> pd.DataFrame:
    """Contrôle de cohérence entre colonnes, après le premier tri fait par Pydantic.

    Exemple refusé ici et pas avant : un client sans internet mais avec l'option
    « sécurité en ligne ». Chaque champ est valide pris seul ; c'est l'ensemble qui
    est impossible, et le modèle donnerait une réponse absurde.

    Les règles sont celles du schéma partagé, appliquées directement : Pydantic ayant
    déjà vérifié chaque champ, la validation Pandera complète (≈ 200 ms) serait superflue.
    """
    frame = pd.DataFrame([c.model_dump(exclude={"customer_id"}) for c in clients])
    errors = consistency_errors(frame)
    if errors:
        VALIDATION_ERRORS.labels(endpoint=endpoint).inc()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"message": "Données incohérentes.", "erreurs": errors[:50]},
        )
    return frame


def record(predictions: list[dict], endpoint: str, elapsed: float) -> None:
    for p in predictions:
        decision = "contacter" if p["will_churn"] else "ne_pas_contacter"
        PREDICTIONS_TOTAL.labels(decision=decision, model_version=MODEL_VERSION).inc()
        CHURN_PROBABILITY.labels(model_version=MODEL_VERSION).observe(p["churn_probability"])
    INFERENCE_SECONDS.labels(endpoint=endpoint).observe(elapsed)
    # Une ligne de log par requête, sans aucune donnée client (ni identifiant, ni valeur)
    logger.info("endpoint=%s clients=%d a_contacter=%d latency_ms=%.1f", endpoint, len(predictions),
                sum(p["will_churn"] for p in predictions), elapsed * 1000)


# ==========================================================================
#  Routes
# ==========================================================================
@app.get("/", tags=["Info"])
def info() -> dict[str, str]:
    return {"name": "Attrition API", "version": MODEL_VERSION, "status": "online"}


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health(request: Request, response: Response) -> HealthResponse:
    service = getattr(request.app.state, "service", None)
    loaded = service is not None
    if not loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="healthy" if loaded else "unhealthy",
        model_loaded=loaded,
        explainer_loaded=loaded and service.explainer is not None,
        model_version=MODEL_VERSION,
    )


@app.get("/model", tags=["Info"])
def model_card(service: ServiceDep) -> dict[str, Any]:
    """Ce que l'on sait du modèle servi : algorithme, seuil, scores sur le jeu de test, équité."""
    return {"model_version": MODEL_VERSION, **service.card}


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"],
          dependencies=[Depends(require_api_key)])
def predict(client: Client, service: ServiceDep) -> PredictionResponse:
    """Probabilité de départ d'un client et décision de contact."""
    frame = to_validated_frame([client], "predict")
    start = time.perf_counter()
    result = service.predict(frame, business.CampaignParams())[0]
    record([result], "predict", time.perf_counter() - start)
    return PredictionResponse(
        customer_id=client.customer_id, decision_threshold=service.threshold, model_version=MODEL_VERSION, **result
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prédiction"],
          dependencies=[Depends(require_api_key)])
def predict_batch(batch: BatchRequest, service: ServiceDep) -> BatchResponse:
    """Score jusqu'à 1 000 clients et chiffre la campagne de rétention correspondante.

    Le bilan de campagne suppose qu'on contacte les clients au-dessus du seuil.
    Les hypothèses (coût de l'offre, taux d'acceptation, horizon) peuvent être
    précisées dans le champ `campaign`.
    """
    frame = to_validated_frame(batch.clients, "predict_batch")
    params = business.CampaignParams(**batch.campaign.model_dump())

    start = time.perf_counter()
    results = service.predict(frame, params)
    elapsed = time.perf_counter() - start

    for client, result in zip(batch.clients, results, strict=True):
        result["customer_id"] = client.customer_id

    summary = business.campaign_summary(
        [r["churn_probability"] for r in results],
        frame["MonthlyCharges"],
        [r["will_churn"] for r in results],
        params,
    )
    BATCH_SIZE.observe(len(results))
    record(results, "predict_batch", elapsed)
    return BatchResponse(
        predictions=results, campaign_summary=summary, decision_threshold=service.threshold,
        model_version=MODEL_VERSION,
    )


@app.post("/explain", response_model=ExplanationResponse, tags=["Prédiction"],
          dependencies=[Depends(require_api_key)])
def explain(client: Client, service: ServiceDep) -> ExplanationResponse:
    """Score d'un client, facteurs qui l'expliquent (SHAP) et actions de rétention suggérées."""
    if service.explainer is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Explications indisponibles.")

    frame = to_validated_frame([client], "explain")
    start = time.perf_counter()
    result = service.predict(frame, business.CampaignParams())[0]
    factors, actions = service.explain(frame.iloc[0].to_dict())
    record([result], "explain", time.perf_counter() - start)

    return ExplanationResponse(
        customer_id=client.customer_id,
        decision_threshold=service.threshold,
        model_version=MODEL_VERSION,
        factors=[vars(f) for f in factors],
        actions=actions,
        **result,
    )
