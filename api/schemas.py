"""Formats d'entrée et de sortie de l'API.

Les modalités autorisées et les bornes ne sont pas recopiées ici : elles viennent
du schéma partagé (attrition/schema.py). Si une règle change, elle change en même
temps pour l'entraînement, l'API et l'interface.

Pydantic fait le premier tri (types, modalités, bornes, champs inconnus). Les
règles de cohérence entre colonnes sont vérifiées ensuite par Pandera, dans api.py.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from attrition.schema import CATEGORIES, NUMERIC_BOUNDS

TENURE_MIN, TENURE_MAX = NUMERIC_BOUNDS["tenure"]
MONTHLY_MIN, MONTHLY_MAX = NUMERIC_BOUNDS["MonthlyCharges"]
TOTAL_MIN, TOTAL_MAX = NUMERIC_BOUNDS["TotalCharges"]

# Taille maximale d'un lot : au-delà, mieux vaut découper le fichier côté interface.
# Cette limite protège l'API d'une requête énorme qui bloquerait le service.
MAX_BATCH_SIZE = 1000

EXAMPLE_CLIENT = {
    "customer_id": "CLI-000123",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.5,
    "TotalCharges": 151.0,
}


class Client(BaseModel):
    """Un client, décrit comme dans le système d'information de l'opérateur."""

    model_config = ConfigDict(
        extra="forbid",          # un champ inconnu est refusé, pas ignoré en silence
        strict=True,             # « 12 » (texte) n'est pas accepté à la place de 12
        allow_inf_nan=False,     # ni infini ni NaN
        json_schema_extra={"examples": [EXAMPLE_CLIENT]},
    )

    # Identifiant pseudonymisé, facultatif. Le format restreint empêche d'y glisser
    # un nom, un email ou du code. Il n'est jamais écrit dans les logs.
    customer_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,50}$")

    gender: Literal[*CATEGORIES["gender"]]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal[*CATEGORIES["Partner"]]
    Dependents: Literal[*CATEGORIES["Dependents"]]
    tenure: int = Field(ge=TENURE_MIN, le=TENURE_MAX, description="Ancienneté en mois")
    PhoneService: Literal[*CATEGORIES["PhoneService"]]
    MultipleLines: Literal[*CATEGORIES["MultipleLines"]]
    InternetService: Literal[*CATEGORIES["InternetService"]]
    OnlineSecurity: Literal[*CATEGORIES["OnlineSecurity"]]
    OnlineBackup: Literal[*CATEGORIES["OnlineBackup"]]
    DeviceProtection: Literal[*CATEGORIES["DeviceProtection"]]
    TechSupport: Literal[*CATEGORIES["TechSupport"]]
    StreamingTV: Literal[*CATEGORIES["StreamingTV"]]
    StreamingMovies: Literal[*CATEGORIES["StreamingMovies"]]
    Contract: Literal[*CATEGORIES["Contract"]]
    PaperlessBilling: Literal[*CATEGORIES["PaperlessBilling"]]
    PaymentMethod: Literal[*CATEGORIES["PaymentMethod"]]
    MonthlyCharges: float = Field(ge=MONTHLY_MIN, le=MONTHLY_MAX, description="Facture mensuelle (€)")
    TotalCharges: float = Field(ge=TOTAL_MIN, le=TOTAL_MAX, description="Total déjà facturé (€)")


class CampaignSettings(BaseModel):
    """Hypothèses de la campagne de rétention (facultatives : sinon, valeurs par défaut)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    offer_cost: float = Field(default=70.0, ge=0, le=10_000)
    acceptance_rate: float = Field(default=0.30, ge=0, le=1)
    horizon_months: int = Field(default=12, ge=1, le=60)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clients: list[Client] = Field(min_length=1, max_length=MAX_BATCH_SIZE)
    campaign: CampaignSettings = Field(default_factory=CampaignSettings)


class Prediction(BaseModel):
    customer_id: str | None = None
    churn_probability: float = Field(ge=0, le=1, description="Probabilité que le client parte")
    will_churn: bool = Field(description="Vrai si la probabilité dépasse le seuil de décision")
    risk_level: Literal["faible", "modéré", "élevé"]
    expected_gain_if_contacted: float = Field(
        description="Gain espéré (€) si l'on contacte ce client avec les hypothèses de campagne"
    )


class PredictionResponse(Prediction):
    decision_threshold: float
    model_version: str


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    campaign_summary: dict
    decision_threshold: float
    model_version: str


class ExplanationFactor(BaseModel):
    variable: str
    label: str
    value: str
    impact: float
    direction: str


class ExplanationResponse(PredictionResponse):
    factors: list[ExplanationFactor] = Field(description="Facteurs triés du plus au moins influent")
    actions: list[str] = Field(description="Actions de rétention suggérées")


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
    explainer_loaded: bool
    model_version: str
