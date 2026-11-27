"""Éléments partagés par tous les tests : chemins, clients types, chargement des données."""

import copy
from pathlib import Path

import pandas as pd
import pytest

from attrition.config import CLEAN_DATA_PATH, RAW_DATA_PATH
from attrition.features import clean_raw_data

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Un client très à risque : nouveau, sans engagement, fibre, aucune option, paiement manuel
RISKY_CLIENT = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.5, "TotalCharges": 151.0,
}

# Un client très fidèle : six ans d'ancienneté, engagé deux ans, équipé, prélèvement automatique
LOYAL_CLIENT = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes", "tenure": 70,
    "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
    "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
    "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 80.0, "TotalCharges": 5600.0,
}

# Un client sans internet : toutes les options doivent valoir « No internet service »
NO_INTERNET_CLIENT = {
    **LOYAL_CLIENT,
    "InternetService": "No",
    **{option: "No internet service" for option in
       ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]},
    "MonthlyCharges": 20.0, "TotalCharges": 1400.0,
}


@pytest.fixture
def risky_client() -> dict:
    # Copie profonde : un test qui modifie le client ne doit pas perturber les suivants
    return copy.deepcopy(RISKY_CLIENT)


@pytest.fixture
def loyal_client() -> dict:
    return copy.deepcopy(LOYAL_CLIENT)


@pytest.fixture
def no_internet_client() -> dict:
    return copy.deepcopy(NO_INTERNET_CLIENT)


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    """Les données d'entraînement, nettoyées.

    Le dossier Data/ est versionné avec DVC, pas avec git. S'il n'a pas été
    récupéré (dvc pull), les tests qui en dépendent sont sautés avec un message
    clair, au lieu d'échouer de façon obscure.
    """
    if CLEAN_DATA_PATH.exists():
        return pd.read_csv(CLEAN_DATA_PATH)
    if RAW_DATA_PATH.exists():
        return clean_raw_data(pd.read_csv(RAW_DATA_PATH))
    pytest.skip("Données absentes : lancer « dvc pull » pour récupérer le dossier Data/.")
