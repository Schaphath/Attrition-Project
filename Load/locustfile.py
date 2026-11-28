"""Test de charge de l'API avec Locust.

Chaque utilisateur virtuel imite un conseiller : surtout des scores unitaires, parfois
une explication, plus rarement un petit fichier de 50 clients.

Lancer (API démarrée, clé dans le .env) :
    locust -f Load/locustfile.py --host http://127.0.0.1:8010
puis ouvrir http://127.0.0.1:8089.

Sans interface, 50 utilisateurs pendant 1 minute, résultats en CSV :
    locust -f Load/locustfile.py --host http://127.0.0.1:8010 --headless -u 50 -r 10 -t 1m --csv Load/resultats
"""

import os
import random
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from locust import HttpUser, between, task

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env", override=False)

API_KEY = os.environ.get("API_KEY", "")
COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]

# Un échantillon de vrais clients, chargé une seule fois et partagé par tous les utilisateurs virtuels
_data = pd.read_csv(PROJECT_DIR / "Data" / "process" / "churn_clean.csv").sample(500, random_state=1)
CLIENTS = _data[COLUMNS].to_dict(orient="records")


class Conseiller(HttpUser):
    # Un vrai conseiller ne clique pas en continu : 0,5 à 2 secondes entre deux actions
    wait_time = between(0.5, 2)

    def on_start(self):
        self.client.headers.update({"X-API-Key": API_KEY})

    @task(20)
    def score_un_client(self):
        self.client.post("/predict", json=random.choice(CLIENTS), name="/predict")  # noqa: S311

    @task(4)
    def expliquer_un_client(self):
        self.client.post("/explain", json=random.choice(CLIENTS), name="/explain")  # noqa: S311

    @task(1)
    def scorer_un_fichier(self):
        self.client.post("/predict/batch", json={"clients": random.sample(CLIENTS, 50)}, name="/predict/batch")
