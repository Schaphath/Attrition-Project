"""Simulation d'activité pour faire vivre la démonstration.

Le script joue le rôle d'un service rétention pendant quelques semaines :
  1. il fait scorer des clients par l'API (des clients réels du jeu Telco, ou des clients
     modifiés pour simuler un changement de clientèle) ;
  2. il enregistre les prédictions en base, au nom d'un conseiller de démonstration ;
  3. il saisit l'issue (parti / resté) d'une partie de ces clients, comme le feraient
     les conseillers quelques semaines plus tard.

Les tableaux de bord, les alertes, les emails et le réentraînement ont alors des données
à montrer.

Prérequis : la stack Docker démarrée (API sur 127.0.0.1:8010, base sur 127.0.0.1:55432)
et le fichier .env à la racine du projet.

Exemples :
    python Demo/simulate.py                         # 600 clients normaux, 60 % d'issues saisies
    python Demo/simulate.py --clients 1500 --drift  # clientèle qui change : déclenche la dérive
    python Demo/simulate.py --drift --concept-drift # en plus, des départs que le modèle n'avait pas vus
"""

import argparse
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "Interface"))

from auth import hash_password  # noqa: E402
from db import Database  # noqa: E402
from settings import get_settings  # noqa: E402

from attrition.config import RAW_DATA_PATH  # noqa: E402
from attrition.features import clean_raw_data  # noqa: E402
from attrition.schema import INTERNET_OPTIONS, MODEL_INPUT_COLUMNS  # noqa: E402

DEMO_USERNAME = "demo.retention"
API_BATCH = 500


def demo_user(db: Database) -> int:
    """Conseiller de démonstration. Son mot de passe est aléatoire et jamais affiché :
    personne ne s'y connecte, il sert seulement de « propriétaire » aux prédictions simulées."""
    import secrets

    db.create_user(DEMO_USERNAME, hash_password(secrets.token_urlsafe(24)), "Conseiller de démonstration")
    return db.get_user(DEMO_USERNAME)["id"]


def sample_clients(n: int, rng: np.random.Generator) -> pd.DataFrame:
    df = clean_raw_data(pd.read_csv(RAW_DATA_PATH))
    picked = df.sample(n=n, replace=n > len(df), random_state=int(rng.integers(1_000_000))).reset_index(drop=True)
    picked["customer_id"] = [f"DEMO-{i:05d}-{rng.integers(100, 999)}" for i in range(len(picked))]
    return picked


def apply_drift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Simule une nouvelle clientèle : arrivées récentes, fibre, sans engagement, factures plus chères.

    Chaque modification garde le client cohérent (les options internet suivent le type
    d'internet, le total facturé suit l'ancienneté) : sinon l'API refuserait la requête.
    """
    out = df.copy()
    n = len(out)
    new = rng.random(n) < 0.7
    out.loc[new, "tenure"] = rng.integers(0, 12, new.sum())
    out.loc[new, "Contract"] = "Month-to-month"
    out.loc[new, "PaymentMethod"] = "Electronic check"

    fiber = rng.random(n) < 0.7
    out.loc[fiber, "InternetService"] = "Fiber optic"
    for option in INTERNET_OPTIONS:
        no_net = fiber & (out[option] == "No internet service")
        out.loc[no_net, option] = "No"

    out["MonthlyCharges"] = (out["MonthlyCharges"] * rng.uniform(1.15, 1.45, n)).clip(10, 250).round(2)
    out["TotalCharges"] = (out["tenure"] * out["MonthlyCharges"] * rng.uniform(0.95, 1.0, n)).round(2)
    return out


def score(clients: pd.DataFrame, api_url: str, api_key: str) -> tuple[list[dict], str, float]:
    records = clients[["customer_id", *MODEL_INPUT_COLUMNS]].to_dict(orient="records")
    predictions, version, threshold = [], "", 0.5
    with httpx.Client(base_url=api_url, headers={"X-API-Key": api_key}, timeout=120) as client:
        for start in range(0, len(records), API_BATCH):
            response = client.post("/predict/batch", json={"clients": records[start:start + API_BATCH]})
            response.raise_for_status()
            body = response.json()
            predictions += body["predictions"]
            version, threshold = body["model_version"], body["decision_threshold"]
    return predictions, version, threshold


def record_outcomes(db: Database, user_id: int, batch_id: str, clients: pd.DataFrame, predictions: list[dict],
                    feedback_share: float, concept_drift: bool, rng: np.random.Generator) -> dict:
    """Saisit l'issue d'une partie des clients, comme le feraient les conseillers.

    L'issue « vraie » est celle du jeu de données Telco. Avec --concept-drift, une partie
    des clients que le modèle jugeait sans risque partent quand même (offre concurrente…) :
    c'est ce qui fait baisser le recall réel et déclenche l'alerte correspondante.
    """
    left = clients["Churn"].to_numpy().astype(bool)
    if concept_drift:
        flagged = np.array([p["will_churn"] for p in predictions])
        left = left | (~flagged & (rng.random(len(left)) < 0.35))

    with db.pool.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT id, customer_id FROM predictions WHERE batch_id = %s", (batch_id,))
        ids = dict((customer, pid) for pid, customer in cur.fetchall())

    chosen = rng.random(len(clients)) < feedback_share
    partis = [ids[c] for c, keep, gone in zip(clients["customer_id"], chosen, left, strict=True) if keep and gone]
    restes = [ids[c] for c, keep, gone in zip(clients["customer_id"], chosen, left, strict=True) if keep and not gone]
    return {"partis": db.set_outcome(user_id, partis, "parti"), "restés": db.set_outcome(user_id, restes, "resté")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Simule l'activité d'un service rétention.")
    parser.add_argument("--clients", type=int, default=600, help="Nombre de clients à scorer (défaut : 600)")
    parser.add_argument("--feedback", type=float, default=0.6, help="Part des clients dont l'issue est saisie")
    parser.add_argument("--drift", action="store_true", help="Simuler un changement de clientèle")
    parser.add_argument("--concept-drift", action="store_true", help="Des départs que le modèle n'avait pas prévus")
    parser.add_argument("--seed", type=int, default=None, help="Graine aléatoire (pour rejouer la même simulation)")
    args = parser.parse_args()

    if not 0 <= args.feedback <= 1 or not 1 <= args.clients <= 20_000:
        parser.error("--feedback doit être entre 0 et 1, --clients entre 1 et 20 000.")

    rng = np.random.default_rng(args.seed)
    settings = get_settings()
    db = Database(settings)
    try:
        user_id = demo_user(db)
        clients = sample_clients(args.clients, rng)
        if args.drift:
            clients = apply_drift(clients, rng)

        print(f"Scoring de {len(clients)} clients par l'API ({settings.api_url})…")
        predictions, version, threshold = score(clients, settings.api_url, settings.api_key)
        batch_id = db.save_predictions(user_id, clients, predictions, version, threshold, source="lot")

        outcomes = record_outcomes(db, user_id, batch_id, clients, predictions, args.feedback,
                                   args.concept_drift, rng)
        contacted = sum(p["will_churn"] for p in predictions)
        print(f"Terminé : {contacted} clients à contacter sur {len(predictions)} ; "
              f"issues saisies : {outcomes['partis']} partis, {outcomes['restés']} restés.")
        print("La surveillance (Evidently) recalcule la dérive à son prochain passage ; "
              "Grafana : http://127.0.0.1:3010")
    finally:
        db.close()


if __name__ == "__main__":
    main()
