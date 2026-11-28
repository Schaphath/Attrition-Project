"""Job de surveillance du modèle en production.

À intervalle régulier, il :
  1. lit les prédictions récentes dans PostgreSQL (table predictions, en lecture seule) ;
  2. compare le profil des clients scorés à celui des données d'entraînement avec
     Evidently (dérive des données) et enregistre un rapport HTML ;
  3. mesure la performance RÉELLE du modèle sur les clients dont le conseiller a
     saisi l'issue (parti / resté), ainsi que le gain réellement obtenu ;
  4. expose le tout sur /metrics pour Prometheus, et les rapports HTML sur /.

Aucune donnée client ne sort de ce job : uniquement des agrégats (taux, moyennes, scores).
"""

import contextlib
import html
import logging
import os
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest

from attrition import business

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("attrition_evidently")

# --------------------------------------------------------------------------
#  Configuration
# --------------------------------------------------------------------------
REFERENCE_PATH = Path(os.getenv("REFERENCE_PATH", "/app/reference/churn_clean.csv"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "/app/reports"))
WINDOW_DAYS = int(os.getenv("WINDOW_DAYS", "30"))              # prédictions analysées pour la dérive
PERFORMANCE_DAYS = int(os.getenv("PERFORMANCE_DAYS", "180"))    # l'issue n'est connue que plus tard
INTERVAL_SECONDS = int(os.getenv("INTERVAL_SECONDS", "3600"))
MIN_ROWS = int(os.getenv("MIN_ROWS", "50"))                     # en dessous, la dérive n'a pas de sens
KEEP_REPORTS = int(os.getenv("KEEP_REPORTS", "48"))
PORT = int(os.getenv("PORT", "8085"))

# Variables surveillées : nom dans le fichier d'entraînement -> nom de la colonne en base
NUMERIC = {"tenure": "tenure", "MonthlyCharges": "monthly_charges", "TotalCharges": "total_charges"}
CATEGORICAL = {
    "Contract": "contract",
    "InternetService": "internet_service",
    "PaymentMethod": "payment_method",
    "PaperlessBilling": "paperless_billing",
    "OnlineSecurity": "online_security",
    "TechSupport": "tech_support",
    "SeniorCitizen": "senior_citizen",
}
FEATURES = list(NUMERIC) + list(CATEGORICAL)


def db_connect() -> psycopg.Connection:
    # Paramètres passés séparément : le mot de passe n'est jamais assemblé dans une chaîne
    return psycopg.connect(
        host=os.getenv("DB_HOST", "postgres"), port=int(os.getenv("DB_PORT", "5432")),
        dbname=os.environ["DB_NAME"], user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"],
        connect_timeout=10,
    )


# --------------------------------------------------------------------------
#  Métriques Prometheus
# --------------------------------------------------------------------------
LAST_RUN_TS = Gauge("attrition_monitoring_last_run_timestamp_seconds", "Fin du dernier calcul (epoch)")
LAST_RUN_OK = Gauge("attrition_monitoring_last_run_success", "1 si le dernier calcul a réussi")
CURRENT_ROWS = Gauge("attrition_current_rows", "Prédictions dans la fenêtre analysée")
DRIFT_SHARE = Gauge("attrition_drift_share", "Part des variables surveillées en dérive (0 à 1)")
DRIFT_COUNT = Gauge("attrition_drift_count", "Nombre de variables en dérive")
FEATURE_DRIFT = Gauge("attrition_feature_drift_score", "Score de dérive par variable", ["feature"])
FEATURE_DRIFTED = Gauge("attrition_feature_drifted", "1 si la variable a dérivé", ["feature"])
FEATURE_MEAN = Gauge("attrition_feature_mean", "Moyenne d'une variable numérique", ["feature", "dataset"])
CONTACT_RATE = Gauge("attrition_contact_rate", "Part des clients que le modèle propose de contacter")
MEAN_PROBA = Gauge("attrition_mean_churn_probability", "Probabilité de départ moyenne en production")
REFERENCE_CHURN = Gauge("attrition_reference_churn_rate", "Taux de départ dans les données d'entraînement")
CONFIRMED_ROWS = Gauge("attrition_confirmed_rows", "Prédictions dont l'issue réelle est connue")
LIVE_CHURN_RATE = Gauge("attrition_live_churn_rate", "Taux de départ réel parmi les issues connues")
LIVE_RECALL = Gauge("attrition_live_recall", "Recall réel : part des partants que le modèle avait signalés")
LIVE_PRECISION = Gauge("attrition_live_precision", "Précision réelle : part des alertes justifiées")
LIVE_ACCURACY = Gauge("attrition_live_accuracy", "Exactitude réelle")
LIVE_GAIN = Gauge("attrition_live_campaign_gain_euros", "Gain de campagne réellement obtenu (issues connues)")

NAN = float("nan")


# --------------------------------------------------------------------------
#  Données
# --------------------------------------------------------------------------
def load_reference() -> pd.DataFrame:
    df = pd.read_csv(REFERENCE_PATH)
    missing = set(FEATURES + ["Churn"]) - set(df.columns)
    if missing:
        raise RuntimeError(f"Colonnes manquantes dans {REFERENCE_PATH.name} : {sorted(missing)}")
    return df


def load_predictions(days: int, only_with_outcome: bool = False) -> pd.DataFrame:
    """Prédictions des `days` derniers jours, renommées comme les données d'entraînement."""
    columns = ", ".join(list(NUMERIC.values()) + list(CATEGORICAL.values()))
    condition = "AND outcome <> 'inconnu'" if only_with_outcome else ""
    # Le texte SQL ne contient que des noms de colonnes fixes ; la durée passe en paramètre
    query = (
        f"SELECT {columns}, churn_probability, will_churn, outcome "  # noqa: S608
        f"FROM predictions WHERE created_at >= now() - make_interval(days => %s) {condition}"
    )
    with db_connect() as conn, conn.cursor() as cur:
        cur.execute(query, (days,))
        df = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    rename = {db: name for name, db in {**NUMERIC, **CATEGORICAL}.items()}
    df = df.rename(columns=rename)
    for column in NUMERIC:
        df[column] = df[column].astype(float)
    return df


# --------------------------------------------------------------------------
#  Calculs
# --------------------------------------------------------------------------
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Mêmes types des deux côtés : nombres pour les variables numériques, texte pour les autres."""
    out = df[FEATURES].copy()
    for column in NUMERIC:
        out[column] = out[column].astype(float)
    for column in CATEGORICAL:
        out[column] = out[column].astype(str)
    return out


def run_drift(reference: pd.DataFrame, current: pd.DataFrame) -> Path:
    definition = DataDefinition(numerical_columns=list(NUMERIC), categorical_columns=list(CATEGORICAL))
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(prepare(current), data_definition=definition),
        Dataset.from_pandas(prepare(reference), data_definition=definition),
    )
    export_drift_values(snapshot.dict())

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"drift_{datetime.now(UTC):%Y%m%d_%H%M%S}.html"
    snapshot.save_html(str(path))
    (REPORTS_DIR / "latest.html").write_bytes(path.read_bytes())
    for old in sorted(REPORTS_DIR.glob("drift_*.html"))[:-KEEP_REPORTS]:
        old.unlink(missing_ok=True)
    return path


def export_drift_values(result: dict) -> None:
    """Recopie les résultats d'Evidently dans les jauges Prometheus.

    Pour chaque variable, Evidently donne un score (p-value d'un test statistique ou
    distance) et le seuil utilisé. Avec un test, il y a dérive si le score passe SOUS
    le seuil ; avec une distance, s'il passe AU-DESSUS.
    """
    for metric in result.get("metrics", []):
        config, value = metric.get("config", {}), metric.get("value")
        kind = str(config.get("type", ""))
        if kind.endswith("DriftedColumnsCount") and isinstance(value, dict):
            DRIFT_COUNT.set(float(value.get("count", NAN)))
            DRIFT_SHARE.set(float(value.get("share", NAN)))
        elif kind.endswith("ValueDrift") and isinstance(value, int | float):
            column, threshold = config.get("column"), config.get("threshold")
            if column not in FEATURES:
                continue
            method = str(config.get("method", "")).lower()
            if threshold is None:
                drifted = NAN
            elif "p_value" in method or "test" in method:
                drifted = float(value < threshold)
            else:
                drifted = float(value >= threshold)
            FEATURE_DRIFT.labels(feature=column).set(float(value))
            FEATURE_DRIFTED.labels(feature=column).set(drifted)


def live_performance(with_outcome: pd.DataFrame) -> dict:
    """Performance réelle : décision du modèle comparée à ce qui s'est vraiment passé."""
    if with_outcome.empty:
        return {"rows": 0, "churn_rate": NAN, "recall": NAN, "precision": NAN, "accuracy": NAN, "gain": NAN}
    actual = (with_outcome["outcome"] == "parti").to_numpy()
    predicted = with_outcome["will_churn"].astype(bool).to_numpy()
    tp = int((actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    gain = business.realized_profit(actual.astype(int), predicted, with_outcome["MonthlyCharges"],
                                    business.CampaignParams())
    return {
        "rows": len(with_outcome),
        "churn_rate": float(actual.mean()),
        "recall": tp / (tp + fn) if tp + fn else NAN,
        "precision": tp / (tp + fp) if tp + fp else NAN,
        "accuracy": float((actual == predicted).mean()),
        "gain": gain,
    }


def clear_drift() -> None:
    DRIFT_SHARE.set(NAN)
    DRIFT_COUNT.set(NAN)
    for feature in FEATURES:
        FEATURE_DRIFT.labels(feature=feature).set(NAN)
        FEATURE_DRIFTED.labels(feature=feature).set(NAN)


def run_once(reference: pd.DataFrame) -> None:
    current = load_predictions(WINDOW_DAYS)
    CURRENT_ROWS.set(len(current))
    REFERENCE_CHURN.set(float(reference["Churn"].mean()))
    for feature in NUMERIC:
        FEATURE_MEAN.labels(feature=feature, dataset="reference").set(float(reference[feature].mean()))
        FEATURE_MEAN.labels(feature=feature, dataset="production").set(
            float(current[feature].mean()) if len(current) else NAN)
    CONTACT_RATE.set(float(current["will_churn"].mean()) if len(current) else NAN)
    MEAN_PROBA.set(float(current["churn_probability"].mean()) if len(current) else NAN)

    perf = live_performance(load_predictions(PERFORMANCE_DAYS, only_with_outcome=True))
    CONFIRMED_ROWS.set(perf["rows"])
    LIVE_CHURN_RATE.set(perf["churn_rate"])
    LIVE_RECALL.set(perf["recall"])
    LIVE_PRECISION.set(perf["precision"])
    LIVE_ACCURACY.set(perf["accuracy"])
    LIVE_GAIN.set(perf["gain"])

    if len(current) < MIN_ROWS:
        clear_drift()
        logger.info("%d prédiction(s) sur %d jours (< %d) : dérive non calculée.", len(current), WINDOW_DAYS, MIN_ROWS)
        return
    path = run_drift(reference, current)
    logger.info("Rapport %s (%d prédictions, %d issues connues).", path.name, len(current), perf["rows"])


def loop() -> None:
    reference = load_reference()
    logger.info("Référence : %d clients (%s)", len(reference), REFERENCE_PATH.name)
    while True:
        try:
            run_once(reference)
            LAST_RUN_OK.set(1)
        except Exception:
            logger.exception("Échec du calcul de surveillance")
            LAST_RUN_OK.set(0)
        LAST_RUN_TS.set(time.time())
        time.sleep(INTERVAL_SECONDS)


# --------------------------------------------------------------------------
#  Serveur HTTP : /metrics pour Prometheus, rapports HTML pour les humains
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/metrics":
            self._send(200, generate_latest(), CONTENT_TYPE_LATEST)
        elif self.path in ("/", "/reports", "/reports/"):
            self._send(200, self._index().encode(), "text/html; charset=utf-8")
        elif self.path.startswith("/reports/"):
            name = self.path.removeprefix("/reports/")
            file = REPORTS_DIR / name
            # Uniquement des fichiers .html de ce dossier : aucune remontée de chemin possible
            if "/" in name or "\\" in name or ".." in name or not name.endswith(".html") or not file.is_file():
                self._send(404, b"Introuvable", "text/plain; charset=utf-8")
            else:
                self._send(200, file.read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, b"Introuvable", "text/plain; charset=utf-8")

    def _index(self) -> str:
        files = sorted(REPORTS_DIR.glob("drift_*.html"), reverse=True)
        items = "".join(f'<li><a href="/reports/{html.escape(f.name)}">{html.escape(f.name)}</a></li>'
                        for f in files)
        latest = ('<p><a href="/reports/latest.html">Dernier rapport</a></p>' if files else
                  f"<p>Aucun rapport pour l'instant : il faut au moins {MIN_ROWS} prédictions "
                  f"sur les {WINDOW_DAYS} derniers jours.</p>")
        return ("<!doctype html><meta charset='utf-8'><title>Attrition - dérive des données</title>"
                f"<h1>Rapports de dérive</h1>{latest}<ul>{items}</ul>")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        # Le client (souvent un contrôle de santé trop lent) a pu partir entre-temps : rien à faire
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def log_message(self, *args):  # pas une ligne de log à chaque lecture de Prometheus
        pass


if __name__ == "__main__":
    np.seterr(all="ignore")
    threading.Thread(target=loop, daemon=True).start()
    logger.info("Serveur de surveillance sur le port %d", PORT)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()  # noqa: S104 - écoute dans le conteneur
