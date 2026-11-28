"""Service de notification par email.

Routes HTTP (réseau Docker interne uniquement, aucun port publié sur la machine) :
    POST /alertmanager   alertes envoyées par Alertmanager (format webhook)
    POST /notify         résultat d'un réentraînement, envoyé par le trainer  (jeton requis)
    POST /report         envoie le rapport hebdomadaire tout de suite          (jeton requis)
    GET  /health         état du service
    GET  /metrics        métriques Prometheus (emails envoyés, échecs)

Il envoie aussi, chaque semaine, le rapport du service rétention (par défaut le lundi à 8 h).

Toute la configuration SMTP vient des variables d'environnement (fichier .env) :
aucun mot de passe n'est écrit dans un fichier de configuration ni dans les logs.
"""

import contextlib
import hmac
import json
import logging
import os
import smtplib
import ssl
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo

import psycopg
from emails import alert_email, retrain_email, weekly_report_email
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from attrition import business

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("attrition_notifier")

# --------------------------------------------------------------------------
#  Configuration
# --------------------------------------------------------------------------
PORT = int(os.getenv("PORT", "8090"))
SMTP_HOST = os.getenv("SMTP_HOST", "mailpit")
SMTP_PORT = int(os.getenv("SMTP_PORT", "1025"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
# none (serveur de test), starttls (port 587, Gmail…) ou ssl (port 465)
SMTP_SECURITY = os.getenv("SMTP_SECURITY", "none").lower()
SMTP_FROM = os.getenv("SMTP_FROM", "attrition@example.com")
ALERT_EMAIL_TO = [a.strip() for a in os.getenv("ALERT_EMAIL_TO", "").split(",") if a.strip()]
REPORT_EMAIL_TO = [a.strip() for a in os.getenv("REPORT_EMAIL_TO", "").split(",") if a.strip()] or ALERT_EMAIL_TO

NOTIFIER_TOKEN = os.getenv("NOTIFIER_TOKEN", "")
TRAINER_URL = os.getenv("TRAINER_URL", "http://trainer:8095/retrain")
TRAINER_TOKEN = os.getenv("TRAINER_TOKEN", "")
AUTO_RETRAIN = os.getenv("AUTO_RETRAIN", "false").lower() == "true"
RETRAIN_ON_ALERTS = {"DeriveDesDonnees", "RecallReelEnBaisse"}

PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")
TIMEZONE = ZoneInfo(os.getenv("APP_TIMEZONE", "Europe/Paris"))
REPORT_WEEKDAY = int(os.getenv("REPORT_WEEKDAY", "0"))   # 0 = lundi
REPORT_HOUR = int(os.getenv("REPORT_HOUR", "8"))
TOP_CLIENTS = 20
MAX_BODY_BYTES = 1024 * 1024

# --------------------------------------------------------------------------
#  Métriques
# --------------------------------------------------------------------------
EMAILS_SENT = Counter("attrition_emails_sent_total", "Emails envoyés", ["kind"])
EMAIL_FAILURES = Counter("attrition_email_failures_total", "Échecs d'envoi", ["kind"])
LAST_REPORT = Gauge("attrition_last_weekly_report_timestamp_seconds", "Dernier rapport hebdomadaire envoyé")


# ==========================================================================
#  Envoi
# ==========================================================================
def send_email(kind: str, recipients: list[str], subject: str, text: str, html_body: str) -> bool:
    """Envoie un email texte + HTML. Renvoie False (et le compte) en cas d'échec, sans planter."""
    if not recipients:
        logger.warning("Aucun destinataire configuré pour « %s » : email non envoyé.", kind)
        return False

    message = EmailMessage()
    # Pas de retour à la ligne dans un en-tête : protection contre l'injection d'en-têtes
    message["Subject"] = " ".join(subject.split())
    message["From"] = formataddr(("Attrition", SMTP_FROM))
    message["To"] = ", ".join(recipients)
    message["Message-ID"] = make_msgid(domain="attrition.local")
    message.set_content(text)
    message.add_alternative(html_body, subtype="html")

    try:
        if SMTP_SECURITY == "ssl":
            server = smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=20, context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20)
        with server:
            if SMTP_SECURITY == "starttls":
                # Vérification du certificat du serveur : le mot de passe ne part jamais en clair
                server.starttls(context=ssl.create_default_context())
            if SMTP_USER:
                server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(message)
    except (OSError, smtplib.SMTPException) as error:
        EMAIL_FAILURES.labels(kind=kind).inc()
        # On logue le type d'erreur, jamais les identifiants
        logger.error("Échec d'envoi de l'email « %s » : %s", kind, type(error).__name__)
        return False

    EMAILS_SENT.labels(kind=kind).inc()
    logger.info("Email « %s » envoyé à %d destinataire(s).", kind, len(recipients))
    return True


# ==========================================================================
#  Réentraînement automatique
# ==========================================================================
def request_retrain(reason: str) -> bool:
    """Demande au trainer de lancer un duel champion / challenger."""
    if not TRAINER_TOKEN:
        logger.warning("TRAINER_TOKEN absent : réentraînement automatique impossible.")
        return False
    request = urllib.request.Request(  # noqa: S310 - URL interne fixe (http)
        TRAINER_URL, method="POST", data=json.dumps({"trigger": reason}).encode(),
        headers={"Content-Type": "application/json", "X-Token": TRAINER_TOKEN},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 - URL interne fixe
            return response.status in (200, 202)
    except OSError as error:
        logger.error("Le trainer n'a pas accepté la demande : %s", type(error).__name__)
        return False


def send_retrain_result(result: dict) -> None:
    send_email("reentrainement", ALERT_EMAIL_TO, *retrain_email(result))


def handle_alerts(payload: dict) -> None:
    firing = {a.get("labels", {}).get("alertname") for a in payload.get("alerts", []) if a.get("status") == "firing"}
    retrain = False
    if AUTO_RETRAIN and firing & RETRAIN_ON_ALERTS:
        retrain = request_retrain("alerte : " + ", ".join(sorted(firing & RETRAIN_ON_ALERTS)))
    send_email("alerte", ALERT_EMAIL_TO, *alert_email(payload, retrain_requested=retrain))


# ==========================================================================
#  Rapport hebdomadaire
# ==========================================================================
def prometheus_value(query: str) -> float | None:
    url = f"{PROMETHEUS_URL}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    try:
        with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310 - URL interne fixe
            result = json.load(response)["data"]["result"]
        return float(result[0]["value"][1]) if result else None
    except (OSError, KeyError, ValueError, IndexError):
        return None


def firing_alerts() -> list[str]:
    url = f"{PROMETHEUS_URL}/api/v1/alerts"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310 - URL interne fixe
            alerts = json.load(response)["data"]["alerts"]
        return sorted({a["labels"]["alertname"] for a in alerts if a.get("state") == "firing"})
    except (OSError, KeyError, ValueError):
        return []


def db_connect() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("DB_HOST", "postgres"), port=int(os.getenv("DB_PORT", "5432")),
        dbname=os.environ["DB_NAME"], user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"],
        connect_timeout=10,
    )


def collect_weekly_stats() -> dict:
    """Chiffres de la semaine, lus en base (utilisateur en lecture seule) et dans Prometheus."""
    with db_connect() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT count(*), count(*) FILTER (WHERE will_churn)
            FROM predictions WHERE created_at >= now() - interval '7 days'
        """)
        predictions, to_contact = cur.fetchone()
        cur.execute("""
            SELECT count(*), count(*) FILTER (WHERE outcome = 'parti')
            FROM predictions WHERE outcome_at >= now() - interval '7 days'
        """)
        outcomes, left = cur.fetchone()
        # Dernière évaluation de chaque client dont on ne connaît pas encore l'issue (30 derniers jours)
        cur.execute("""
            SELECT customer_id, churn_probability, monthly_charges::float, contract, will_churn
            FROM (
                SELECT DISTINCT ON (COALESCE(customer_id, id::text)) *
                FROM predictions
                WHERE outcome = 'inconnu' AND created_at >= now() - interval '30 days'
                ORDER BY COALESCE(customer_id, id::text), created_at DESC
            ) latest
            ORDER BY churn_probability DESC
        """)
        portfolio = cur.fetchall()

    to_call = [row for row in portfolio if row[4]]
    campaign = business.campaign_summary(
        [r[1] for r in to_call], [r[2] for r in to_call], [True] * len(to_call), business.CampaignParams()
    ) if to_call else {"clients_contactes": 0, "cout_campagne": 0, "gain_net_attendu": 0}

    today = datetime.now(TIMEZONE)
    return {
        "period": f"du {(today - timedelta(days=7)):%d/%m} au {today:%d/%m/%Y}",
        "week": {"predictions": predictions, "to_contact": to_contact, "outcomes": outcomes, "left": left},
        "model": {
            "drift_share": prometheus_value("attrition_drift_share"),
            "live_recall": prometheus_value("attrition_live_recall"),
            "live_precision": prometheus_value("attrition_live_precision"),
        },
        "campaign": campaign,
        "top_clients": [
            {"customer_id": r[0], "churn_probability": r[1], "monthly_charges": r[2], "contract": r[3]}
            for r in portfolio[:TOP_CLIENTS]
        ],
        "firing_alerts": firing_alerts(),
    }


def send_weekly_report() -> bool:
    try:
        stats = collect_weekly_stats()
    except (psycopg.Error, KeyError) as error:
        logger.error("Rapport hebdomadaire impossible : %s", type(error).__name__)
        EMAIL_FAILURES.labels(kind="rapport").inc()
        return False
    ok = send_email("rapport", REPORT_EMAIL_TO, *weekly_report_email(stats))
    if ok:
        LAST_REPORT.set(time.time())
    return ok


def report_scheduler() -> None:
    """Vérifie chaque minute s'il est l'heure du rapport (une seule fois par semaine)."""
    last_sent_on = None
    while True:
        now = datetime.now(TIMEZONE)
        due = now.weekday() == REPORT_WEEKDAY and now.hour == REPORT_HOUR and last_sent_on != now.date()
        if due and send_weekly_report():
            last_sent_on = now.date()
        time.sleep(60)


# ==========================================================================
#  Serveur HTTP
# ==========================================================================
def token_ok(received: str | None) -> bool:
    # Comparaison en temps constant ; un jeton vide côté serveur refuse tout
    return bool(NOTIFIER_TOKEN) and bool(received) and hmac.compare_digest(received, NOTIFIER_TOKEN)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "smtp": f"{SMTP_HOST}:{SMTP_PORT}", "auto_retrain": AUTO_RETRAIN})
        elif self.path == "/metrics":
            self._send(200, generate_latest(), CONTENT_TYPE_LATEST)
        else:
            self._json(404, {"detail": "Introuvable"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            self._json(413 if length > MAX_BODY_BYTES else 411, {"detail": "Taille de requête invalide"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except ValueError:
            self._json(400, {"detail": "JSON invalide"})
            return

        if self.path == "/alertmanager":
            # Réponse immédiate : l'envoi se fait en arrière-plan pour ne pas bloquer Alertmanager
            threading.Thread(target=handle_alerts, args=(payload,), daemon=True).start()
            self._json(202, {"detail": "Alerte reçue"})
        elif self.path in ("/notify", "/report"):
            if not token_ok(self.headers.get("X-Token")):
                self._json(401, {"detail": "Jeton invalide"})
                return
            if self.path == "/notify":
                target, args = send_retrain_result, (payload,)
            else:
                target, args = send_weekly_report, ()
            threading.Thread(target=target, args=args, daemon=True).start()
            self._json(202, {"detail": "Envoi programmé"})
        else:
            self._json(404, {"detail": "Introuvable"})

    def _json(self, code: int, body: dict) -> None:
        self._send(code, json.dumps(body, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # Le client (souvent un contrôle de santé trop lent) a pu partir entre-temps : rien à faire
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if not ALERT_EMAIL_TO:
        logger.warning("ALERT_EMAIL_TO est vide : aucune alerte ne sera envoyée par email.")
    threading.Thread(target=report_scheduler, daemon=True).start()
    logger.info("Notifier prêt (SMTP %s:%d, sécurité %s, réentraînement auto : %s).",
                SMTP_HOST, SMTP_PORT, SMTP_SECURITY, AUTO_RETRAIN)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()  # noqa: S104 - écoute dans le conteneur
