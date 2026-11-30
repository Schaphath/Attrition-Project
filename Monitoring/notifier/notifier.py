"""Service de notification par email.

Routes HTTP (réseau Docker interne uniquement, aucun port publié sur la machine) :
    POST /alertmanager   alertes envoyées par Alertmanager (format webhook)
    POST /notify   résultat d'un réentraînement, envoyé par le trainer  (jeton requis)
    GET  /health   état du service
    GET  /metrics  métriques Prometheus (emails envoyés, échecs)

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
import urllib.request
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from emails import alert_email, retrain_email
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("attrition_notifier")

#  Configuration
PORT = int(os.getenv("PORT", "8090"))
SMTP_HOST = os.getenv("SMTP_HOST", "mailpit")
SMTP_PORT = int(os.getenv("SMTP_PORT", "1025"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
# none (serveur de test), starttls (port 587, Gmail…) ou ssl (port 465)
SMTP_SECURITY = os.getenv("SMTP_SECURITY", "none").lower()
SMTP_FROM = os.getenv("SMTP_FROM", "attrition@example.com")
ALERT_EMAIL_TO = [a.strip() for a in os.getenv("ALERT_EMAIL_TO", "").split(",") if a.strip()]

NOTIFIER_TOKEN = os.getenv("NOTIFIER_TOKEN", "")
TRAINER_URL = os.getenv("TRAINER_URL", "http://trainer:8095/retrain")
TRAINER_TOKEN = os.getenv("TRAINER_TOKEN", "")
AUTO_RETRAIN = os.getenv("AUTO_RETRAIN", "false").lower() == "true"
RETRAIN_ON_ALERTS = {"DeriveDesDonnees", "RecallReelEnBaisse"}

MAX_BODY_BYTES = 1024 * 1024

#  Métriques
EMAILS_SENT = Counter("attrition_emails_sent_total", "Emails envoyés", ["kind"])
EMAIL_FAILURES = Counter("attrition_email_failures_total", "Échecs d'envoi", ["kind"])

#  Envoi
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

#  Réentraînement automatique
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

#  Serveur HTTP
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
        elif self.path == "/notify":
            if not token_ok(self.headers.get("X-Token")):
                self._json(401, {"detail": "Jeton invalide"})
                return
            threading.Thread(target=send_retrain_result, args=(payload,), daemon=True).start()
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
    logger.info("Notifier prêt (SMTP %s:%d, sécurité %s, réentraînement auto : %s).",
                SMTP_HOST, SMTP_PORT, SMTP_SECURITY, AUTO_RETRAIN)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()  # noqa: S104 - écoute dans le conteneur
