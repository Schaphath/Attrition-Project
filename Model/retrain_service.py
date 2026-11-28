"""Service de réentraînement : déclenche les duels champion / challenger.

Trois façons de lancer un réentraînement :
  1. à la demande du notifier, quand une alerte de dérive ou de baisse du recall se déclenche
     (POST /retrain avec le jeton TRAINER_TOKEN, réseau Docker interne uniquement) ;
  2. automatiquement tous les RETRAIN_INTERVAL_DAYS jours (0 = jamais) ;
  3. à la main : python retrain_service.py --once

Un seul réentraînement à la fois, et au plus un toutes les RETRAIN_MIN_HOURS heures :
une alerte qui se répète ne doit pas lancer dix entraînements d'affilée.
Le résultat est envoyé par email via le notifier.
"""

import argparse
import contextlib
import hmac
import json
import logging
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psycopg
from retrain import run_retrain

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("attrition_trainer")

PORT = int(os.getenv("PORT", "8095"))
TRAINER_TOKEN = os.getenv("TRAINER_TOKEN", "")
NOTIFIER_URL = os.getenv("NOTIFIER_URL", "http://notifier:8090/notify")
NOTIFIER_TOKEN = os.getenv("NOTIFIER_TOKEN", "")
RETRAIN_TRIALS = int(os.getenv("RETRAIN_TRIALS", "20"))
RETRAIN_INTERVAL_DAYS = float(os.getenv("RETRAIN_INTERVAL_DAYS", "0"))
RETRAIN_MIN_HOURS = float(os.getenv("RETRAIN_MIN_HOURS", "24"))

_lock = threading.Lock()
_last_run = 0.0


def connect() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("DB_HOST", "postgres"), port=int(os.getenv("DB_PORT", "5432")),
        dbname=os.environ["DB_NAME"], user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"],
        connect_timeout=10,
    )


def notify(result: dict) -> None:
    if not NOTIFIER_TOKEN:
        logger.warning("NOTIFIER_TOKEN absent : résultat non envoyé par email.")
        return
    request = urllib.request.Request(  # noqa: S310 - URL interne fixe (http)
        NOTIFIER_URL, method="POST", data=json.dumps(result).encode(),
        headers={"Content-Type": "application/json", "X-Token": NOTIFIER_TOKEN},
    )
    try:
        with urllib.request.urlopen(request, timeout=10):  # noqa: S310 - URL interne fixe
            pass
    except OSError as error:
        logger.error("Notifier injoignable : %s", type(error).__name__)


def retrain(trigger: str, force: bool = False) -> str:
    """Lance un duel si aucun n'est en cours et si le dernier est assez ancien."""
    global _last_run
    if not _lock.acquire(blocking=False):
        return "déjà en cours"
    try:
        if not force and time.time() - _last_run < RETRAIN_MIN_HOURS * 3600:
            return "trop récent"
        _last_run = time.time()
        logger.info("Réentraînement lancé (%s).", trigger)
        try:
            result = run_retrain(connect, trigger=trigger, n_trials=RETRAIN_TRIALS)
        except Exception as error:
            logger.exception("Réentraînement en échec")
            result = {"trigger": trigger, "promoted": False, "failed": True,
                      "reasons": [f"Le réentraînement a échoué : {type(error).__name__}. Le champion est resté "
                                  "en place. Détails dans les logs du trainer."]}
        if result.get("failed"):
            logger.info("Résultat : échec, le champion reste en place")
        else:
            logger.info("Résultat : %s", "challenger promu" if result.get("promoted") else "champion conservé")
        notify(result)
        return "terminé"
    finally:
        _lock.release()


def scheduler() -> None:
    if RETRAIN_INTERVAL_DAYS <= 0:
        return
    while True:
        time.sleep(RETRAIN_INTERVAL_DAYS * 86400)
        retrain("planifié")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "en_cours": _lock.locked()})
        else:
            self._json(404, {"detail": "Introuvable"})

    def do_POST(self):
        token = self.headers.get("X-Token") or ""
        if self.path != "/retrain":
            self._json(404, {"detail": "Introuvable"})
            return
        if not TRAINER_TOKEN or not hmac.compare_digest(token, TRAINER_TOKEN):
            self._json(401, {"detail": "Jeton invalide"})
            return
        length = min(int(self.headers.get("Content-Length") or 0), 10_000)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = {}
        trigger = str(body.get("trigger", "demande externe"))[:200]
        if _lock.locked():
            self._json(409, {"detail": "Un réentraînement est déjà en cours."})
            return
        threading.Thread(target=retrain, args=(trigger,), daemon=True).start()
        self._json(202, {"detail": "Réentraînement lancé."})

    def _json(self, code: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        # Le client (souvent un contrôle de santé trop lent) a pu partir entre-temps : rien à faire
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Service de réentraînement champion / challenger.")
    parser.add_argument("--once", action="store_true", help="Lancer un duel tout de suite puis s'arrêter")
    args = parser.parse_args()

    if args.once:
        print(retrain("manuel", force=True))
    else:
        threading.Thread(target=scheduler, daemon=True).start()
        logger.info("Trainer prêt (port %d, réentraînement planifié : %s).", PORT,
                    f"tous les {RETRAIN_INTERVAL_DAYS:g} jours" if RETRAIN_INTERVAL_DAYS > 0 else "non")
        ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()  # noqa: S104 - écoute dans le conteneur
