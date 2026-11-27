"""Configuration de l'interface, lue une seule fois depuis l'environnement.

En local, les valeurs viennent du fichier .env à la racine du projet. Dans Docker,
elles viennent de docker compose (le .env n'est jamais copié dans l'image).
Aucune valeur secrète n'a de valeur par défaut : s'il en manque une, l'interface
refuse de démarrer avec un message clair, plutôt que de tourner sans protection.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str
    api_url: str
    api_key: str
    allow_registration: bool
    timezone: str
    session_timeout_minutes: int

    @property
    def db_conninfo(self) -> str:
        # Les paramètres sont passés séparément à psycopg (pas de chaîne construite à la main)
        return f"host={self.db_host} port={self.db_port} dbname={self.db_name} user={self.db_user}"


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value or value.lower().startswith("change-me"):
        raise RuntimeError(f"La variable {name} n'est pas définie (voir .env.example).")
    return value


@lru_cache
def get_settings() -> Settings:
    return Settings(
        # 127.0.0.1 et non localhost : sous Windows, localhost vise d'abord l'IPv6 (::1)
        db_host=os.getenv("DB_HOST", "127.0.0.1"),
        db_port=int(os.getenv("DB_PORT", "5432")),
        db_name=os.getenv("DB_NAME", "attrition"),
        db_user=os.getenv("DB_USER", "attrition"),
        db_password=_required("DB_PASSWORD"),
        api_url=os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/"),
        api_key=_required("API_KEY"),
        allow_registration=os.getenv("ALLOW_REGISTRATION", "false").lower() == "true",
        timezone=os.getenv("APP_TIMEZONE", "Europe/Paris"),
        session_timeout_minutes=int(os.getenv("SESSION_TIMEOUT_MINUTES", "30")),
    )
