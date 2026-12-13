"""Comptes des conseillers : création, connexion, protection contre la force brute.

Les principes appliqués :
  - les mots de passe sont stockés sous forme d'empreinte bcrypt (lente exprès,
    pour rendre très coûteuse toute tentative de les retrouver) ;
  - après 5 échecs, le compte est bloqué 15 minutes ;
  - la réponse prend le même temps et dit la même chose, que l'identifiant existe
    ou non : un attaquant ne peut pas deviner quels comptes existent.
"""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache

import bcrypt
from db import Database

USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,30}$")
MIN_PASSWORD_LENGTH = 12

# bcrypt ne prend en compte que les 72 premiers octets : au-delà, on refuse
# plutôt que de laisser croire qu'un mot de passe plus long est plus sûr.
MAX_PASSWORD_BYTES = 72
MAX_FAILED_ATTEMPTS = 5
LOCK_MINUTES = 15
BCRYPT_ROUNDS = 12

GENERIC_LOGIN_ERROR = "Identifiant ou mot de passe incorrect."

@dataclass(frozen=True)
class User:
    id: int
    username: str
    full_name: str | None

    @property
    def display_name(self) -> str:
        return self.full_name or self.username

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"),
                         bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode("utf-8")

def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"),
                              password_hash.encode("utf-8"))
    except ValueError:
        # Empreinte mal formée en base : on refuse sans planter
        return False

@lru_cache
def _dummy_hash() -> str:
    """Empreinte factice, comparée quand l'identifiant n'existe pas.

    Sans elle, une connexion avec un identifiant inconnu répondrait instantanément,
    et une avec un identifiant existant prendrait le temps du calcul bcrypt :
    la différence suffirait à lister les comptes existants.
    """
    return hash_password("mot-de-passe-factice-jamais-utilise")

def normalize_username(username: str) -> str:
    return username.strip().lower()

def password_problem(password: str, username: str) -> str | None:
    """Renvoie la raison pour laquelle un mot de passe est refusé, ou None s'il convient."""
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Le mot de passe doit contenir au moins {MIN_PASSWORD_LENGTH} caractères."
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        return "Le mot de passe est trop long (72 octets maximum)."
    if username and username in password.lower():
        return "Le mot de passe ne doit pas contenir l'identifiant."
    kinds = sum([
        any(c.islower() for c in password),
        any(c.isupper() for c in password),
        any(c.isdigit() for c in password),
        any(not c.isalnum() for c in password)])

    if kinds < 3:
        return "Mélangez au moins trois types de caractères : minuscules, majuscules, chiffres, symboles."
    return None

def login(db: Database, username: str, password: str) -> tuple[User | None, str]:
    """Tente une connexion. Renvoie (utilisateur, message) ; utilisateur vaut None en cas d'échec."""
    username = normalize_username(username)
    if not USERNAME_PATTERN.fullmatch(username) or len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        _dummy_check(password)
        return None, GENERIC_LOGIN_ERROR

    row = db.get_user(username)
    if row is None:
        _dummy_check(password)
        return None, GENERIC_LOGIN_ERROR

    locked_until = row["locked_until"]
    if locked_until is not None and locked_until > datetime.now(UTC):
        minutes = max(1, round((locked_until - datetime.now(UTC)).total_seconds() / 60))
        # Même pendant le blocage, on calcule bcrypt : le temps de réponse ne trahit rien
        _dummy_check(password)
        return None, f"Trop de tentatives. Réessayez dans {minutes} minute(s)."

    if not verify_password(password, row["password_hash"]):
        db.record_failed_login(row["id"], MAX_FAILED_ATTEMPTS, LOCK_MINUTES)
        return None, GENERIC_LOGIN_ERROR

    db.record_successful_login(row["id"])
    return User(id=row["id"], username=row["username"], full_name=row["full_name"]), "Connexion réussie."

def register(db: Database, username: str, password: str, confirmation: str, full_name: str) -> tuple[bool, str]:
    username = normalize_username(username)
    if not USERNAME_PATTERN.fullmatch(username):
        return False, "Identifiant : 3 à 30 caractères parmi minuscules, chiffres, point, tiret et soulignement."
    if password != confirmation:
        return False, "Les deux mots de passe ne correspondent pas."
    problem = password_problem(password, username)
    if problem:
        return False, problem
    full_name = full_name.strip()[:100] or None
    if not db.create_user(username, hash_password(password), full_name):
        return False, "Cet identifiant est déjà utilisé."
    return True, "Compte créé. Vous pouvez vous connecter."

def _dummy_check(password: str) -> None:
    verify_password(password[:MAX_PASSWORD_BYTES], _dummy_hash())
