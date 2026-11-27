"""Tests de l'interface (Interface/) : import CSV, authentification, en-têtes de sécurité,
cohérence des libellés et de la base avec le schéma partagé.

Les tests marqués « base » ont besoin d'un PostgreSQL avec le schéma chargé
(variables DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD) : ils sont sautés
sinon. En CI, un conteneur PostgreSQL est démarré pour eux.

python -m pytest Tests/test_interface.py -v
"""

import os
import re
import uuid
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from dotenv import load_dotenv

from attrition.schema import CATEGORIES, INTERNET_OPTIONS, MODEL_INPUT_COLUMNS, NUMERIC_BOUNDS
from Tests.conftest import PROJECT_DIR

INTERFACE_DIR = PROJECT_DIR / "Interface"

# En local, la base de test est décrite dans le .env ; en CI, par les variables d'environnement
load_dotenv(PROJECT_DIR / ".env", override=False)


@pytest.fixture(scope="module", autouse=True)
def interface_path():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(INTERFACE_DIR))
        yield


# ==========================================================================
#  Import CSV
# ==========================================================================
class TestImportCsv:
    def test_modele_de_fichier_relu_sans_erreur(self):
        from csv_import import read_clients_csv, template_csv

        clients = read_clients_csv(template_csv())
        assert len(clients) == 2
        assert clients["tenure"].dtype.kind == "i"
        assert clients["customer_id"].tolist() == ["CLI-0001", "CLI-0002"]

    def test_format_excel_francais(self, risky_client):
        from csv_import import read_clients_csv

        df = pd.DataFrame([{**risky_client, "MonthlyCharges": "75,5", "TotalCharges": "151,0"}])
        content = df.to_csv(index=False, sep=";").encode("cp1252")
        assert read_clients_csv(content)["MonthlyCharges"].iloc[0] == pytest.approx(75.5)

    def test_total_vide_d_un_nouveau_client(self, risky_client):
        from csv_import import read_clients_csv

        df = pd.DataFrame([{**risky_client, "tenure": 0, "TotalCharges": " "}])
        assert read_clients_csv(df.to_csv(index=False).encode())["TotalCharges"].iloc[0] == 0

    def test_erreurs_avec_numero_de_ligne_excel(self, risky_client, loyal_client):
        from csv_import import CsvError, read_clients_csv

        bad = dict(loyal_client, Contract="Weekly")
        content = pd.DataFrame([risky_client, bad]).to_csv(index=False).encode()
        with pytest.raises(CsvError) as error:
            read_clients_csv(content)
        # Ligne 1 = en-tête, donc le 2e client est en ligne 3
        assert error.value.details[0]["ligne"] == 3
        assert "valeur non autorisée" in error.value.details[0]["probleme"]

    def test_colonnes_manquantes(self):
        from csv_import import CsvError, read_clients_csv

        with pytest.raises(CsvError, match="Colonnes manquantes"):
            read_clients_csv(b"a,b\n1,2\n")

    def test_fichier_trop_gros(self):
        from csv_import import MAX_FILE_BYTES, CsvError, read_clients_csv

        with pytest.raises(CsvError, match="5 Mo"):
            read_clients_csv(b"x" * (MAX_FILE_BYTES + 1))

    def test_colonnes_en_trop_jamais_conservees(self, risky_client):
        from csv_import import read_clients_csv

        df = pd.DataFrame([{**risky_client, "email": "client@example.com", "nom": "Dupont"}])
        clients = read_clients_csv(df.to_csv(index=False).encode())
        assert "email" not in clients.columns and "nom" not in clients.columns

    def test_identifiant_client_piege_refuse(self, risky_client):
        from csv_import import CsvError, read_clients_csv

        df = pd.DataFrame([{**risky_client, "customer_id": "=HYPERLINK(\"http://x\")"}])
        with pytest.raises(CsvError):
            read_clients_csv(df.to_csv(index=False).encode())

    def test_export_neutralise_les_formules(self):
        from csv_import import to_csv_bytes

        content = to_csv_bytes(pd.DataFrame({"note": ["=1+1", "@SUM(A1)", "normal"]})).decode("utf-8-sig")
        assert "'=1+1" in content and "'@SUM(A1)" in content and "\nnormal" in content


# ==========================================================================
#  Authentification (avec une fausse base en mémoire)
# ==========================================================================
class FakeDatabase:
    """Imite les méthodes de Database utilisées par auth.py, sans PostgreSQL."""

    def __init__(self):
        self.users: dict[str, dict] = {}

    def get_user(self, username):
        return self.users.get(username)

    def create_user(self, username, password_hash, full_name):
        if username in self.users:
            return False
        self.users[username] = {"id": len(self.users) + 1, "username": username, "password_hash": password_hash,
                                "full_name": full_name, "failed_attempts": 0, "locked_until": None}
        return True

    def _by_id(self, user_id):
        return next(u for u in self.users.values() if u["id"] == user_id)

    def record_failed_login(self, user_id, max_attempts, lock_minutes):
        user = self._by_id(user_id)
        user["failed_attempts"] += 1
        if user["failed_attempts"] >= max_attempts:
            user["locked_until"] = datetime.now(UTC) + timedelta(minutes=lock_minutes)

    def record_successful_login(self, user_id):
        user = self._by_id(user_id)
        user["failed_attempts"], user["locked_until"] = 0, None


# Mot de passe de test, utilisé uniquement avec la fausse base et les comptes créés puis supprimés par les tests
GOOD_PASSWORD = "Rétention-2026-solide"  # noqa: S105


class TestAuthentification:
    @pytest.fixture
    def db(self):
        from auth import register

        database = FakeDatabase()
        ok, _ = register(database, "Claire.Martin", GOOD_PASSWORD, GOOD_PASSWORD, "Claire Martin")
        assert ok
        return database

    def test_identifiant_normalise_et_mot_de_passe_hache(self, db):
        user = db.get_user("claire.martin")
        assert user is not None
        assert user["password_hash"].startswith("$2b$")
        assert GOOD_PASSWORD not in user["password_hash"]

    def test_connexion_reussie(self, db):
        from auth import login

        user, _ = login(db, "  Claire.Martin ", GOOD_PASSWORD)
        assert user is not None and user.display_name == "Claire Martin"

    def test_meme_message_compte_inconnu_ou_mauvais_mot_de_passe(self, db):
        from auth import GENERIC_LOGIN_ERROR, login

        assert login(db, "inconnu", GOOD_PASSWORD) == (None, GENERIC_LOGIN_ERROR)
        assert login(db, "claire.martin", "mauvais") == (None, GENERIC_LOGIN_ERROR)

    def test_blocage_apres_cinq_echecs(self, db):
        from auth import MAX_FAILED_ATTEMPTS, login

        for _ in range(MAX_FAILED_ATTEMPTS):
            login(db, "claire.martin", "mauvais-mot-de-passe")
        # Même le bon mot de passe est refusé pendant le blocage
        user, message = login(db, "claire.martin", GOOD_PASSWORD)
        assert user is None
        assert "Trop de tentatives" in message

    def test_succes_remet_le_compteur_a_zero(self, db):
        from auth import login

        login(db, "claire.martin", "mauvais")
        login(db, "claire.martin", GOOD_PASSWORD)
        assert db.get_user("claire.martin")["failed_attempts"] == 0

    @pytest.mark.parametrize(
        ("password", "raison"),
        [
            ("Court-1!", "au moins 12"),
            ("toutenminuscules", "trois types"),
            ("Claire.Martin-2026!", "identifiant"),
            ("A" * 80 + "b1!", "trop long"),
        ],
    )
    def test_politique_de_mot_de_passe(self, password, raison):
        from auth import password_problem

        assert raison in password_problem(password, "claire.martin")

    def test_identifiant_deja_pris(self, db):
        from auth import register

        ok, message = register(db, "claire.martin", GOOD_PASSWORD, GOOD_PASSWORD, "")
        assert not ok and "déjà utilisé" in message

    def test_identifiant_invalide(self):
        from auth import register

        ok, _ = register(FakeDatabase(), "x'; DROP TABLE users;--", GOOD_PASSWORD, GOOD_PASSWORD, "")
        assert not ok


# ==========================================================================
#  En-têtes de sécurité
# ==========================================================================
class TestSecurite:
    def test_en_tetes_ajoutes(self):
        from security import SecurityHeadersMiddleware
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route
        from starlette.testclient import TestClient

        inner = Starlette(routes=[Route("/", lambda request: PlainTextResponse("ok"))])
        response = TestClient(SecurityHeadersMiddleware(inner)).get("/")
        assert response.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert response.headers["x-content-type-options"] == "nosniff"


# ==========================================================================
#  Cohérence avec le schéma partagé
# ==========================================================================
class TestCoherence:
    def test_tous_les_choix_du_formulaire_sont_autorises(self):
        from labels import CHOICES

        for field, allowed in CATEGORIES.items():
            assert set(CHOICES[field]) == set(allowed), field

    def test_contraintes_sql_alignees_sur_le_schema(self):
        """Les modalités et bornes de Database/schema.sql doivent être celles de attrition/schema.py."""
        from db import COLUMN_MAP

        sql = (PROJECT_DIR / "Database" / "schema.sql").read_text(encoding="utf-8")
        for field, allowed in CATEGORIES.items():
            column = COLUMN_MAP[field]
            match = re.search(rf"{column}\s+VARCHAR\(\d+\)\s+NOT NULL CHECK \({column} IN \((.*?)\)\)", sql, re.S)
            assert match, f"contrainte introuvable pour {column}"
            values = re.findall(r"'([^']*)'", match.group(1))
            assert set(values) == set(allowed), field
        for field in ("tenure", "MonthlyCharges", "TotalCharges"):
            low, high = NUMERIC_BOUNDS[field]
            assert re.search(rf"{COLUMN_MAP[field]} BETWEEN {low:g} AND {high:g}", sql), field

    def test_toutes_les_colonnes_du_modele_sont_stockees(self):
        from db import COLUMN_MAP

        assert list(COLUMN_MAP) == MODEL_INPUT_COLUMNS
        assert set(INTERNET_OPTIONS) <= set(COLUMN_MAP)


# ==========================================================================
#  Base PostgreSQL réelle (sautés si aucune base n'est configurée)
# ==========================================================================
needs_db = pytest.mark.skipif(not os.getenv("DB_PASSWORD"), reason="aucune base PostgreSQL configurée")


@pytest.fixture(scope="module")
def database():
    """Connexion à la base de test. Tout ce que les tests créent est supprimé à la fin."""
    if not os.getenv("DB_PASSWORD"):
        pytest.skip("aucune base PostgreSQL configurée")
    from db import Database
    from settings import Settings

    settings = Settings(
        db_host=os.getenv("DB_HOST", "localhost"), db_port=int(os.getenv("DB_PORT", "5432")),
        db_name=os.getenv("DB_NAME", "attrition"), db_user=os.getenv("DB_USER", "attrition"),
        db_password=os.environ["DB_PASSWORD"], api_url="", api_key="", allow_registration=False,
        timezone="Europe/Paris", session_timeout_minutes=30,
    )
    db = Database(settings)
    db.created = []  # identifiants des comptes de test, pour le nettoyage
    yield db
    with db.pool.connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM predictions WHERE user_id IN (SELECT id FROM users WHERE username = ANY(%s))",
                    (db.created,))
        cur.execute("DELETE FROM users WHERE username = ANY(%s)", (db.created,))
    db.close()


def test_base_injoignable_donne_une_erreur_claire():
    """Une base arrêtée doit produire DatabaseUnavailable (message à l'écran), pas un plantage."""
    import time

    from db import Database, DatabaseUnavailable
    from settings import Settings

    # Port 1 : aucune base n'y écoute (valeurs factices, aucun vrai secret)
    settings = Settings(db_host="127.0.0.1", db_port=1, db_name="x", db_user="x", db_password="x",  # noqa: S106
                        api_url="", api_key="", allow_registration=False, timezone="Europe/Paris",
                        session_timeout_minutes=30)
    db = Database(settings)
    start = time.perf_counter()
    try:
        with pytest.raises(DatabaseUnavailable):
            db.get_user("quelquun")
    finally:
        db.close()
    assert time.perf_counter() - start < 20


@needs_db
class TestBaseDeDonnees:
    def make_user(self, database) -> int:
        from auth import hash_password

        username = f"test_{uuid.uuid4().hex[:10]}"
        database.created.append(username)
        assert database.create_user(username, hash_password(GOOD_PASSWORD), "Test")
        return database.get_user(username)["id"]

    @staticmethod
    def prediction(proba=0.6):
        return {"churn_probability": proba, "will_churn": proba >= 0.25,
                "risk_level": "élevé" if proba >= 0.5 else "faible"}

    def test_enregistrement_et_historique(self, database, risky_client):
        user_id = self.make_user(database)
        clients = pd.DataFrame([{**risky_client, "customer_id": "CLI-T1"}])
        database.save_predictions(user_id, clients, [self.prediction()], "2.0.0", 0.25, source="unitaire")
        history = database.get_history(user_id)
        assert len(history) == 1 and history.loc[0, "customer_id"] == "CLI-T1"

    def test_un_conseiller_ne_voit_ni_ne_modifie_les_clients_d_un_autre(self, database, risky_client):
        alice, bob = self.make_user(database), self.make_user(database)
        database.save_predictions(alice, pd.DataFrame([risky_client]), [self.prediction()], "2.0.0", 0.25, "unitaire")
        alice_id = int(database.get_history(alice).loc[0, "id"])
        assert database.get_history(bob).empty
        assert database.set_outcome(bob, [alice_id], "parti") == 0
        assert database.get_history(alice).loc[0, "outcome"] == "inconnu"

    def test_retour_terrain_et_performance_reelle(self, database, risky_client, loyal_client):
        user_id = self.make_user(database)
        clients = pd.DataFrame([risky_client, loyal_client])
        database.save_predictions(user_id, clients, [self.prediction(0.8), self.prediction(0.05)], "2.0.0", 0.25, "lot")
        ids = database.get_history(user_id)["id"].tolist()
        assert database.set_outcome(user_id, ids, "parti") == 2
        stats = database.get_feedback_stats(user_id)
        assert stats["partis"] == 2 and stats["recall_reel"] == pytest.approx(0.5)

    def test_blocage_en_base(self, database):
        user_id = self.make_user(database)
        username = database.created[-1]
        for _ in range(5):
            database.record_failed_login(user_id, max_attempts=5, lock_minutes=15)
        assert database.get_user(username)["locked_until"] > datetime.now(UTC)
        database.record_successful_login(user_id)
        assert database.get_user(username)["failed_attempts"] == 0

    def test_la_base_refuse_une_valeur_impossible(self, database, risky_client):
        import psycopg

        user_id = self.make_user(database)
        bad = pd.DataFrame([{**risky_client, "tenure": 500}])
        with pytest.raises(psycopg.errors.CheckViolation):
            database.save_predictions(user_id, bad, [self.prediction()], "2.0.0", 0.25, "unitaire")

    def test_recherche_sans_injection(self, database, risky_client):
        user_id = self.make_user(database)
        database.save_predictions(user_id, pd.DataFrame([risky_client]), [self.prediction()], "2.0.0", 0.25,
                                  "unitaire")
        # Une tentative d'injection est traitée comme du texte : aucun résultat, aucune erreur
        assert database.get_history(user_id, search="' OR '1'='1").empty
