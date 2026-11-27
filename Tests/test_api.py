"""Tests de l'API FastAPI (Api/api.py), sans Docker ni serveur.

Le TestClient de FastAPI appelle l'application directement et déclenche son
démarrage complet (chargement et vérification du vrai modèle de Save_models/).

python -m pytest Tests/test_api.py -v
"""

import importlib
import json
import shutil

import pytest
from fastapi.testclient import TestClient

from attrition.config import MODEL_CARD_FILENAME, MODELS_DIR
from Tests.conftest import PROJECT_DIR

API_DIR = PROJECT_DIR / "Api"
# Clé de test assez longue pour passer le contrôle de robustesse au démarrage
TEST_KEY = "cle-de-test-suffisamment-longue-0123456789"


@pytest.fixture(scope="module")
def api():
    """Importe api.py une seule fois, avec une clé de test.

    La clé est lue à l'import : on la pose avant, pour que le .env local
    (lu avec override=False) ne puisse pas la remplacer.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("API_KEY", TEST_KEY)
        monkeypatch.delenv("MODEL_SHA256", raising=False)
        monkeypatch.syspath_prepend(str(API_DIR))
        yield importlib.import_module("api")


@pytest.fixture(scope="module")
def client(api):
    with TestClient(api.app) as test_client:
        yield test_client


def auth(key: str = TEST_KEY) -> dict:
    return {"X-API-Key": key}


# ==========================================================================
#  Démarrage et sécurité de la configuration
# ==========================================================================
class TestDemarrage:
    def test_refuse_de_demarrer_sans_cle(self, api, monkeypatch):
        monkeypatch.setattr(api, "API_KEY", None)
        with pytest.raises(RuntimeError, match="API_KEY"), TestClient(api.app):
            pass

    @pytest.mark.parametrize("weak_key", ["court", "change-me-change-me-change-me"])
    def test_refuse_une_cle_faible(self, api, monkeypatch, weak_key):
        monkeypatch.setattr(api, "API_KEY", weak_key)
        with pytest.raises(RuntimeError, match="trop faible"), TestClient(api.app):
            pass

    def test_refuse_un_modele_modifie(self, api, monkeypatch, tmp_path):
        # Copie du modèle dont on falsifie l'empreinte dans la fiche : le démarrage doit échouer
        model_dir = tmp_path / "models"
        shutil.copytree(MODELS_DIR, model_dir)
        card_path = model_dir / MODEL_CARD_FILENAME
        card = json.loads(card_path.read_text(encoding="utf-8"))
        card["artifacts_sha256"]["attrition_pipeline.joblib"] = "0" * 64
        card_path.write_text(json.dumps(card), encoding="utf-8")

        monkeypatch.setattr(api, "MODEL_DIR", model_dir)
        with pytest.raises(api.IntegrityError), TestClient(api.app):
            pass

    def test_refuse_une_empreinte_epinglee_differente(self, api, monkeypatch):
        monkeypatch.setattr(api, "MODEL_SHA256", "f" * 64)
        with pytest.raises(api.IntegrityError), TestClient(api.app):
            pass

    def test_health(self, client):
        body = client.get("/health").json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["explainer_loaded"] is True

    def test_fiche_du_modele(self, client):
        card = client.get("/model").json()
        assert 0 < card["decision_threshold"] < 1
        assert "test_metrics" in card and "fairness" in card


# ==========================================================================
#  Authentification
# ==========================================================================
class TestAuthentification:
    @pytest.mark.parametrize("route", ["/predict", "/explain"])
    def test_sans_cle(self, client, risky_client, route):
        assert client.post(route, json=risky_client).status_code == 401

    def test_mauvaise_cle(self, client, risky_client):
        assert client.post("/predict", json=risky_client, headers=auth("x" * 40)).status_code == 401

    def test_lot_sans_cle(self, client, risky_client):
        assert client.post("/predict/batch", json={"clients": [risky_client]}).status_code == 401

    def test_routes_publiques(self, client):
        for route in ("/", "/health", "/model", "/metrics"):
            assert client.get(route).status_code == 200


# ==========================================================================
#  Validation des entrées
# ==========================================================================
class TestValidation:
    @pytest.mark.parametrize(
        ("champ", "valeur"),
        [
            ("Contract", "Weekly"),           # modalité inconnue
            ("tenure", -1),                   # hors bornes
            ("tenure", "12"),                 # texte au lieu d'un nombre
            ("MonthlyCharges", 1000.0),       # hors bornes
            ("SeniorCitizen", 2),             # ni 0 ni 1
            ("customer_id", "Jean Dupont"),   # espace interdit : pas de nom en clair
            ("customer_id", "<script>"),      # pas de code
        ],
    )
    def test_valeur_invalide(self, client, risky_client, champ, valeur):
        risky_client[champ] = valeur
        assert client.post("/predict", json=risky_client, headers=auth()).status_code == 422

    def test_champ_manquant(self, client, risky_client):
        del risky_client["Contract"]
        assert client.post("/predict", json=risky_client, headers=auth()).status_code == 422

    def test_champ_inconnu(self, client, risky_client):
        risky_client["revenu_annuel"] = 50_000
        assert client.post("/predict", json=risky_client, headers=auth()).status_code == 422

    def test_incoherence_entre_colonnes(self, client, no_internet_client):
        no_internet_client["TechSupport"] = "Yes"  # support technique sans internet
        response = client.post("/predict", json=no_internet_client, headers=auth())
        assert response.status_code == 422
        erreurs = response.json()["detail"]["erreurs"]
        assert erreurs[0]["probleme"] == "Options internet incohérentes avec InternetService"

    def test_lot_vide_refuse(self, client):
        assert client.post("/predict/batch", json={"clients": []}, headers=auth()).status_code == 422

    def test_lot_trop_grand_refuse(self, client, risky_client):
        response = client.post("/predict/batch", json={"clients": [risky_client] * 1001}, headers=auth())
        assert response.status_code == 422

    def test_requete_trop_volumineuse(self, client):
        # 3 Mo de données : refusé avant même d'être lu
        response = client.post(
            "/predict", content=b"x" * (3 * 1024 * 1024),
            headers={**auth(), "Content-Type": "application/json"},
        )
        assert response.status_code == 413

    def test_lot_signale_la_ligne_fautive(self, client, risky_client, loyal_client):
        loyal_client["PhoneService"] = "No"  # incohérent avec MultipleLines = « Yes »
        response = client.post("/predict/batch", json={"clients": [risky_client, loyal_client]}, headers=auth())
        assert response.status_code == 422
        assert {e["ligne"] for e in response.json()["detail"]["erreurs"]} == {1}


# ==========================================================================
#  Prédictions
# ==========================================================================
class TestPredictions:
    def test_format_de_reponse(self, client, risky_client):
        risky_client["customer_id"] = "CLI-001"
        body = client.post("/predict", json=risky_client, headers=auth()).json()
        assert body["customer_id"] == "CLI-001"
        assert 0 <= body["churn_probability"] <= 1
        assert body["risk_level"] in {"faible", "modéré", "élevé"}
        assert set(body) >= {"will_churn", "decision_threshold", "model_version", "expected_gain_if_contacted"}

    def test_client_a_risque(self, client, risky_client):
        body = client.post("/predict", json=risky_client, headers=auth()).json()
        assert body["will_churn"] is True
        assert body["risk_level"] == "élevé"
        assert body["expected_gain_if_contacted"] > 0

    def test_client_fidele(self, client, loyal_client):
        body = client.post("/predict", json=loyal_client, headers=auth()).json()
        assert body["will_churn"] is False
        assert body["risk_level"] == "faible"

    def test_lot_et_bilan_de_campagne(self, client, risky_client, loyal_client, no_internet_client):
        payload = {
            "clients": [risky_client, loyal_client, no_internet_client],
            "campaign": {"offer_cost": 50, "acceptance_rate": 0.4, "horizon_months": 12},
        }
        body = client.post("/predict/batch", json=payload, headers=auth()).json()
        assert len(body["predictions"]) == 3
        assert [p["will_churn"] for p in body["predictions"]][:2] == [True, False]
        summary = body["campaign_summary"]
        assert summary["clients"] == 3
        assert summary["cout_campagne"] == 50 * summary["clients_contactes"]

    def test_lot_et_unitaire_coherents(self, client, risky_client):
        single = client.post("/predict", json=risky_client, headers=auth()).json()
        batch = client.post("/predict/batch", json={"clients": [risky_client]}, headers=auth()).json()
        assert batch["predictions"][0]["churn_probability"] == single["churn_probability"]

    def test_explication(self, client, risky_client):
        body = client.post("/explain", json=risky_client, headers=auth()).json()
        assert body["factors"], "au moins un facteur attendu"
        impacts = [abs(f["impact"]) for f in body["factors"]]
        assert impacts == sorted(impacts, reverse=True)
        # Les facteurs sont des variables d'origine, pas des colonnes encodées
        assert all("_" not in f["variable"] or f["variable"] in {"n_services", "auto_payment"} for f in body["factors"])
        assert any("engagement" in action for action in body["actions"])


# ==========================================================================
#  Confidentialité et en-têtes
# ==========================================================================
class TestConfidentialite:
    def test_metriques_sans_donnee_client(self, client, risky_client):
        risky_client["customer_id"] = "CLI-SECRET-42"
        client.post("/predict", json=risky_client, headers=auth())
        metrics = client.get("/metrics").text
        assert "attrition_predictions_total" in metrics
        assert "CLI-SECRET-42" not in metrics

    def test_en_tetes_de_securite(self, client, risky_client):
        response = client.post("/predict", json=risky_client, headers=auth())
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["X-Frame-Options"] == "DENY"

    def test_erreur_interne_sans_details(self, client, api, risky_client, monkeypatch):
        # On simule une panne du modèle : la réponse ne doit rien révéler de l'erreur
        def broken(*args, **kwargs):
            raise ValueError("détail interne à ne jamais montrer")

        monkeypatch.setattr(client.app.state.service, "predict", broken)
        local = TestClient(api.app, raise_server_exceptions=False)
        local.app.state.service = client.app.state.service
        response = local.post("/predict", json=risky_client, headers=auth())
        assert response.status_code == 500
        assert "détail interne" not in response.text
