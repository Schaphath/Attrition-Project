"""Tests du modèle sauvegardé (Save_models/) et des données d'entraînement.

Ces tests sont le dernier rempart avant la publication : en CI, un modèle qui ne
passe pas les seuils de qualité, dont la fiche ne correspond pas au fichier, ou
qui traite un groupe de clients nettement moins bien qu'un autre, bloque le build
des images Docker.

python -m pytest Tests/test_model.py -v
"""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from attrition import business
from attrition.config import (
    EXPLAINER_FILENAME,
    MODEL_CARD_FILENAME,
    MODEL_FILENAME,
    MODELS_DIR,
    QUALITY_GATES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from attrition.schema import MODEL_INPUT_COLUMNS, validate_clients

# Écart de recall maximal toléré entre hommes et femmes (le genre n'est pas utilisé
# par le modèle : un écart important signalerait une discrimination indirecte)
MAX_GENDER_RECALL_GAP = 0.10


@pytest.fixture(scope="module")
def card() -> dict:
    return json.loads((MODELS_DIR / MODEL_CARD_FILENAME).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODELS_DIR / MODEL_FILENAME)


@pytest.fixture(scope="module")
def test_split(dataset):
    """Reconstitue EXACTEMENT le jeu de test de train.py (même graine, même découpage)."""
    X, y = dataset[MODEL_INPUT_COLUMNS], dataset[TARGET].astype(int)
    _, X_test, _, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    return X_test, y_test.to_numpy()


# ==========================================================================
#  Données
# ==========================================================================
class TestDonnees:
    def test_volume_et_taux_de_depart(self, dataset):
        assert len(dataset) == 7043
        assert 0.25 < dataset[TARGET].mean() < 0.28

    def test_toutes_les_lignes_respectent_le_schema(self, dataset):
        validate_clients(dataset, with_target=True)

    def test_aucune_valeur_manquante(self, dataset):
        assert not dataset[MODEL_INPUT_COLUMNS + [TARGET]].isna().any().any()


# ==========================================================================
#  Cohérence entre le modèle, sa fiche et l'environnement
# ==========================================================================
class TestFicheDuModele:
    def test_empreintes_des_fichiers(self, card):
        for filename in (MODEL_FILENAME, EXPLAINER_FILENAME):
            actual = hashlib.sha256((MODELS_DIR / filename).read_bytes()).hexdigest()
            assert actual == card["artifacts_sha256"][filename], f"{filename} ne correspond pas à sa fiche"

    def test_meme_version_de_scikit_learn(self, card):
        # Un modèle picklé ne se recharge de façon fiable qu'avec la version qui l'a produit
        assert card["sklearn_version"] == sklearn.__version__

    def test_colonnes_attendues(self, card):
        assert card["input_columns"] == MODEL_INPUT_COLUMNS

    def test_seuil_de_la_fiche_egal_au_seuil_du_modele(self, card, model):
        assert model.threshold == pytest.approx(card["decision_threshold"], abs=1e-4)
        assert 0 < model.threshold < 1

    def test_classes_du_modele(self, model):
        assert list(model.classes_) == [0, 1]

    def test_seuils_de_qualite_annonces_comme_atteints(self, card):
        assert card["quality_gates_passed"] is True


# ==========================================================================
#  Performance réelle, recalculée sur le jeu de test
# ==========================================================================
@pytest.fixture(scope="module")
def scores(model, test_split):
    X_test, y_test = test_split
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    return {
        "roc_auc": roc_auc_score(y_test, proba),
        "average_precision": average_precision_score(y_test, proba),
        "recall": recall_score(y_test, y_pred),
        "brier": brier_score_loss(y_test, proba),
    }


class TestPerformance:
    @pytest.mark.parametrize("metric", ["roc_auc", "average_precision", "recall"])
    def test_seuil_minimal_atteint(self, scores, metric):
        assert scores[metric] >= QUALITY_GATES[metric], f"{metric} = {scores[metric]:.3f}"

    def test_probabilites_fiables(self, scores):
        assert scores["brier"] <= QUALITY_GATES["brier"]

    def test_scores_identiques_a_la_fiche(self, scores, card):
        # Si ces chiffres divergent, la fiche ne décrit pas le modèle réellement livré
        for metric in ("roc_auc", "average_precision", "recall"):
            assert scores[metric] == pytest.approx(card["test_metrics"][metric], abs=1e-3)

    def test_le_modele_rapporte_plus_que_contacter_tout_le_monde(self, model, test_split):
        X_test, y_test = test_split
        params = business.CampaignParams()
        with_model = business.realized_profit(y_test, model.predict(X_test), X_test["MonthlyCharges"], params)
        everyone = business.realized_profit(y_test, np.ones_like(y_test), X_test["MonthlyCharges"], params)
        assert with_model > everyone
        assert with_model > 0


# ==========================================================================
#  Équité et robustesse
# ==========================================================================
class TestEquiteEtRobustesse:
    def test_recall_comparable_entre_hommes_et_femmes(self, model, test_split):
        X_test, y_test = test_split
        y_pred = model.predict(X_test)
        recalls = [
            recall_score(y_test[mask], y_pred[mask])
            for mask in ((X_test["gender"] == g).to_numpy() for g in ("Female", "Male"))
        ]
        assert abs(recalls[0] - recalls[1]) <= MAX_GENDER_RECALL_GAP

    def test_le_genre_ne_change_pas_le_score(self, model, risky_client):
        # Le genre est écarté du modèle : changer cette seule valeur ne doit rien changer
        women = pd.DataFrame([risky_client])[MODEL_INPUT_COLUMNS]
        men = women.assign(gender="Male")
        assert model.predict_proba(women)[0, 1] == pytest.approx(model.predict_proba(men)[0, 1])

    def test_profils_extremes(self, model, risky_client, loyal_client):
        clients = pd.DataFrame([risky_client, loyal_client])[MODEL_INPUT_COLUMNS]
        proba = model.predict_proba(clients)[:, 1]
        assert proba[0] > 0.5 > proba[1]
        assert proba[1] < 0.1

    def test_valeurs_limites_acceptees(self, model, loyal_client):
        # Bornes du schéma, au-delà des valeurs vues à l'entraînement : pas de plantage
        loyal_client.update(tenure=120, MonthlyCharges=250.0, TotalCharges=30_000.0)
        proba = model.predict_proba(pd.DataFrame([loyal_client])[MODEL_INPUT_COLUMNS])[:, 1]
        assert 0 <= proba[0] <= 1

    def test_prediction_deterministe(self, model, test_split):
        X_test, _ = test_split
        first = model.predict_proba(X_test.head(50))
        second = model.predict_proba(X_test.head(50))
        np.testing.assert_array_equal(first, second)
