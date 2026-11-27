"""Tests du paquet partagé attrition/ : validation, préparation, rentabilité, actions.

Ce sont des tests rapides, sans modèle ni données : ils vérifient que chaque
brique fait exactement ce qu'elle annonce.

python -m pytest Tests/test_package.py -v
"""

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from attrition import business, retention
from attrition.features import EXCLUDED_FROM_MODEL, FeatureEngineer, build_preprocessor, clean_raw_data
from attrition.schema import MODEL_INPUT_COLUMNS, summarize_errors, validate_clients


def frame(*clients: dict) -> pd.DataFrame:
    return pd.DataFrame(list(clients))[MODEL_INPUT_COLUMNS]


def problems(*clients: dict) -> set[str]:
    """Liste des problèmes détectés (on passe par le résumé : le message brut de Pandera encode les accents)."""
    try:
        validate_clients(frame(*clients))
    except pa.errors.SchemaErrors as error:
        return {e["probleme"] for e in summarize_errors(error)}
    return set()


# ==========================================================================
#  Validation des clients
# ==========================================================================
class TestSchema:
    def test_clients_types_valides(self, risky_client, loyal_client, no_internet_client):
        validated = validate_clients(frame(risky_client, loyal_client, no_internet_client))
        assert len(validated) == 3

    @pytest.mark.parametrize(
        ("champ", "valeur"),
        [("Contract", "Weekly"), ("gender", "Unknown"), ("PaymentMethod", "Bitcoin")],
    )
    def test_modalite_inconnue_refusee(self, risky_client, champ, valeur):
        risky_client[champ] = valeur
        with pytest.raises(pa.errors.SchemaErrors):
            validate_clients(frame(risky_client))

    @pytest.mark.parametrize(
        ("champ", "valeur"), [("tenure", -1), ("tenure", 500), ("MonthlyCharges", 5.0), ("TotalCharges", -10.0)]
    )
    def test_valeur_hors_bornes_refusee(self, risky_client, champ, valeur):
        risky_client[champ] = valeur
        with pytest.raises(pa.errors.SchemaErrors):
            validate_clients(frame(risky_client))

    def test_option_internet_sans_internet_refusee(self, no_internet_client):
        no_internet_client["OnlineSecurity"] = "Yes"
        assert problems(no_internet_client) == {"Options internet incohérentes avec InternetService"}

    def test_lignes_multiples_sans_telephone_refusees(self, risky_client):
        risky_client["PhoneService"] = "No"  # mais MultipleLines vaut toujours « No » au lieu de « No phone service »
        assert problems(risky_client) == {"MultipleLines incohérent avec PhoneService"}

    def test_total_facture_impossible_refuse(self, risky_client):
        risky_client["TotalCharges"] = 9000.0  # 2 mois à 75 € ne peuvent pas faire 9 000 €
        assert problems(risky_client) == {"TotalCharges trop élevé pour l'ancienneté et la facture"}

    def test_resume_des_erreurs_une_ligne_par_probleme(self, risky_client, loyal_client):
        risky_client["tenure"] = -3
        loyal_client["InternetService"] = "No"
        try:
            validate_clients(frame(risky_client, loyal_client))
        except pa.errors.SchemaErrors as error:
            erreurs = summarize_errors(error)
        # Une règle de ligne n'apparaît qu'une fois, pas une fois par colonne
        assert len(erreurs) == len({(e["ligne"], e["colonne"], e["probleme"]) for e in erreurs})
        assert {e["ligne"] for e in erreurs} == {0, 1}
        assert any(e["colonne"] == "tenure" and e["valeur"] == "-3" for e in erreurs)


# ==========================================================================
#  Nettoyage et préparation
# ==========================================================================
class TestFeatures:
    def test_total_vide_des_nouveaux_clients_vaut_zero(self, risky_client):
        raw = pd.DataFrame([{**risky_client, "tenure": 0, "TotalCharges": " ", "Churn": "No"}])
        assert clean_raw_data(raw)["TotalCharges"].iloc[0] == 0.0

    def test_total_vide_chez_un_ancien_client_est_une_erreur(self, risky_client):
        raw = pd.DataFrame([{**risky_client, "tenure": 30, "TotalCharges": " ", "Churn": "No"}])
        with pytest.raises(ValueError, match="manquante"):
            clean_raw_data(raw)

    def test_cible_recodee_en_0_1(self, risky_client, loyal_client):
        raw = pd.DataFrame([{**risky_client, "Churn": "Yes"}, {**loyal_client, "Churn": "No"}])
        assert clean_raw_data(raw)["Churn"].tolist() == [1, 0]

    def test_variables_creees_et_ecartees(self, risky_client, loyal_client):
        out = FeatureEngineer().transform(frame(risky_client, loyal_client))
        assert out["n_services"].tolist() == [0, 4]
        assert out["auto_payment"].tolist() == [0, 1]
        for column in EXCLUDED_FROM_MODEL:
            assert column not in out.columns

    def test_modalite_inconnue_ignoree_sans_plantage(self, risky_client, loyal_client):
        # Garde-fou du pipeline : même si une modalité inconnue échappait à la validation,
        # la préparation ne doit pas planter (handle_unknown="ignore").
        engineer = FeatureEngineer()
        prep = build_preprocessor().fit(engineer.transform(frame(risky_client, loyal_client)))
        weird = frame(risky_client)
        weird.loc[0, "Contract"] = "Weekly"
        assert prep.transform(engineer.transform(weird)).shape[0] == 1


# ==========================================================================
#  Rentabilité
# ==========================================================================
class TestBusiness:
    params = business.CampaignParams(offer_cost=20, acceptance_rate=0.5, horizon_months=12)

    def test_hypotheses_absurdes_refusees(self):
        with pytest.raises(ValueError):
            business.CampaignParams(offer_cost=-1)
        with pytest.raises(ValueError):
            business.CampaignParams(acceptance_rate=1.5)
        with pytest.raises(ValueError):
            business.CampaignParams(horizon_months=0)

    def test_gain_realise_calcul_a_la_main(self):
        # Deux clients à 100 €/mois, tous deux contactés, un seul partait :
        # revenu sauvé = 0,5 × 12 × 100 = 600 €, coût = 2 × 20 = 40 €, gain = 560 €
        gain = business.realized_profit([1, 0], [True, True], [100, 100], self.params)
        assert gain == pytest.approx(560)

    def test_ne_contacter_personne_ne_coute_rien(self):
        assert business.realized_profit([1, 1, 0], [False] * 3, [50, 60, 70], self.params) == 0

    def test_gain_espere(self):
        # proba 0,4 × 0,5 × 1 200 € - 20 € = 220 €
        assert business.expected_profit([0.4], [True], [100], self.params) == pytest.approx(220)

    def test_regle_individuelle(self):
        # Seuil de rentabilité d'un client à 100 € : 20 / (0,5 × 1 200) ≈ 0,033
        decisions = business.should_contact([0.02, 0.05], [100, 100], self.params)
        assert decisions.tolist() == [False, True]

    def test_seuil_optimal_sur_un_cas_evident(self):
        y = np.array([1, 1, 0, 0])
        proba = np.array([0.9, 0.8, 0.1, 0.05])
        threshold, profit = business.best_profit_threshold(y, proba, [100] * 4, self.params)
        # Le meilleur choix contacte exactement les deux partants
        assert 0.1 < threshold <= 0.8
        assert profit == pytest.approx(2 * 600 - 2 * 20)

    @pytest.mark.parametrize(("proba", "niveau"), [(0.1, "faible"), (0.3, "modéré"), (0.7, "élevé")])
    def test_niveau_de_risque(self, proba, niveau):
        assert business.risk_level(proba, threshold=0.25) == niveau

    def test_bilan_de_campagne(self):
        summary = business.campaign_summary([0.5, 0.1], [100, 100], [True, False], self.params)
        assert summary["clients_contactes"] == 1
        assert summary["cout_campagne"] == 20
        assert summary["revenu_sauve_attendu"] == pytest.approx(300)
        assert summary["roi"] == pytest.approx(14.0)


# ==========================================================================
#  Explications et actions de rétention
# ==========================================================================
class TestRetention:
    def test_variable_d_origine(self):
        assert retention.source_variable("PaymentMethod_Electronic check") == "PaymentMethod"
        assert retention.source_variable("Contract_Month-to-month") == "Contract"
        assert retention.source_variable("tenure") == "tenure"

    def test_contributions_regroupees_et_triees(self, risky_client):
        columns = ["Contract_Month-to-month", "Contract_Two year", "tenure", "MonthlyCharges"]
        factors = retention.group_contributions(columns, [0.5, 0.1, -0.8, 0.05], risky_client)
        assert [f.variable for f in factors] == ["tenure", "Contract", "MonthlyCharges"]
        assert factors[1].impact == pytest.approx(0.6)
        assert factors[0].direction == "réduit le risque"

    def test_actions_pour_un_client_a_risque(self, risky_client):
        factors = retention.group_contributions(
            ["Contract_Month-to-month", "PaymentMethod_Electronic check", "OnlineSecurity_No"],
            [0.6, 0.3, 0.2], risky_client,
        )
        actions = retention.suggest_actions(risky_client, factors)
        assert len(actions) == 3
        assert "engagement" in actions[0]
        assert "prélèvement" in actions[1]

    def test_pas_d_action_inutile_pour_un_client_fidele(self, loyal_client):
        factors = retention.group_contributions(["Contract_Two year", "tenure"], [-0.9, -0.7], loyal_client)
        actions = retention.suggest_actions(loyal_client, factors)
        assert actions == ["Aucune action particulière : le client ne présente pas de facteur de risque marqué."]
