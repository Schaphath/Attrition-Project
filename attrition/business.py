"""Combien rapporte une campagne de rétention ?

C'est la question que pose un directeur commercial, et c'est elle qui doit guider
le choix du seuil de décision, plutôt qu'une métrique abstraite.

Le raisonnement, volontairement simple pour rester explicable :

  - Contacter un client coûte `offer_cost` (remise, appel du conseiller…),
    qu'il comptait partir ou non.
  - Si le client allait partir, l'offre le retient avec une probabilité
    `acceptance_rate`. On sauve alors sa valeur sur la période :
    `horizon_months` × sa facture mensuelle.
  - Un client qu'on ne contacte pas ne coûte ni ne rapporte rien de plus.

Gain d'un client contacté = (1 s'il partait, 0 sinon) × acceptation × valeur − coût.

Les valeurs par défaut sont des hypothèses réalistes pour un opérateur télécom.
Elles sont modifiables partout (interface, configuration) : l'important est que
le raisonnement soit transparent, pas que ces chiffres soient exacts.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CampaignParams:
    # Coût d'une offre, en euros par client contacté : une remise d'environ un mois
    # de facture (≈ 65 €) plus le temps du conseiller (≈ 5 €). On le compte pour
    # TOUS les clients contactés : un fidèle à qui l'on propose une remise l'accepte
    # aussi volontiers. C'est précisément le coût des fausses alertes.
    offer_cost: float = 70.0
    acceptance_rate: float = 0.30   # part des futurs partants qui acceptent l'offre et restent
    horizon_months: int = 12        # durée sur laquelle on compte la valeur d'un client sauvé

    def __post_init__(self):
        # On refuse tout de suite des hypothèses absurdes, plutôt que de produire
        # un ROI fantaisiste sans prévenir.
        if self.offer_cost < 0:
            raise ValueError("Le coût de l'offre ne peut pas être négatif.")
        if not 0 <= self.acceptance_rate <= 1:
            raise ValueError("Le taux d'acceptation doit être compris entre 0 et 1.")
        if self.horizon_months <= 0:
            raise ValueError("L'horizon doit être d'au moins un mois.")

    def to_dict(self) -> dict:
        return asdict(self)


def customer_value(monthly_charges, params: CampaignParams) -> np.ndarray:
    """Valeur d'un client retenu : ce qu'il paiera sur l'horizon choisi."""
    return np.asarray(monthly_charges, dtype=float) * params.horizon_months


def realized_profit(y_true, contacted, monthly_charges, params: CampaignParams) -> float:
    """Gain d'une campagne quand on CONNAÎT les vrais départs (jeu de test, retours terrain).

    On ne sait pas qui aurait accepté l'offre : on applique donc le taux d'acceptation
    en moyenne. Le résultat est un gain espéré, mais calculé sur les vrais partants.
    """
    y_true = np.asarray(y_true, dtype=int)
    contacted = np.asarray(contacted, dtype=bool)
    value = customer_value(monthly_charges, params)

    saved = (contacted & (y_true == 1)) * params.acceptance_rate * value
    cost = contacted * params.offer_cost
    return float(saved.sum() - cost.sum())


def expected_profit(proba, contacted, monthly_charges, params: CampaignParams) -> float:
    """Gain espéré quand on ne connaît PAS l'avenir (clients actuels à scorer).

    On remplace « il partait vraiment » par la probabilité donnée par le modèle.
    Cela n'a de sens que si les probabilités sont bien calibrées : c'est pour
    cette raison que l'entraînement vérifie et corrige la calibration.
    """
    proba = np.asarray(proba, dtype=float)
    contacted = np.asarray(contacted, dtype=bool)
    value = customer_value(monthly_charges, params)

    gain = contacted * (proba * params.acceptance_rate * value - params.offer_cost)
    return float(gain.sum())


def profit_curve(y_true, proba, monthly_charges, params: CampaignParams, n_points: int = 99) -> pd.DataFrame:
    """Gain de la campagne pour chaque seuil possible (contacter si proba >= seuil)."""
    proba = np.asarray(proba, dtype=float)
    thresholds = np.linspace(0.01, 0.99, n_points)
    rows = []
    for t in thresholds:
        contacted = proba >= t
        rows.append({
            "threshold": t,
            "profit": realized_profit(y_true, contacted, monthly_charges, params),
            "contacted_share": contacted.mean(),
        })
    return pd.DataFrame(rows)


def best_profit_threshold(y_true, proba, monthly_charges, params: CampaignParams) -> tuple[float, float]:
    """Seuil qui maximise le gain de la campagne. Renvoie (seuil, gain)."""
    curve = profit_curve(y_true, proba, monthly_charges, params)
    best = curve.loc[curve["profit"].idxmax()]
    return float(best["threshold"]), float(best["profit"])


def should_contact(proba, monthly_charges, params: CampaignParams) -> np.ndarray:
    """Règle individuelle : contacter un client dès que son gain espéré est positif.

    proba × acceptation × valeur > coût. Un client qui paie cher mérite d'être
    contacté même avec un risque modéré ; un petit forfait, seulement si le risque
    est très élevé. C'est la règle qu'utilise le simulateur de campagne.
    """
    value = customer_value(monthly_charges, params)
    return np.asarray(proba, dtype=float) * params.acceptance_rate * value > params.offer_cost


def risk_level(proba: float, threshold: float) -> str:
    """Niveau de risque lisible par un conseiller.

    - « faible » : sous le seuil de décision, on ne contacte pas ;
    - « modéré » : au-dessus du seuil, contact conseillé ;
    - « élevé »  : le client a plus d'une chance sur deux de partir, contact prioritaire.
    """
    if proba >= max(0.5, threshold):
        return "élevé"
    if proba >= threshold:
        return "modéré"
    return "faible"


def campaign_summary(proba, monthly_charges, contacted, params: CampaignParams) -> dict:
    """Résumé chiffré d'une campagne, prêt à afficher dans l'interface ou un email."""
    proba = np.asarray(proba, dtype=float)
    contacted = np.asarray(contacted, dtype=bool)
    value = customer_value(monthly_charges, params)

    n_contacted = int(contacted.sum())
    cost = n_contacted * params.offer_cost
    expected_churners = float(proba[contacted].sum())
    expected_saved_revenue = float((proba * params.acceptance_rate * value)[contacted].sum())
    profit = expected_saved_revenue - cost

    return {
        "clients": int(len(proba)),
        "clients_contactes": n_contacted,
        "partants_attendus_parmi_contactes": round(expected_churners, 1),
        "clients_sauves_attendus": round(expected_churners * params.acceptance_rate, 1),
        "cout_campagne": round(cost, 2),
        "revenu_sauve_attendu": round(expected_saved_revenue, 2),
        "gain_net_attendu": round(profit, 2),
        # Retour sur investissement : 1,5 signifie « chaque euro dépensé en rapporte 1,50 de plus »
        "roi": round(profit / cost, 2) if cost > 0 else None,
    }
