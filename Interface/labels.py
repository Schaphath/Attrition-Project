"""Libellés français affichés au conseiller.

Le modèle et la base gardent les valeurs d'origine (« Month-to-month », « Fiber optic »…).
Seul l'affichage est traduit : on peut ainsi changer un libellé sans rien casser.
"""

from attrition.schema import INTERNET_OPTIONS

YES_NO = {"No": "Non", "Yes": "Oui"}
OPTION = {"No": "Non", "Yes": "Oui", "No internet service": "Pas d'internet"}

CHOICES: dict[str, dict] = {
    "gender": {"Female": "Femme", "Male": "Homme"},
    "SeniorCitizen": {"0": "Non", "1": "Oui"},
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": {"No": "Non", "Yes": "Oui", "No phone service": "Pas de téléphone"},
    "InternetService": {"DSL": "ADSL", "Fiber optic": "Fibre optique", "No": "Pas d'internet"},
    **{option: OPTION for option in INTERNET_OPTIONS},
    "Contract": {"Month-to-month": "Sans engagement (mensuel)", "One year": "Engagement 1 an",
                 "Two year": "Engagement 2 ans"},
    "PaperlessBilling": YES_NO,
    "PaymentMethod": {
        "Electronic check": "Chèque électronique",
        "Mailed check": "Chèque papier",
        "Bank transfer (automatic)": "Prélèvement bancaire (auto.)",
        "Credit card (automatic)": "Carte bancaire (auto.)",
    },
}

FIELD_LABELS = {
    "gender": "Genre",
    "SeniorCitizen": "Senior (65 ans et plus)",
    "Partner": "En couple",
    "Dependents": "Personnes à charge",
    "tenure": "Ancienneté (mois)",
    "PhoneService": "Téléphonie",
    "MultipleLines": "Lignes multiples",
    "InternetService": "Internet",
    "OnlineSecurity": "Sécurité en ligne",
    "OnlineBackup": "Sauvegarde en ligne",
    "DeviceProtection": "Protection de l'appareil",
    "TechSupport": "Support technique",
    "StreamingTV": "TV en streaming",
    "StreamingMovies": "Films en streaming",
    "Contract": "Contrat",
    "PaperlessBilling": "Facture en ligne",
    "PaymentMethod": "Mode de paiement",
    "MonthlyCharges": "Facture mensuelle (€)",
    "TotalCharges": "Total déjà facturé (€)",
}

RISK_LABELS = {"faible": "Faible", "modéré": "Modéré", "élevé": "Élevé"}
OUTCOME_LABELS = {"inconnu": "À confirmer", "parti": "Parti", "resté": "Resté"}


def translate(column: str, value) -> str:
    """Valeur affichable d'un champ (renvoie la valeur d'origine si aucune traduction)."""
    return CHOICES.get(column, {}).get(str(value), str(value))
