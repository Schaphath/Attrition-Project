"""Traduire une explication du modèle en langage de conseiller clientèle.

SHAP dit « la colonne Contract_Month-to-month pousse le score vers le haut ».
Un conseiller a besoin d'entendre « son contrat sans engagement augmente le
risque : proposez-lui un engagement d'un an avec une remise ».

Ce module fait cette traduction en deux temps :
  1. regrouper les colonnes techniques par variable d'origine (les colonnes
     Contract_One year, Contract_Two year… redeviennent « Contrat ») ;
  2. associer à chaque facteur de risque une action de rétention concrète.

Les règles sont volontairement simples et lisibles : c'est au métier de les
faire évoluer, pas au modèle.
"""

from dataclasses import dataclass

from attrition.schema import CATEGORIES, INTERNET_OPTIONS

# Libellés affichés au conseiller pour chaque variable d'origine
LABELS = {
    "SeniorCitizen": "Client senior",
    "Partner": "En couple",
    "Dependents": "Personnes à charge",
    "tenure": "Ancienneté",
    "MultipleLines": "Lignes multiples",
    "InternetService": "Type d'internet",
    "OnlineSecurity": "Sécurité en ligne",
    "OnlineBackup": "Sauvegarde en ligne",
    "DeviceProtection": "Protection de l'appareil",
    "TechSupport": "Support technique",
    "StreamingTV": "TV en streaming",
    "StreamingMovies": "Films en streaming",
    "Contract": "Type de contrat",
    "PaperlessBilling": "Facture dématérialisée",
    "PaymentMethod": "Mode de paiement",
    "MonthlyCharges": "Facture mensuelle",
    "TotalCharges": "Total déjà facturé",
    "n_services": "Nombre d'options souscrites",
    "auto_payment": "Paiement automatique",
}

PROTECTION_OPTIONS = {
    "OnlineSecurity": "la sécurité en ligne",
    "TechSupport": "le support technique",
    "OnlineBackup": "la sauvegarde en ligne",
    "DeviceProtection": "la protection de l'appareil",
}


@dataclass(frozen=True)
class Factor:
    """Un facteur d'explication, prêt à être affiché."""

    variable: str        # nom technique de la variable d'origine
    label: str           # libellé pour un humain
    value: str           # valeur du client, en texte
    impact: float        # contribution SHAP (log-odds) : > 0 augmente le risque
    direction: str       # « augmente le risque » ou « réduit le risque »


def source_variable(column: str) -> str:
    """Retrouve la variable d'origine d'une colonne encodée.

    Exemple : « PaymentMethod_Electronic check » -> « PaymentMethod ».
    On teste les noms connus plutôt que de couper au premier « _ » : certaines
    modalités contiennent elles-mêmes des espaces ou des tirets.
    """
    for variable in CATEGORIES:
        if column.startswith(f"{variable}_"):
            return variable
    return column


def group_contributions(columns, contributions, client: dict) -> list[Factor]:
    """Additionne les contributions SHAP par variable d'origine et trie par importance.

    Les valeurs SHAP sont additives : la somme des colonnes d'une même variable
    est bien l'effet total de cette variable sur le score du client.
    """
    totals: dict[str, float] = {}
    for column, value in zip(columns, contributions, strict=True):
        variable = source_variable(column)
        totals[variable] = totals.get(variable, 0.0) + float(value)

    factors = []
    for variable, impact in totals.items():
        if variable == "n_services":
            shown = str(sum(client.get(option) == "Yes" for option in INTERNET_OPTIONS))
        elif variable == "auto_payment":
            shown = "oui" if "automatic" in str(client.get("PaymentMethod", "")) else "non"
        else:
            shown = str(client.get(variable, ""))
        factors.append(Factor(
            variable=variable,
            label=LABELS.get(variable, variable),
            value=shown,
            impact=round(impact, 4),
            direction="augmente le risque" if impact > 0 else "réduit le risque",
        ))
    return sorted(factors, key=lambda f: abs(f.impact), reverse=True)


def suggest_actions(client: dict, factors: list[Factor], max_actions: int = 3) -> list[str]:
    """Propose jusqu'à trois actions de rétention, des plus utiles aux moins utiles.

    On ne propose une action que si le facteur correspondant AUGMENTE le risque
    de ce client-là : inutile de parler d'engagement à quelqu'un qui en a déjà un.
    L'ordre suit l'importance du facteur dans l'explication.
    """
    actions: list[str] = []

    def add(text: str):
        if text not in actions:
            actions.append(text)

    for factor in factors:
        if factor.impact <= 0:
            continue
        variable = factor.variable

        if variable == "Contract" and client.get("Contract") == "Month-to-month":
            add("Proposer un engagement d'un an avec une remise sur les premiers mois.")
        elif variable in ("PaymentMethod", "auto_payment") and "automatic" not in client.get("PaymentMethod", ""):
            add("Proposer le prélèvement automatique, avec un petit geste commercial à la clé.")
        elif variable in PROTECTION_OPTIONS and client.get(variable) == "No":
            add(f"Offrir trois mois de {PROTECTION_OPTIONS[variable]} pour faire découvrir l'option.")
        elif variable == "InternetService" and client.get("InternetService") == "Fiber optic":
            add("Vérifier la qualité de la connexion fibre et proposer un rendez-vous technique si besoin.")
        elif variable in ("MonthlyCharges", "TotalCharges"):
            add("Revoir le forfait avec le client : proposer une offre mieux adaptée à son usage réel.")
        elif variable == "tenure" and client.get("tenure", 99) < 12:
            add("Intégrer le client au programme d'accueil : appel de suivi et point à six mois.")
        elif variable == "n_services":
            add("Présenter les options incluses ou à prix réduit : un client équipé part beaucoup moins.")

        if len(actions) >= max_actions:
            break

    if not actions:
        actions.append("Aucune action particulière : le client ne présente pas de facteur de risque marqué.")
    return actions
