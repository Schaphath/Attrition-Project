"""Ce qu'est un client valide.

Toutes les règles sont écrites une seule fois, ici, puis réutilisées par :
  - l'entraînement, pour vérifier les données avant d'apprendre quoi que ce soit ;
  - l'API, pour refuser une requête incohérente avant qu'elle n'atteigne le modèle ;
  - l'interface, pour signaler la ligne fautive d'un fichier CSV importé.

On distingue deux niveaux de contrôle :
  1. chaque colonne prise seule (type, modalités autorisées, bornes) ;
  2. la cohérence entre colonnes. Par exemple, un client sans internet ne peut pas
     avoir souscrit à la sécurité en ligne. Ce genre d'erreur passe inaperçu avec
     une validation colonne par colonne, mais fausse complètement la prédiction.
"""

import pandas as pd
import pandera.pandas as pa

# --------------------------------------------------------------------------
#  Les modalités autorisées, exactement comme dans les données d'origine
# --------------------------------------------------------------------------
YES_NO = ["No", "Yes"]
NO_PHONE = "No phone service"
NO_INTERNET = "No internet service"

# Les six options qui n'existent que si le client a internet
INTERNET_OPTIONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["No", NO_PHONE, "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{option: ["No", NO_INTERNET, "Yes"] for option in INTERNET_OPTIONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

# Bornes volontairement un peu plus larges que les données d'entraînement
# (ancienneté de 0 à 72 mois, facture de 18 à 119 €) : on accepte un client un peu
# atypique, mais on refuse une valeur qui ne peut être qu'une erreur de saisie.
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "SeniorCitizen": (0, 1),
    "tenure": (0, 120),            # en mois
    "MonthlyCharges": (10, 250),   # en euros
    "TotalCharges": (0, 30_000),   # en euros
}

# Les colonnes que le modèle reçoit, dans l'ordre. L'identifiant client n'en fait
# pas partie : il ne dit rien du comportement et ne doit jamais influencer le score.
CATEGORICAL_FEATURES = list(CATEGORIES)
NUMERIC_FEATURES = list(NUMERIC_BOUNDS)
MODEL_INPUT_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", *INTERNET_OPTIONS,
    "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


# --------------------------------------------------------------------------
#  Règles de cohérence entre colonnes
# --------------------------------------------------------------------------
def phone_is_consistent(df: pd.DataFrame) -> pd.Series:
    """« No phone service » si et seulement si le client n'a pas de téléphone."""
    no_phone = df["PhoneService"] == "No"
    says_no_phone = df["MultipleLines"] == NO_PHONE
    return no_phone == says_no_phone


def internet_is_consistent(df: pd.DataFrame) -> pd.Series:
    """« No internet service » partout si et seulement si le client n'a pas internet."""
    no_internet = df["InternetService"] == "No"
    ok = pd.Series(True, index=df.index)
    for option in INTERNET_OPTIONS:
        ok &= no_internet == (df[option] == NO_INTERNET)
    return ok


def total_is_plausible(df: pd.DataFrame) -> pd.Series:
    """Le total facturé ne peut pas dépasser de beaucoup « ancienneté × facture actuelle ».

    Dans les données, l'écart reste sous 60 % (les tarifs évoluent au fil du temps).
    On tolère le double, plus 50 € de marge pour les tout nouveaux clients :
    au-delà, c'est presque sûrement une inversion de colonnes ou une faute de frappe.
    """
    plafond = 2 * df["tenure"] * df["MonthlyCharges"] + 50
    return df["TotalCharges"] <= plafond


# Les règles de cohérence entre colonnes, avec le message affiché en cas d'erreur.
# Une seule définition, utilisée par Pandera (entraînement, import CSV) et par l'API.
ROW_CHECKS = {
    "MultipleLines incohérent avec PhoneService": phone_is_consistent,
    "Options internet incohérentes avec InternetService": internet_is_consistent,
    "TotalCharges trop élevé pour l'ancienneté et la facture": total_is_plausible,
}


def consistency_errors(df: pd.DataFrame) -> list[dict]:
    """Contrôle rapide des seules règles de cohérence, pour des données déjà typées.

    L'API l'utilise à la place de la validation Pandera complète : Pydantic a déjà
    vérifié chaque champ (types, bornes, modalités), et Pandera coûte environ 200 ms
    par appel, quand ce contrôle-ci prend moins d'une milliseconde.
    """
    errors = []
    for message, rule in ROW_CHECKS.items():
        for row in df.index[~rule(df)]:
            errors.append({"ligne": int(row), "colonne": None, "probleme": message, "valeur": None})
    return sorted(errors, key=lambda e: e["ligne"])


def _build_client_schema(with_target: bool) -> pa.DataFrameSchema:
    columns: dict[str, pa.Column] = {}

    for name, allowed in CATEGORIES.items():
        columns[name] = pa.Column(str, pa.Check.isin(allowed), nullable=False)

    for name, (low, high) in NUMERIC_BOUNDS.items():
        dtype = int if name in ("SeniorCitizen", "tenure") else float
        columns[name] = pa.Column(dtype, pa.Check.in_range(low, high), nullable=False, coerce=True)

    if with_target:
        columns["Churn"] = pa.Column(int, pa.Check.isin([0, 1]), nullable=False, coerce=True)

    return pa.DataFrameSchema(
        columns,
        checks=[pa.Check(rule, error=message) for message, rule in ROW_CHECKS.items()],
        # On ignore les colonnes en trop (un identifiant client, par exemple) au lieu de
        # les refuser : l'API et l'interface ne transmettent de toute façon au modèle
        # que les colonnes de MODEL_INPUT_COLUMNS.
        strict=False,
        name="client_avec_cible" if with_target else "client",
    )


# Un client à scorer (API, interface)
CLIENT_SCHEMA = _build_client_schema(with_target=False)
# Une ligne d'entraînement, avec la réponse connue (Churn = 0 ou 1)
TRAINING_SCHEMA = _build_client_schema(with_target=True)


def validate_clients(df: pd.DataFrame, with_target: bool = False) -> pd.DataFrame:
    """Valide un tableau de clients et renvoie la version typée.

    En cas de problème, Pandera lève une `SchemaErrors` qui liste TOUTES les erreurs
    d'un coup (lazy=True), avec le numéro de ligne : bien plus pratique pour corriger
    un fichier de 1 000 clients que de découvrir les erreurs une par une.
    """
    schema = TRAINING_SCHEMA if with_target else CLIENT_SCHEMA
    return schema.validate(df, lazy=True)


ROW_RULES = set(ROW_CHECKS)


def explain_check(check: str, column: str | None) -> str:
    """Traduit le nom technique d'un contrôle Pandera en phrase compréhensible."""
    if check in ROW_RULES:
        return check
    if check.startswith("isin") and column in CATEGORIES:
        return "valeur non autorisée (attendu : " + ", ".join(CATEGORIES[column]) + ")"
    if check.startswith("in_range") and column in NUMERIC_BOUNDS:
        low, high = NUMERIC_BOUNDS[column]
        return f"doit être compris entre {low:g} et {high:g}"
    if check.startswith("coerce_dtype"):
        return "nombre attendu"
    if check == "not_nullable":
        return "valeur manquante ou non numérique" if column in NUMERIC_BOUNDS else "valeur manquante"
    if check == "column_in_dataframe":
        return "colonne manquante"
    return check


def summarize_errors(error: pa.errors.SchemaErrors, max_errors: int = 50) -> list[dict]:
    """Transforme les erreurs Pandera en une liste lisible : une entrée par case fautive.

    Pandera signale une règle de cohérence (qui porte sur toute la ligne) une fois
    par colonne, soit vingt fois la même erreur ; et une case vide déclenche deux
    erreurs (« pas un nombre » puis « valeur manquante »). On regroupe tout cela
    pour n'afficher qu'une phrase par problème, du type :
        {"ligne": 12, "colonne": "tenure", "probleme": "doit être compris entre 0 et 120", "valeur": "-3"}
    La liste est tronquée à `max_errors` : inutile de renvoyer 10 000 erreurs si tout
    un fichier est mal formé.
    """
    cases = error.failure_cases
    summary, seen = [], set()
    for case in cases.itertuples(index=False):
        # Les règles de ligne n'ont pas de colonne précise : on les reconnaît à leur message
        is_row_rule = case.check in ROW_RULES
        column = None if is_row_rule else case.column
        row = None if pd.isna(case.index) else int(case.index)
        key = (row, column, case.check if is_row_rule else None)
        if key in seen:
            continue
        seen.add(key)
        summary.append({
            "ligne": row,
            "colonne": column,
            "probleme": explain_check(str(case.check), column),
            "valeur": None if is_row_rule or pd.isna(case.failure_case) else str(case.failure_case),
        })
        if len(summary) >= max_errors:
            break
    return sorted(summary, key=lambda e: (e["ligne"] is None, e["ligne"] or 0))
