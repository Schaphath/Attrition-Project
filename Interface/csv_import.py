"""Lecture prudente d'un fichier CSV importé par un conseiller, et export sûr des résultats.

Un fichier venu de l'extérieur est traité comme potentiellement faux ou piégé :
  - taille et nombre de lignes plafonnés ;
  - séparateur « , » ou « ; » détecté (Excel en français exporte avec « ; ») ;
  - virgule décimale acceptée (« 29,85 ») ;
  - chaque ligne est vérifiée avec le schéma partagé, et les erreurs sont
    renvoyées avec le numéro de ligne tel qu'on le voit dans Excel.

À l'export, les cellules qui commencent par = + - @ sont neutralisées : ouvert
dans Excel, un fichier piégé pourrait sinon exécuter une formule (« injection CSV »).
"""

# Packages
import io

import pandas as pd
import pandera.pandas as pa

from attrition.schema import MODEL_INPUT_COLUMNS, NUMERIC_BOUNDS, summarize_errors, validate_clients

MAX_FILE_BYTES = 5 * 1024 * 1024   # 5 Mo, soit environ 30 000 clients : largement assez
MAX_ROWS = 10_000
OPTIONAL_COLUMNS = ["customer_id"]
CUSTOMER_ID_PATTERN = r"^[A-Za-z0-9_-]{1,50}$"

class CsvError(Exception):
    def __init__(self, message: str, details: list[dict] | None = None):
        super().__init__(message)
        self.details = details or []

def read_clients_csv(content: bytes) -> pd.DataFrame:
    """Lit et valide un fichier de clients. Lève CsvError avec un message clair en cas de problème."""
    if len(content) > MAX_FILE_BYTES:
        raise CsvError("Le fichier dépasse 5 Mo. Découpez-le en plusieurs fichiers.")

    text = _decode(content)
    first_line = text.split("\n", 1)[0]
    separator = ";" if first_line.count(";") > first_line.count(",") else ","

    try:
        # dtype=str : on lit tout en texte, puis on convertit nous-mêmes, colonne par colonne
        df = pd.read_csv(io.StringIO(text), sep=separator, dtype=str, keep_default_na=False, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise CsvError("Le fichier n'est pas un CSV lisible.") from error

    if df.empty:
        raise CsvError("Le fichier ne contient aucun client.")
    if len(df) > MAX_ROWS:
        raise CsvError(f"Le fichier contient plus de {MAX_ROWS} clients. Découpez-le en plusieurs fichiers.")

    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in MODEL_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise CsvError(f"Colonnes manquantes : {', '.join(missing)}. Téléchargez le modèle de fichier.")

    # Seules les colonnes attendues sont gardées : une colonne en plus (nom, email…) n'est jamais conservée
    keep = MODEL_INPUT_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df.columns]
    df = df[keep].apply(lambda col: col.str.strip())

    for column in NUMERIC_BOUNDS:
        # « 29,85 » devient 29.85 ; une case vide ou du texte devient NaN, signalé ensuite par le schéma
        df[column] = pd.to_numeric(df[column].str.replace(",", ".", regex=False), errors="coerce")

    # Même règle qu'au nettoyage des données d'entraînement : un client arrivé ce mois-ci
    # (ancienneté 0) n'a encore rien payé, une case TotalCharges vide vaut donc 0.
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0

    errors = []
    if "customer_id" in df.columns:
        bad_ids = df["customer_id"].ne("") & ~df["customer_id"].str.fullmatch(CUSTOMER_ID_PATTERN)
        errors += [
            {"ligne": int(i), "colonne": "customer_id",
             "probleme": "lettres, chiffres, - et _ uniquement (50 caractères max)", "valeur": None}
            for i in df.index[bad_ids]
        ]

    try:
        validated = validate_clients(df.astype({"SeniorCitizen": "Int64", "tenure": "Int64"}, errors="ignore"))
    except pa.errors.SchemaErrors as error:
        errors += summarize_errors(error)
        validated = None
    except (TypeError, ValueError):
        errors.append({"ligne": None, "colonne": None, "probleme": "valeurs numériques illisibles", "valeur": None})
        validated = None

    if errors:
        for e in errors:
            # Ligne 1 = en-tête dans Excel : la première ligne de données est la ligne 2
            if e["ligne"] is not None:
                e["ligne"] += 2
        raise CsvError(f"{len(errors)} problème(s) détecté(s) dans le fichier.", errors[:50])

    validated = validated.astype({"SeniorCitizen": int, "tenure": int})
    if "customer_id" in validated.columns:
        validated["customer_id"] = validated["customer_id"].replace("", None)
    return validated.reset_index(drop=True)

def _decode(content: bytes) -> str:
    # utf-8-sig retire le « BOM » qu'Excel ajoute au début des fichiers UTF-8
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CsvError("Encodage du fichier non reconnu (UTF-8 attendu).")

def neutralize_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Préfixe d'une apostrophe les textes qui commencent par = + - @ (protection Excel)."""
    safe = df.copy()
    for column in safe.select_dtypes(include="object").columns:
        safe[column] = safe[column].map(
            lambda v: f"'{v}" if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v
        )
    return safe

def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export compatible Excel français : séparateur « ; », virgule décimale, UTF-8 avec BOM."""
    return neutralize_formulas(df).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")

def template_csv() -> bytes:
    """Modèle de fichier à remplir, avec deux clients d'exemple."""
    rows = [
        {"customer_id": "CLI-0001", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
         "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
         "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
         "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
         "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85},
        {"customer_id": "CLI-0002", "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
         "tenure": 34, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
         "OnlineSecurity": "Yes", "OnlineBackup": "No", "DeviceProtection": "Yes", "TechSupport": "No",
         "StreamingTV": "No", "StreamingMovies": "No", "Contract": "One year", "PaperlessBilling": "No",
         "PaymentMethod": "Mailed check", "MonthlyCharges": 56.95, "TotalCharges": 1889.5},
    ]
    return to_csv_bytes(pd.DataFrame(rows)[["customer_id", *MODEL_INPUT_COLUMNS]])
