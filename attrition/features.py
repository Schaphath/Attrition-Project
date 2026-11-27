"""Préparation des données : du fichier brut aux variables que le modèle comprend.

Deux étapes bien séparées :

1. `clean_raw_data` : nettoyage ponctuel du fichier d'origine (valeurs vides,
   cible en 0/1). Elle ne sert qu'avant l'entraînement.

2. `FeatureEngineer` + `build_preprocessor` : les transformations qui doivent être
   rejouées à l'identique sur chaque nouveau client. Elles sont donc rangées DANS
   le pipeline scikit-learn sauvegardé avec le modèle. L'API reçoit un client tel
   qu'on le décrirait au téléphone (« contrat mensuel, fibre optique… ») et le
   pipeline se charge du reste : impossible d'oublier une étape ou de la faire
   différemment de l'entraînement.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from attrition.config import ID_COLUMN, TARGET
from attrition.schema import CATEGORIES, INTERNET_OPTIONS, MODEL_INPUT_COLUMNS

# Variables écartées du modèle (décisions justifiées dans le notebook) :
#   - gender : aucun lien avec le départ (IV = 0,000) et l'utiliser exposerait à une
#     discrimination. On la garde dans les données uniquement pour vérifier que le
#     modèle traite hommes et femmes de la même façon.
#   - PhoneService : information déjà contenue dans MultipleLines (« No phone service »).
EXCLUDED_FROM_MODEL = ["gender", "PhoneService"]

# Variables créées par FeatureEngineer (retenues après l'analyse exploratoire)
ENGINEERED_NUMERIC = ["n_services"]
ENGINEERED_BINARY = ["auto_payment"]


def clean_raw_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Nettoie le fichier Telco d'origine.

    - `TotalCharges` est lu comme du texte à cause de 11 cases contenant un espace.
      Ce sont toutes des clients arrivés ce mois-ci (ancienneté = 0) : ils n'ont
      encore rien payé, donc leur total vaut 0. Ce n'est pas une donnée manquante
      au hasard, c'est une information.
    - La cible passe de « Yes / No » à 1 / 0.
    - On garde l'identifiant client, utile pour retrouver une ligne, mais il ne
      sera jamais donné au modèle.
    """
    df = raw.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    new_clients = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[new_clients, "TotalCharges"] = 0.0

    # S'il reste des vides ailleurs, c'est une vraie anomalie : on préfère s'arrêter
    # plutôt que d'inventer une valeur sans le dire.
    if df["TotalCharges"].isna().any():
        n = int(df["TotalCharges"].isna().sum())
        raise ValueError(f"{n} valeur(s) de TotalCharges manquante(s) pour des clients anciens.")

    if df[TARGET].dtype == object:
        df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

    columns = [ID_COLUMN, *MODEL_INPUT_COLUMNS, TARGET] if ID_COLUMN in df else [*MODEL_INPUT_COLUMNS, TARGET]
    return df[columns]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Ajoute quelques variables « métier » et retire celles qu'on ne veut pas utiliser.

    Aucune de ces transformations n'apprend quoi que ce soit des données : elles se
    calculent client par client. Il n'y a donc aucun risque de fuite d'information
    entre le jeu d'entraînement et le jeu de test.

    Variables ajoutées :
      - n_services : nombre d'options souscrites parmi les six options internet.
        Le lien avec le départ n'est pas linéaire : un client internet avec une
        seule option part beaucoup (46 %), un client avec les six presque jamais (5 %).
      - auto_payment : 1 si le paiement est automatique (prélèvement ou carte).
        Les clients qui paient à la main décident chaque mois de rester ou non.

    Deux autres idées ont été testées dans le notebook puis abandonnées, faute de
    signal : la dépense moyenne par mois (doublon de MonthlyCharges) et l'écart
    entre facture actuelle et facture moyenne (aucune différence entre partants et fidèles).
    """

    def fit(self, X: pd.DataFrame, y=None):
        # Rien à apprendre : la méthode existe pour respecter l'interface scikit-learn
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["n_services"] = (df[INTERNET_OPTIONS] == "Yes").sum(axis=1)
        df["auto_payment"] = df["PaymentMethod"].str.contains("automatic", regex=False).astype(int)
        return df.drop(columns=EXCLUDED_FROM_MODEL, errors="ignore")

    def get_feature_names_out(self, input_features=None):
        kept = [c for c in MODEL_INPUT_COLUMNS if c not in EXCLUDED_FROM_MODEL]
        return np.array(kept + ENGINEERED_NUMERIC + ENGINEERED_BINARY, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Encode les variables qualitatives et met les quantitatives à la même échelle.

    - OneHotEncoder : une colonne 0/1 par modalité. Les catégories sont fixées à
      l'avance (celles du schéma) : si un jour une modalité inconnue arrive malgré
      la validation, elle est ignorée au lieu de faire planter la prédiction.
      `drop="if_binary"` évite les doublons du type « Partner_No / Partner_Yes ».
    - StandardScaler : indispensable pour la régression logistique, sans effet
      sur les modèles à base d'arbres. On le garde pour pouvoir comparer tous les
      modèles avec exactement la même préparation.
    """
    categorical = [c for c in CATEGORIES if c not in EXCLUDED_FROM_MODEL]
    numeric = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", *ENGINEERED_NUMERIC]
    passthrough = ENGINEERED_BINARY

    encoder = OneHotEncoder(
        categories=[CATEGORIES[c] for c in categorical],
        drop="if_binary",
        handle_unknown="ignore",
        sparse_output=False,
    )

    preprocessor = ColumnTransformer(
        [
            ("categories", encoder, categorical),
            ("numeric", StandardScaler(), numeric),
            ("binary", "passthrough", passthrough),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    # Sortie en DataFrame : les noms de colonnes restent lisibles jusque dans SHAP
    return preprocessor.set_output(transform="pandas")
