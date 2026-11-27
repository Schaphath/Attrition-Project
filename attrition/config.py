"""Chemins et constantes communes à tout le projet.

Rien de secret ici : les mots de passe et les clés vivent uniquement dans le fichier
.env, lu par les services au démarrage. Ce fichier-ci peut être lu par tout le monde.
"""

from pathlib import Path

# Racine du projet, quel que soit l'endroit d'où l'on lance un script
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "Data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco-Customer-Churn.csv"
# Fichier produit par le notebook d'analyse exploratoire : c'est lui qui sert à l'entraînement
CLEAN_DATA_PATH = DATA_DIR / "process" / "churn_clean.csv"

MODELS_DIR = BASE_DIR / "Save_models"
FIGURES_DIR = BASE_DIR / "Image_models"

# Noms de fichiers fixes : l'API, les Dockerfiles et la CI n'ont rien à changer
# quand un autre algorithme gagne la compétition.
MODEL_FILENAME = "attrition_pipeline.joblib"
MODEL_CARD_FILENAME = "attrition_pipeline.json"
EXPLAINER_FILENAME = "attrition_explainer.joblib"

# Le découpage train/test doit être le même dans train.py et dans les tests,
# sinon les tests évalueraient le modèle sur des clients qu'il a déjà vus.
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Colonne cible et identifiant client
TARGET = "Churn"
ID_COLUMN = "customerID"

# Niveau minimal qu'un modèle doit atteindre sur le jeu de test pour être publié.
# train.py prévient dès l'entraînement, et les tests de la CI bloquent la publication
# d'un modèle qui passe en dessous. Les valeurs laissent une marge raisonnable sous
# les performances actuelles (voir la fiche du modèle) : on veut arrêter une vraie
# dégradation, pas une variation de quelques millièmes.
QUALITY_GATES = {
    "roc_auc": 0.82,           # capacité à classer un partant au-dessus d'un fidèle
    "average_precision": 0.60, # AUC-PR : adaptée aux classes déséquilibrées (26 % de partants)
    "recall": 0.60,            # part des vrais partants qu'on contacte
    "brier": 0.16,             # qualité des probabilités (plus bas = mieux)
}
