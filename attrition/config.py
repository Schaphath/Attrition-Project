"""Chemins et constantes partagés. Les secrets restent dans .env.

Les paramètres d'entraînement sont lus par DVC (section `params` de dvc.yaml) :
les modifier relance l'étape `train` au prochain `dvc repro`.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# Données : data/raw suivi par DVC, data/processed produit par l'étape `prepare`
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco-Customer-Churn.csv"
CLEAN_DATA_PATH = DATA_DIR / "processed" / "churn_clean.csv"

# Sorties de l'étape `train`, suivies par DVC
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
MODEL_FILENAME = "attrition_pipeline.joblib"
MODEL_CARD_FILENAME = "attrition_pipeline.json"
EXPLAINER_FILENAME = "attrition_explainer.joblib"

TARGET = "Churn"
ID_COLUMN = "customerID"

# Paramètres d'entraînement (suivis par DVC)
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
N_TRIALS = 40

# Seuils minimaux sur le jeu de test : sous ces valeurs, la CI bloque la publication
QUALITY_GATES = {
    "roc_auc": 0.82,
    "average_precision": 0.60,
    "recall": 0.60,
    "brier": 0.16  # plus bas = mieux
}
# Écart de recall hommes / femmes toléré : le genre est exclu du modèle, un écart signalerait
# une discrimination indirecte. Bloque la publication (tests) et la promotion d'un challenger.
MAX_GENDER_RECALL_GAP = 0.10

# Registre MLflow (DagsHub via MLFLOW_TRACKING_URI dans .env)
MLFLOW_EXPERIMENT = "attrition"
MLFLOW_MODEL_NAME = "attrition"

# Nom de chaque variable du modèle -> colonne de la table `predictions`
DB_COLUMNS = {
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
}
