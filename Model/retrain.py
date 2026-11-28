"""Réentraînement « champion / challenger ».

Le modèle en production (le champion) n'est remplacé que si un nouveau modèle
(le challenger) fait mieux, sur les mêmes clients, selon des règles écrites à l'avance.

Le déroulé :
  1. on récupère les clients dont les conseillers ont saisi l'issue (parti / resté) :
     ce sont de nouvelles données étiquetées, issues de la vraie vie ;
  2. on construit un jeu d'évaluation que le champion n'a JAMAIS vu : le jeu de test
     d'origine + 30 % des retours terrain ;
  3. le challenger est entraîné sur tout le reste (entraînement d'origine + 70 % des retours) ;
  4. les deux modèles sont évalués sur ce même jeu d'évaluation ;
  5. le challenger est promu seulement s'il respecte les seuils de qualité, reste équitable
     et améliore vraiment l'AUC-PR sans dégrader le gain de la campagne.

Promu, il remplace les fichiers de Save_models/ (l'ancien champion est archivé) et reçoit
l'alias « champion » dans MLflow. La mise en production passe ensuite par la CI : les
tests sont rejoués avant de publier une nouvelle image de l'API.
"""

import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from train import load_training_data, log_to_mlflow, train_model

from attrition import business
from attrition.config import (
    CLEAN_DATA_PATH,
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

# Le challenger doit gagner au moins 0,5 point d'AUC-PR : en dessous, l'écart peut
# n'être que du hasard, et changer de modèle a toujours un coût (vérifications, déploiement).
MIN_AUC_PR_IMPROVEMENT = 0.005
# Et il ne doit pas faire perdre plus de 2 % du gain de la campagne
MAX_GAIN_LOSS = 0.02
# Écart de recall toléré entre hommes et femmes (même règle que les tests du modèle)
MAX_GENDER_RECALL_GAP = 0.10
# Part des retours terrain gardée pour l'évaluation
FEEDBACK_EVAL_SHARE = 0.3

# Colonnes de la table predictions -> noms utilisés par le modèle
DB_COLUMNS = {
    "gender": "gender", "senior_citizen": "SeniorCitizen", "partner": "Partner", "dependents": "Dependents",
    "tenure": "tenure", "phone_service": "PhoneService", "multiple_lines": "MultipleLines",
    "internet_service": "InternetService", "online_security": "OnlineSecurity", "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection", "tech_support": "TechSupport", "streaming_tv": "StreamingTV",
    "streaming_movies": "StreamingMovies", "contract": "Contract", "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod", "monthly_charges": "MonthlyCharges", "total_charges": "TotalCharges",
}


# ==========================================================================
#  Données
# ==========================================================================
def load_feedback(connect) -> pd.DataFrame:
    """Clients dont l'issue est connue, au format des données d'entraînement.

    Un client évalué plusieurs fois ne compte qu'une fois : on garde sa dernière
    évaluation (son profil le plus récent). `connect` est une fonction qui ouvre une
    connexion psycopg (utilisateur en lecture seule).
    """
    columns = ", ".join(DB_COLUMNS)
    # Texte SQL composé uniquement de noms de colonnes fixes
    query = f"""
        SELECT DISTINCT ON (COALESCE(customer_id, id::text)) {columns}, outcome
        FROM predictions
        WHERE outcome IN ('parti', 'resté')
        ORDER BY COALESCE(customer_id, id::text), outcome_at DESC
    """  # noqa: S608
    with connect() as conn, conn.cursor() as cur:
        cur.execute(query)
        df = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    if df.empty:
        return pd.DataFrame(columns=MODEL_INPUT_COLUMNS + [TARGET])
    df = df.rename(columns=DB_COLUMNS)
    df[TARGET] = (df.pop("outcome") == "parti").astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    df["TotalCharges"] = df["TotalCharges"].astype(float)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = df["tenure"].astype(int)
    return validate_clients(df[MODEL_INPUT_COLUMNS + [TARGET]], with_target=True)


def build_datasets(base: pd.DataFrame, feedback: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Construit (entraînement du challenger, évaluation commune, nb de retours en entraînement).

    Le jeu de test d'origine est reconstitué avec la même graine que train.py : le
    champion ne l'a jamais vu. Les retours terrain sont coupés en 70 / 30 ; s'il y en a
    trop peu, ou d'une seule classe, ils vont tous à l'entraînement.
    """
    base = base[MODEL_INPUT_COLUMNS + [TARGET]]
    base_train, base_test = train_test_split(
        base, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=base[TARGET]
    )
    fb_train, fb_eval = feedback, feedback.iloc[0:0]
    counts = feedback[TARGET].value_counts()
    if len(feedback) >= 20 and len(counts) == 2 and counts.min() >= 5:
        fb_train, fb_eval = train_test_split(
            feedback, test_size=FEEDBACK_EVAL_SHARE, random_state=RANDOM_STATE, stratify=feedback[TARGET]
        )
    train = pd.concat([base_train, fb_train], ignore_index=True)
    evaluation = pd.concat([base_test, fb_eval], ignore_index=True)
    return train, evaluation, len(fb_train)


# ==========================================================================
#  Évaluation et décision
# ==========================================================================
def evaluate(model, evaluation: pd.DataFrame, params: business.CampaignParams) -> dict:
    X, y = evaluation[MODEL_INPUT_COLUMNS], evaluation[TARGET].astype(int).to_numpy()
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    recalls = [
        recall_score(y[mask], pred[mask], zero_division=0)
        for mask in ((X["gender"] == g).to_numpy() for g in ("Female", "Male"))
    ]
    return {
        "average_precision": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "recall": float(recall_score(y, pred)),
        "brier": float(brier_score_loss(y, proba)),
        "gain": float(business.realized_profit(y, pred, X["MonthlyCharges"], params)),
        "gender_recall_gap": float(abs(recalls[0] - recalls[1])),
    }


def decide(champion: dict, challenger: dict) -> tuple[bool, list[str]]:
    """Applique les règles de promotion. Renvoie (promu ?, raisons lisibles)."""
    reasons, ok = [], True

    for metric, minimum in QUALITY_GATES.items():
        if metric not in challenger:
            continue
        failed = challenger[metric] > minimum if metric == "brier" else challenger[metric] < minimum
        if failed:
            ok = False
            reasons.append(f"Seuil de qualité non atteint : {metric} = {challenger[metric]:.3f} (exigé : {minimum}).")

    if challenger["gender_recall_gap"] > MAX_GENDER_RECALL_GAP:
        ok = False
        reasons.append(f"Écart de recall hommes / femmes trop grand : {challenger['gender_recall_gap']:.3f}.")

    gain_pr = challenger["average_precision"] - champion["average_precision"]
    if gain_pr < MIN_AUC_PR_IMPROVEMENT:
        ok = False
        reasons.append(f"Amélioration de l'AUC-PR insuffisante : {gain_pr:+.4f} (au moins +{MIN_AUC_PR_IMPROVEMENT}).")
    else:
        reasons.append(f"AUC-PR améliorée de {gain_pr:+.4f}.")

    if champion["gain"] > 0 and challenger["gain"] < champion["gain"] * (1 - MAX_GAIN_LOSS):
        ok = False
        reasons.append(f"Gain de campagne en baisse : {challenger['gain']:,.0f} € contre {champion['gain']:,.0f} €.")

    if ok:
        reasons.append("Toutes les règles sont respectées : le challenger devient champion.")
    return ok, reasons


# ==========================================================================
#  Orchestration
# ==========================================================================
def load_champion(models_dir: Path):
    """Charge le champion après avoir vérifié son empreinte (même contrôle que l'API)."""
    card = json.loads((models_dir / MODEL_CARD_FILENAME).read_text(encoding="utf-8"))
    path = models_dir / MODEL_FILENAME
    expected = card.get("artifacts_sha256", {}).get(MODEL_FILENAME)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError("L'empreinte du champion ne correspond pas à sa fiche : réentraînement annulé.")
    return joblib.load(path), card


ARTIFACTS = (MODEL_FILENAME, EXPLAINER_FILENAME, MODEL_CARD_FILENAME)  # la fiche toujours en dernier


def promote(candidate_dir: Path, models_dir: Path) -> Path:
    """Archive le champion actuel puis installe le challenger, en « tout ou rien ».

    Le modèle, l'explicateur et la fiche vont ensemble : un modèle neuf avec l'ancienne
    fiche serait refusé par l'API (empreintes différentes). On procède donc en deux temps :
      1. les trois fichiers sont d'abord copiés à côté, sous un nom provisoire ;
      2. ils remplacent ensuite les anciens (os.replace est instantané pour chaque fichier).
    Si quoi que ce soit échoue, l'ancien champion est remis en place depuis l'archive.

    shutil.copyfile copie le contenu sans les dates du fichier : sur un dossier Windows
    monté dans Docker, recopier les dates est interdit et faisait échouer la copie.
    """
    archive = models_dir / "archive" / datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    archive.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        if (models_dir / name).exists():
            shutil.copyfile(models_dir / name, archive / name)

    staged = {name: models_dir / f".{name}.nouveau" for name in ARTIFACTS}
    try:
        for name, tmp in staged.items():
            shutil.copyfile(candidate_dir / name, tmp)
        for name, tmp in staged.items():
            os.replace(tmp, models_dir / name)
    except OSError:
        for name in ARTIFACTS:
            if (archive / name).exists():
                shutil.copyfile(archive / name, models_dir / name)
        raise
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)
    return archive


def run_retrain(connect, trigger: str = "manuel", n_trials: int = 20, models_dir: Path = MODELS_DIR,
                use_mlflow: bool = True) -> dict:
    params = business.CampaignParams()
    base = load_training_data(CLEAN_DATA_PATH)
    feedback = load_feedback(connect)
    train_df, eval_df, n_feedback_train = build_datasets(base, feedback)
    print(f"Retours terrain disponibles : {len(feedback)} | entraînement : {len(train_df)} | "
          f"évaluation commune : {len(eval_df)}")

    champion_model, champion_card = load_champion(models_dir)
    champion = evaluate(champion_model, eval_df, params)

    with tempfile.TemporaryDirectory() as tmp:
        candidate_dir = Path(tmp)
        outputs = train_model(train_df, n_trials=n_trials, params=params, save=True,
                              output_dir=candidate_dir, test_df=eval_df)
        challenger = evaluate(outputs["model"], eval_df, params)
        promoted, reasons = decide(champion, challenger)

        result = {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "trigger": trigger,
            "promoted": promoted,
            "reasons": reasons,
            "n_train": len(train_df),
            "n_feedback_train": n_feedback_train,
            "n_feedback_total": len(feedback),
            "n_eval": len(eval_df),
            "champion": {"model": champion_card.get("model"), "trained_at": champion_card.get("trained_at"),
                         **{k: round(v, 4) for k, v in champion.items()}},
            "challenger": {"model": outputs["metadata"]["model"], **{k: round(v, 4) for k, v in challenger.items()}},
        }
        if promoted:
            result["archive"] = str(promote(candidate_dir, models_dir))

    if use_mlflow:
        try:
            tags = {"trigger": trigger, "role": "champion" if promoted else "challenger"}
            result["mlflow_version"] = log_to_mlflow(outputs, CLEAN_DATA_PATH, train_df, extra_tags=tags,
                                                     alias="champion" if promoted else "challenger")
        except Exception as error:  # le suivi ne doit jamais faire échouer la décision
            print(f"/!\\ MLflow indisponible : {type(error).__name__}")

    # Les figures ne servent qu'à MLflow : on libère la mémoire tout de suite
    for figure in outputs["figures"].values():
        figure.clf()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
