"""Duel champion / challenger sur les retours terrain.

1. Les clients dont l'issue (parti / resté) a été saisie forment de nouvelles données étiquetées.
2. Évaluation commune, jamais vue par le champion : test d'origine + 30 % des retours.
3. Le challenger s'entraîne sur le reste, puis les deux sont évalués sur les mêmes clients.
4. Promotion seulement si seuils de qualité, équité et gain d'AUC-PR sont respectés.

Promu, le challenger remplace models/ (l'ancien est archivé) et prend l'alias MLflow « champion ».
Il faut ensuite `dvc commit && dvc push` pour versionner ce nouveau modèle sur DagsHub.
"""

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from attrition import business
from attrition.config import CLEAN_DATA_PATH, DB_COLUMNS, MODELS_DIR, QUALITY_GATES, RANDOM_STATE, TARGET, TEST_SIZE
from attrition.schema import MODEL_INPUT_COLUMNS, validate_clients
from training import tracking
from training.artifacts import load_verified, promote
from training.evaluation import classification_metrics, failed_gates, fairness_report
from training.train import load_training_data, train_model

MIN_AUC_PR_IMPROVEMENT = 0.005  # en dessous, l'écart peut n'être que du bruit
MAX_GAIN_LOSS = 0.02            # perte de gain de campagne tolérée
MAX_GENDER_RECALL_GAP = 0.10    # même règle que tests/test_model.py
FEEDBACK_EVAL_SHARE = 0.3


def load_feedback(connect) -> pd.DataFrame:
    """Clients à l'issue connue, au format d'entraînement (dernière évaluation par client)."""
    query = f"""
        SELECT DISTINCT ON (COALESCE(customer_id, id::text)) {", ".join(DB_COLUMNS.values())}, outcome
        FROM predictions
        WHERE outcome IN ('parti', 'resté')
        ORDER BY COALESCE(customer_id, id::text), outcome_at DESC
    """  # noqa: S608 - uniquement des noms de colonnes fixes
    with connect() as conn, conn.cursor() as cur:
        cur.execute(query)
        df = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    if df.empty:
        return pd.DataFrame(columns=MODEL_INPUT_COLUMNS + [TARGET])

    df = df.rename(columns={db: name for name, db in DB_COLUMNS.items()})
    df[TARGET] = (df.pop("outcome") == "parti").astype(int)
    df = df.astype({"MonthlyCharges": float, "TotalCharges": float, "SeniorCitizen": int, "tenure": int})
    return validate_clients(df[MODEL_INPUT_COLUMNS + [TARGET]], with_target=True)


def build_datasets(base: pd.DataFrame, feedback: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """(entraînement du challenger, évaluation commune, nb de retours à l'entraînement).

    Le test d'origine est reconstitué avec la graine de train.py. Avec trop peu de retours
    ou une seule classe, tous vont à l'entraînement.
    """
    base = base[MODEL_INPUT_COLUMNS + [TARGET]]
    base_train, base_test = train_test_split(
        base, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=base[TARGET])
    fb_train, fb_eval = feedback, feedback.iloc[0:0]
    counts = feedback[TARGET].value_counts()
    if len(feedback) >= 20 and len(counts) == 2 and counts.min() >= 5:
        fb_train, fb_eval = train_test_split(
            feedback, test_size=FEEDBACK_EVAL_SHARE, random_state=RANDOM_STATE, stratify=feedback[TARGET])
    return (pd.concat([base_train, fb_train], ignore_index=True),
            pd.concat([base_test, fb_eval], ignore_index=True), len(fb_train))


def evaluate(model, evaluation: pd.DataFrame, params: business.CampaignParams) -> dict:
    X, y = evaluation[MODEL_INPUT_COLUMNS], evaluation[TARGET].astype(int).to_numpy()
    proba, pred = model.predict_proba(X)[:, 1], model.predict(X)
    metrics = classification_metrics(y, proba, pred)
    return {
        **{k: float(metrics[k]) for k in ("average_precision", "roc_auc", "recall", "brier")},
        "gain": float(business.realized_profit(y, pred, X["MonthlyCharges"], params)),
        "gender_recall_gap": fairness_report(X, y, pred)["gender"]["ecart_recall"],
    }


def decide(champion: dict, challenger: dict) -> tuple[bool, list[str]]:
    """Règles de promotion. Renvoie (promu ?, raisons lisibles)."""
    reasons = [f"Seuil de qualité non atteint : {m} = {challenger[m]:.3f} (exigé : {QUALITY_GATES[m]})."
               for m in failed_gates(challenger)]
    ok = not reasons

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


def run_retrain(connect, trigger: str = "manuel", n_trials: int = 20,
                models_dir: Path = MODELS_DIR, use_mlflow: bool = True) -> dict:
    params = business.CampaignParams()
    feedback = load_feedback(connect)
    train_df, eval_df, n_feedback_train = build_datasets(load_training_data(), feedback)
    print(f"Retours terrain : {len(feedback)} | entraînement : {len(train_df)} | évaluation : {len(eval_df)}")

    champion_model, champion_card = load_verified(models_dir)
    champion = evaluate(champion_model, eval_df, params)

    with tempfile.TemporaryDirectory() as tmp:
        outputs = train_model(train_df, n_trials=n_trials, params=params, output_dir=Path(tmp), test_df=eval_df)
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
            "challenger": {"model": outputs["card"]["model"], **{k: round(v, 4) for k, v in challenger.items()}},
        }
        if promoted:
            result["archive"] = str(promote(Path(tmp), models_dir))

    if use_mlflow:
        try:
            result["mlflow_version"] = tracking.log_run(
                outputs, CLEAN_DATA_PATH, train_df, alias="champion" if promoted else "challenger",
                tags={"trigger": trigger}, extra_datasets={"feedback": feedback})
        except Exception as error:  # le suivi ne doit jamais annuler la décision
            print(f"/!\\ MLflow indisponible : {type(error).__name__}")

    for figure in outputs["figures"].values():
        figure.clf()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
