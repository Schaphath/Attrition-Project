"""Étape DVC `train` : sélection, réglage, calibration, seuil, évaluation, sauvegarde du gagnant.

Le jeu de test n'intervient qu'à l'évaluation : choisir le modèle ou le seuil dessus
rendrait les scores annoncés trop optimistes.

    python -m training.train              # via « dvc repro » de préférence
    python -m training.train --trials 5   # essai rapide
    python -m training.train --no-mlflow
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, classification_report, confusion_matrix
from sklearn.model_selection import FixedThresholdClassifier, StratifiedKFold, learning_curve, train_test_split

from attrition import business
from attrition.config import (
    CLEAN_DATA_PATH,
    CV_FOLDS,
    FIGURES_DIR,
    MAX_GENDER_RECALL_GAP,
    MODELS_DIR,
    N_TRIALS,
    QUALITY_GATES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from attrition.features import ENGINEERED_BINARY, ENGINEERED_NUMERIC, EXCLUDED_FROM_MODEL
from attrition.schema import MODEL_INPUT_COLUMNS, validate_clients
from training import tracking
from training.artifacts import save_artifacts
from training.evaluation import classification_metrics, failed_gates, fairness_report
from training.figures import evaluation_figures, shap_figures
from training.selection import build_candidates, compare_models, select_calibration, tune_model


def load_training_data(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    return validate_clients(pd.read_csv(path), with_target=True)


def train_model(df: pd.DataFrame, n_trials: int = N_TRIALS, params: business.CampaignParams | None = None,
                output_dir: Path | None = MODELS_DIR, test_df: pd.DataFrame | None = None) -> dict:
    """Entraîne et évalue. Sans `test_df`, découpe `df` en 80/20 ; avec, `df` sert entièrement
    à l'entraînement (cas du réentraînement, pour juger champion et challenger sur les mêmes clients).
    `output_dir=None` : rien n'est écrit sur disque.
    """
    params = params or business.CampaignParams()
    X, y = df[MODEL_INPUT_COLUMNS], df[TARGET].astype(int)
    if test_df is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    else:
        X_train, y_train = X, y
        X_test, y_test = test_df[MODEL_INPUT_COLUMNS], test_df[TARGET].astype(int)
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()
    print(f"Entraînement : {len(X_train)} clients | test : {len(X_test)} | partants : {y_train.mean():.1%}\n")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print("1) Comparaison des algorithmes")
    cv_results = compare_models(build_candidates(), X_train, y_train, cv)
    model_name = cv_results.loc[0, "Model"]

    print(f"\n2) Réglage de {model_name} ({n_trials} essais)")
    tuned, best_params = tune_model(model_name, X_train, y_train, cv, n_trials, cv_results.loc[0, "AUC_PR"])
    base_pipeline = tuned or build_candidates()[model_name]

    print("\n3) Calibration")
    calibration, calibrated, oof_proba, calib_scores = select_calibration(base_pipeline, X_train, y_train, cv)

    # Seuil choisi sur les prédictions hors échantillon de l'entraînement
    threshold, _ = business.best_profit_threshold(y_train, oof_proba, X_train["MonthlyCharges"], params)
    print(f"\n4) Seuil de gain maximal : {threshold:.2f}")

    # FixedThresholdClassifier : predict applique le seuil, predict_proba reste disponible pour l'API
    model = FixedThresholdClassifier(calibrated, threshold=threshold, response_method="predict_proba")
    model.fit(X_train, y_train)
    explainer_pipeline = clone(base_pipeline).fit(X_train, y_train)  # non calibré : SHAP et mesure de la calibration

    print(f"\n5) Évaluation sur le test - {model_name}")
    pred, proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    proba_raw = explainer_pipeline.predict_proba(X_test)[:, 1]
    monthly = X_test["MonthlyCharges"]
    metrics = classification_metrics(y_test, proba, pred)
    metrics["brier_avant_calibration"] = brier_score_loss(y_test, proba_raw)
    profit_model = business.realized_profit(y_test, pred, monthly, params)
    profit_everyone = business.realized_profit(y_test, np.ones_like(y_test), monthly, params)
    business_metrics = {
        "gain_campagne_modele": round(profit_model, 2),
        "gain_contacter_tout_le_monde": round(profit_everyone, 2),
        "gain_regle_individuelle": round(business.realized_profit(
            y_test, business.should_contact(proba, monthly, params), monthly, params), 2),
        "gain_par_client_test": round(profit_model / len(y_test), 2),
    }
    report = classification_report(y_test, pred, target_names=["Reste", "Part"], digits=3)
    print(report + "\n".join(f"  {k:<24} {v:.4f}" for k, v in metrics.items()))
    fairness = fairness_report(X_test, y_test, pred)
    failed = failed_gates(metrics)
    if fairness["gender"]["ecart_recall"] > MAX_GENDER_RECALL_GAP:
        failed.append("ecart_recall_genre")
    if failed:
        print(f"/!\\ Seuils de qualité non atteints : {failed}")

    sizes, train_scores, val_scores = learning_curve(
        clone(base_pipeline), X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 8))
    figures = evaluation_figures({
        "model_name": model_name, "cv_results": cv_results, "y_test": y_test, "proba_final": proba,
        "proba_raw": proba_raw, "calibration": calibration, "threshold": threshold,
        "profit_curve": business.profit_curve(y_test, proba, monthly, params), "profit_everyone": profit_everyone,
        "confusion": confusion_matrix(y_test, pred), "fairness": fairness,
        "learning_curve": (sizes, train_scores.mean(axis=1), val_scores.mean(axis=1)),
    })
    shap_figs, shap_top = shap_figures(explainer_pipeline, X_train, X_test)
    figures.update(shap_figs)

    card = {
        "model": model_name,
        "hyperparameters": best_params,
        "calibration": calibration,
        "decision_threshold": round(threshold, 4),
        "campaign_params": params.to_dict(),
        "input_columns": MODEL_INPUT_COLUMNS,
        "engineered_features": ENGINEERED_NUMERIC + ENGINEERED_BINARY,
        "excluded_from_model": EXCLUDED_FROM_MODEL,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "test_metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "business_metrics": business_metrics,
        "quality_gates": QUALITY_GATES,
        "quality_gates_passed": not failed,
        "cv_comparison": cv_results.round(4).to_dict(orient="records"),
        "calibration_cv": {m: {k: round(float(v), 4) for k, v in s.items()} for m, s in calib_scores.items()},
        "fairness": fairness,
        "shap_top_features": shap_top,
    }
    if output_dir is not None:
        save_artifacts(model, explainer_pipeline, X_train, card, Path(output_dir))
    return {"model": model, "card": card, "cv_results": cv_results, "figures": figures, "X_test": X_test}


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne le modèle d'attrition.")
    parser.add_argument("--trials", type=int, default=N_TRIALS, help=f"Essais Optuna (défaut : {N_TRIALS})")
    parser.add_argument("--no-mlflow", action="store_true", help="Ne pas tracer le run dans MLflow")
    args = parser.parse_args()

    data = load_training_data()
    outputs = train_model(data, n_trials=args.trials)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, figure in outputs["figures"].items():
        figure.savefig(FIGURES_DIR / name, dpi=120, bbox_inches="tight")
    print(f"\nModèle : {MODELS_DIR} | figures : {FIGURES_DIR}")
    if not args.no_mlflow:
        # Le modèle écrit dans models/ est celui que sert l'API : il devient le champion
        tracking.log_run(outputs, CLEAN_DATA_PATH, data, alias="champion")


if __name__ == "__main__":
    main()
