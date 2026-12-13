"""Suivi MLflow sur DagsHub : un run par modèle gagnant, enregistré dans le registre « attrition ».

Configuration dans .env (ou l'environnement du conteneur) :
    MLFLOW_TRACKING_URI=https://dagshub.com/<compte>/<dépôt>.mlflow
    MLFLOW_TRACKING_USERNAME=<compte DagsHub>
    MLFLOW_TRACKING_PASSWORD=<jeton DagsHub>
Sans MLFLOW_TRACKING_URI, le suivi est désactivé et l'entraînement continue.
"""

import os
import subprocess
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from attrition.config import BASE_DIR, MLFLOW_EXPERIMENT, MLFLOW_MODEL_NAME, TARGET
from training.artifacts import file_sha256

load_dotenv(BASE_DIR / ".env")


def enabled() -> bool:
    return bool(os.getenv("MLFLOW_TRACKING_URI"))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE_DIR,  # noqa: S603, S607 - commande fixe
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def log_run(outputs: dict, data_path: Path, train_df: pd.DataFrame, alias: str,
            tags: dict | None = None, extra_datasets: dict[str, pd.DataFrame] | None = None) -> str | None:
    """Trace paramètres, métriques, figures, données d'entraînement et modèle ; pose `alias` sur la version.

    Renvoie le numéro de version du registre, ou None si le suivi est désactivé.
    """
    if not enabled():
        print("MLFLOW_TRACKING_URI absent : run non tracé.")
        return None

    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    card = outputs["card"]
    with mlflow.start_run(run_name=f"{card['model']} - {card['trained_at']}"):
        mlflow.set_tags({
            "git_commit": git_commit(),
            "data_sha256": file_sha256(data_path),
            "role": alias,
            **(tags or {}),
        })
        mlflow.log_params({
            "model": card["model"],
            "calibration": card["calibration"],
            "decision_threshold": card["decision_threshold"],
            **{f"campaign_{k}": v for k, v in card["campaign_params"].items()},
            **{f"hp_{k}": v for k, v in card["hyperparameters"].items()},
        })
        mlflow.log_metrics({f"test_{k}": v for k, v in card["test_metrics"].items()})
        mlflow.log_metrics(card["business_metrics"])
        for row in outputs["cv_results"].itertuples():
            mlflow.log_metric(f"cv_auc_pr_{row.Model.lower().replace(' ', '_')}", row.AUC_PR)

        mlflow.log_input(mlflow.data.from_pandas(train_df, source=str(data_path), targets=TARGET),
                         context="training")
        for name, df in (extra_datasets or {}).items():
            mlflow.log_input(mlflow.data.from_pandas(df, name=name, targets=TARGET), context=name)
            mlflow.log_text(df.to_csv(index=False), f"data/{name}.csv")

        for name, fig in outputs["figures"].items():
            mlflow.log_figure(fig, f"figures/{name}")
        mlflow.log_dict(card, "model_card.json")

        example = outputs["X_test"].head(5)
        # cloudpickle : skops refuse notre classe FeatureEngineer
        info = mlflow.sklearn.log_model(
            outputs["model"], name="model", serialization_format="cloudpickle",
            signature=infer_signature(example, outputs["model"].predict_proba(example)[:, 1]),
            input_example=example, registered_model_name=MLFLOW_MODEL_NAME)

    version = str(info.registered_model_version)
    MlflowClient().set_registered_model_alias(MLFLOW_MODEL_NAME, alias, version)
    print(f"MLflow : {MLFLOW_MODEL_NAME} version {version}, alias « {alias} »")
    return version
