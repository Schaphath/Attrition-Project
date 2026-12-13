"""Sélection du modèle sur le jeu d'entraînement : algorithme, hyperparamètres, calibration."""

import warnings

import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from attrition.config import RANDOM_STATE
from attrition.features import FeatureEngineer, build_preprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", message="X does not have valid feature names")  # LightGBM, sans effet


def make_pipeline(model) -> Pipeline:
    """Même préparation pour tous : seul l'algorithme varie dans la comparaison."""
    return Pipeline([("features", FeatureEngineer()), ("prep", build_preprocessor()), ("model", model)])


def build_candidates() -> dict[str, Pipeline]:
    # Pas de class_weight : il fausse les probabilités dont dépend le calcul de gain.
    # n_jobs=1 par modèle : la validation croisée parallélise déjà les plis.
    models = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=2000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=RANDOM_STATE, n_jobs=1, verbose=-1),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_depth=4, random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
    }
    return {name: make_pipeline(model) for name, model in models.items()}


def compare_models(pipelines: dict[str, Pipeline], X, y, cv) -> pd.DataFrame:
    """Classement par AUC-PR : plus exigeante que l'AUC-ROC avec 26 % de partants."""
    rows = []
    for name, pipeline in pipelines.items():
        scores = cross_validate(pipeline, X, y, cv=cv, n_jobs=-1,
                                scoring=["average_precision", "roc_auc", "neg_brier_score", "neg_log_loss"])
        rows.append({
            "Model": name,
            "AUC_PR": scores["test_average_precision"].mean(),
            "AUC_PR_std": scores["test_average_precision"].std(),
            "AUC_ROC": scores["test_roc_auc"].mean(),
            "Brier": -scores["test_neg_brier_score"].mean(),
            "LogLoss": -scores["test_neg_log_loss"].mean(),
        })
        print(f"  {name:<24} AUC-PR {rows[-1]['AUC_PR']:.3f} ± {rows[-1]['AUC_PR_std']:.3f}")
    return pd.DataFrame(rows).sort_values("AUC_PR", ascending=False, ignore_index=True)


def suggest_model(name: str, trial: optuna.Trial):
    """Espaces de recherche régularisés : 5 600 clients ne justifient pas des modèles très libres."""
    if name == "Logistic Regression":
        return LogisticRegression(C=trial.suggest_float("C", 1e-3, 10, log=True), max_iter=2000)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 200, 600, step=100),
            max_depth=trial.suggest_int("max_depth", 4, 14),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 30),
            max_features=trial.suggest_float("max_features", 0.2, 0.8),
            random_state=RANDOM_STATE, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 2, 6),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 20, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1)
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("num_leaves", 4, 48),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 120),
            subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
            random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
    if name == "Hist Gradient Boosting":
        return HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_iter=trial.suggest_int("max_iter", 100, 600, step=50),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 120),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
            random_state=RANDOM_STATE)
    if name == "Naive Bayes":
        return GaussianNB(var_smoothing=trial.suggest_float("var_smoothing", 1e-12, 1e-3, log=True))
    raise ValueError(f"Algorithme inconnu : {name}")


def tune_model(name: str, X, y, cv, n_trials: int, baseline: float) -> tuple[Pipeline | None, dict]:
    """Optuna (TPE, graine fixe). Renvoie (None, {}) si le réglage ne bat pas les paramètres par défaut."""
    def objective(trial: optuna.Trial) -> float:
        pipeline = make_pipeline(suggest_model(name, trial))
        return cross_validate(pipeline, X, y, cv=cv, n_jobs=-1, scoring="average_precision")["test_score"].mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials)
    print(f"  Meilleur essai : AUC-PR {study.best_value:.4f} (défaut : {baseline:.4f})")
    if study.best_value <= baseline:
        return None, {}
    return make_pipeline(suggest_model(name, optuna.trial.FixedTrial(study.best_params))), study.best_params


def select_calibration(pipeline: Pipeline, X, y, cv):
    """Retient sigmoid ou isotonic seulement s'ils améliorent à la fois le Brier et la log loss.

    Renvoie (méthode, estimateur non entraîné, probabilités hors échantillon, scores).
    """
    candidates = {
        "aucune": clone(pipeline),
        "sigmoid": CalibratedClassifierCV(clone(pipeline), method="sigmoid", cv=5),
        "isotonic": CalibratedClassifierCV(clone(pipeline), method="isotonic", cv=5)
    }
    scores, oof = {}, {}
    for method, estimator in candidates.items():
        oof[method] = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        scores[method] = {"brier": brier_score_loss(y, oof[method]), "log_loss": log_loss(y, oof[method])}
        print(f"  {method:<9} Brier {scores[method]['brier']:.4f} | log loss {scores[method]['log_loss']:.4f}")

    best = "aucune"
    for method in ("sigmoid", "isotonic"):
        if (scores[method]["brier"] < scores[best]["brier"]
                and scores[method]["log_loss"] < scores["aucune"]["log_loss"]):
            best = method
    return best, candidates[best], oof[best], scores
