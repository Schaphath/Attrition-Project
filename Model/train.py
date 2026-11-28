"""Entraînement du modèle d'attrition.

La démarche, dans l'ordre :
    1. comparaison de 6 algorithmes en validation croisée, sur le jeu d'entraînement uniquement ;
    2. réglage des hyperparamètres du meilleur avec Optuna ;
    3. calibration des probabilités, seulement si elle les rend plus fiables ;
    4. choix du seuil de décision qui maximise le gain de la campagne de rétention ;
    5. une seule évaluation sur le jeu de test, puis contrôle d'équité ;
    6. sauvegarde du modèle et de sa fiche, figures, explications SHAP, suivi MLflow.

Le jeu de test n'est touché qu'à l'étape 5. S'il servait aussi à choisir le modèle
ou le seuil, les scores annoncés seraient trop optimistes : on aurait en quelque
sorte révisé l'examen avec les questions de l'examen.

Utilisation :
    python Model/train.py                    # entraîne, sauvegarde, trace dans MLflow
    python Model/train.py --trials 10        # réglage plus rapide (pour essayer)
    python Model/train.py --no-mlflow        # sans MLflow
    python Model/train.py --output-dir tmp/  # sauvegarde ailleurs, sans écraser le modèle en place
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # consulter les expériences
"""

import argparse
import hashlib
import json
import os
import subprocess
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : le script tourne aussi bien en local qu'en CI

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    FixedThresholdClassifier,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from attrition import business
from attrition.config import (
    BASE_DIR,
    CLEAN_DATA_PATH,
    EXPLAINER_FILENAME,
    FIGURES_DIR,
    MODEL_CARD_FILENAME,
    MODEL_FILENAME,
    MODELS_DIR,
    QUALITY_GATES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
    TEST_SIZE,
)
from attrition.features import (
    ENGINEERED_BINARY,
    ENGINEERED_NUMERIC,
    EXCLUDED_FROM_MODEL,
    FeatureEngineer,
    build_preprocessor,
    clean_raw_data,
)
from attrition.schema import MODEL_INPUT_COLUMNS, validate_clients

# MLflow : base SQLite locale par défaut, ou serveur partagé via MLFLOW_TRACKING_URI
MLFLOW_EXPERIMENT = "attrition"
MLFLOW_REGISTERED_MODEL = "attrition"
DEFAULT_TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"

# Variables sur lesquelles on vérifie que le modèle ne traite pas un groupe moins bien qu'un autre
FAIRNESS_ATTRIBUTES = ["gender", "SeniorCitizen"]

# Couleurs des figures, reprises dans l'interface pour garder une identité visuelle commune
COLOR_MAIN = "#2563EB"
COLOR_ACCENT = "#F97316"
COLOR_OK = "#16A34A"

# Optuna est très bavard par défaut : on ne garde que les avertissements
optuna.logging.set_verbosity(optuna.logging.WARNING)
# LightGBM prévient quand il reçoit un DataFrame après un fit sur des noms de colonnes : sans gravité
warnings.filterwarnings("ignore", message="X does not have valid feature names")


# ==========================================================================
#  Les modèles candidats
# ==========================================================================
def make_pipeline(model) -> Pipeline:
    """Même préparation pour tous les modèles : la comparaison porte sur l'algorithme seul."""
    return Pipeline([
        ("features", FeatureEngineer()),
        ("prep", build_preprocessor()),
        ("model", model),
    ])


def build_candidates() -> dict[str, Pipeline]:
    """Six familles d'algorithmes, des plus simples aux plus puissants.

    Aucune pondération des classes ici (pas de class_weight="balanced") : elle
    déforme les probabilités. Or le calcul de rentabilité a besoin de probabilités
    honnêtes. Le déséquilibre (26 % de partants) est géré plus loin, par le choix
    du seuil de décision.

    Chaque modèle utilise un seul cœur (n_jobs=1) : c'est la validation croisée qui
    parallélise, en faisant tourner les 5 plis en même temps.
    """
    models = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=2000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, random_state=RANDOM_STATE,
            n_jobs=1, verbose=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_depth=4, random_state=RANDOM_STATE
        ),
        "Naive Bayes": GaussianNB(),
    }
    return {name: make_pipeline(model) for name, model in models.items()}


# ==========================================================================
#  1) Choix de l'algorithme
# ==========================================================================
def compare_models(pipelines: dict[str, Pipeline], X_train, y_train, cv) -> pd.DataFrame:
    """Compare les candidats en validation croisée, sur le train uniquement.

    Critère principal : l'AUC-PR (average precision). Avec seulement 26 % de
    partants, l'AUC-ROC flatte les modèles ; l'AUC-PR mesure directement la
    capacité à retrouver les partants sans noyer la liste de faux positifs.
    """
    rows = []
    for name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, n_jobs=-1,
            scoring=["average_precision", "roc_auc", "neg_brier_score", "neg_log_loss"],
        )
        row = {
            "Model": name,
            "AUC_PR": scores["test_average_precision"].mean(),
            "AUC_PR_std": scores["test_average_precision"].std(),
            "AUC_ROC": scores["test_roc_auc"].mean(),
            "Brier": -scores["test_neg_brier_score"].mean(),
            "LogLoss": -scores["test_neg_log_loss"].mean(),
        }
        rows.append(row)
        print(f"  {name:<24} AUC-PR {row['AUC_PR']:.3f} ± {row['AUC_PR_std']:.3f} | "
              f"AUC-ROC {row['AUC_ROC']:.3f} | Brier {row['Brier']:.4f}")

    return pd.DataFrame(rows).sort_values("AUC_PR", ascending=False, ignore_index=True)


# ==========================================================================
#  2) Réglage des hyperparamètres
# ==========================================================================
def suggest_model(name: str, trial: optuna.Trial):
    """Espace de recherche de chaque algorithme.

    Les plages restent volontairement prudentes (arbres peu profonds, régularisation)
    : avec 5 600 clients d'entraînement, un modèle trop libre apprendrait le bruit.
    """
    if name == "Logistic Regression":
        return LogisticRegression(C=trial.suggest_float("C", 1e-3, 10, log=True), max_iter=2000)

    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 200, 600, step=100),
            max_depth=trial.suggest_int("max_depth", 4, 14),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 30),
            max_features=trial.suggest_float("max_features", 0.2, 0.8),
            random_state=RANDOM_STATE, n_jobs=1,
        )

    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 2, 6),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 20, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
        )

    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("num_leaves", 4, 48),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 120),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
            random_state=RANDOM_STATE, n_jobs=1, verbose=-1,
        )

    if name == "Hist Gradient Boosting":
        return HistGradientBoostingClassifier(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_iter=trial.suggest_int("max_iter", 100, 600, step=50),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 120),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
            random_state=RANDOM_STATE,
        )

    if name == "Naive Bayes":
        return GaussianNB(var_smoothing=trial.suggest_float("var_smoothing", 1e-12, 1e-3, log=True))

    raise ValueError(f"Algorithme inconnu : {name}")


def tune_model(name: str, X_train, y_train, cv, n_trials: int, baseline_score: float):
    """Cherche de meilleurs hyperparamètres avec Optuna (algorithme TPE).

    TPE apprend des essais précédents où chercher ensuite, ce qui est bien plus
    efficace qu'une grille. La graine est fixée : deux lancements donnent le même
    résultat. Si le réglage ne bat pas les paramètres par défaut, on garde ces
    derniers : un modèle plus complexe sans gain réel n'a aucun intérêt.
    """
    def objective(trial: optuna.Trial) -> float:
        pipeline = make_pipeline(suggest_model(name, trial))
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, n_jobs=-1, scoring="average_precision")
        return scores["test_score"].mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    print(f"  Meilleur essai : AUC-PR {study.best_value:.4f} (paramètres par défaut : {baseline_score:.4f})")
    if study.best_value <= baseline_score:
        print("  Le réglage n'apporte rien : on garde les paramètres par défaut.")
        return None, {}, study

    best_model = suggest_model(name, optuna.trial.FixedTrial(study.best_params))
    return make_pipeline(best_model), study.best_params, study


# ==========================================================================
#  3) Calibration
# ==========================================================================
def select_calibration(pipeline: Pipeline, X_train, y_train, cv):
    """Compare « sans calibration », « sigmoid » et « isotonic » hors échantillon.

    Une probabilité bien calibrée tient parole : parmi les clients notés 30 %,
    environ 30 % partent vraiment. Sans cela, le calcul de rentabilité serait faux.
    On retient la méthode au meilleur score de Brier, à condition qu'elle améliore
    aussi la log loss : sinon on garde le modèle tel quel.
    """
    candidates = {
        "aucune": clone(pipeline),
        "sigmoid": CalibratedClassifierCV(clone(pipeline), method="sigmoid", cv=5),
        "isotonic": CalibratedClassifierCV(clone(pipeline), method="isotonic", cv=5),
    }
    scores, oof = {}, {}
    for method, estimator in candidates.items():
        proba = cross_val_predict(estimator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        oof[method] = proba
        scores[method] = {"brier": brier_score_loss(y_train, proba), "log_loss": log_loss(y_train, proba)}
        print(f"  Calibration {method:<9} Brier {scores[method]['brier']:.4f} | "
              f"log loss {scores[method]['log_loss']:.4f}")

    best = "aucune"
    for method in ("sigmoid", "isotonic"):
        better_brier = scores[method]["brier"] < scores[best]["brier"]
        better_logloss = scores[method]["log_loss"] < scores["aucune"]["log_loss"]
        if better_brier and better_logloss:
            best = method

    return best, candidates[best], oof[best], scores


# ==========================================================================
#  Évaluation
# ==========================================================================
def top_decile_lift(y_true, proba) -> float:
    """Combien de fois plus de partants dans les 10 % de clients les plus risqués qu'en moyenne.

    Indicateur parlant pour le marketing : « en appelant les 10 % les plus risqués,
    on touche 3 fois plus de partants qu'en appelant au hasard ».
    """
    y_true = np.asarray(y_true)
    n_top = max(1, int(len(y_true) * 0.10))
    top = np.argsort(-np.asarray(proba))[:n_top]
    return float(y_true[top].mean() / y_true.mean())


def fairness_report(X_test: pd.DataFrame, y_test, y_pred) -> dict:
    """Compare le comportement du modèle d'un groupe à l'autre.

    Pour chaque groupe : taux réel de départ, part des clients contactés, recall
    (part des partants repérés) et précision. Le genre n'est pas utilisé par le
    modèle, mais une variable corrélée pourrait le réintroduire en douce : c'est
    ce que ce contrôle permet de voir.
    """
    report = {}
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    for attribute in FAIRNESS_ATTRIBUTES:
        groups = {}
        for value in sorted(X_test[attribute].unique()):
            mask = (X_test[attribute] == value).to_numpy()
            groups[str(value)] = {
                "n": int(mask.sum()),
                "taux_depart_reel": round(float(y_test[mask].mean()), 4),
                "taux_contact": round(float(y_pred[mask].mean()), 4),
                "recall": round(float(recall_score(y_test[mask], y_pred[mask], zero_division=0)), 4),
                "precision": round(float(precision_score(y_test[mask], y_pred[mask], zero_division=0)), 4),
            }
        recalls = [g["recall"] for g in groups.values()]
        report[attribute] = {
            "groupes": groups,
            # Écart de recall entre le groupe le mieux et le moins bien servi
            "ecart_recall": round(max(recalls) - min(recalls), 4),
        }
    return report


# ==========================================================================
#  Figures
# ==========================================================================
def build_figures(results_df, cm, y_test, proba_raw, proba_final, curve, threshold, base_profit,
                  model_name, calib_method, fairness, learning) -> dict[str, plt.Figure]:
    figures = {}

    # Comparaison des modèles
    fig, ax = plt.subplots(figsize=(9, 5))
    ordered = results_df.sort_values("AUC_PR")
    colors = [COLOR_ACCENT if m == model_name else COLOR_MAIN for m in ordered["Model"]]
    ax.barh(ordered["Model"], ordered["AUC_PR"], xerr=ordered["AUC_PR_std"], color=colors, capsize=4)
    for i, value in enumerate(ordered["AUC_PR"]):
        ax.text(value + 0.01, i, f"{value:.3f}", va="center", fontweight="bold")
    ax.set_xlabel("AUC-PR moyenne (validation croisée 5 plis)")
    ax.set_title("Comparaison des algorithmes", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    fig.tight_layout()
    figures["01_comparaison_modeles.png"] = fig

    # Courbe de gain de la campagne
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(curve["threshold"], curve["profit"], color=COLOR_MAIN, lw=2.5, label="Avec le modèle")
    ax.axhline(base_profit, color="grey", ls="--", label="Contacter tout le monde")
    ax.axhline(0, color="black", lw=0.8)
    best_profit = curve.loc[(curve["threshold"] - threshold).abs().idxmin(), "profit"]
    ax.scatter([threshold], [best_profit], color=COLOR_ACCENT, s=90, zorder=5,
               label=f"Seuil retenu : {threshold:.2f}")
    ax.set_xlabel("Seuil de décision (on contacte si probabilité ≥ seuil)")
    ax.set_ylabel("Gain net de la campagne (€, jeu de test)")
    ax.set_title("Rentabilité de la campagne selon le seuil", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    figures["02_courbe_gain.png"] = fig

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Reste (0)", "Part (1)"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Matrice de confusion - {model_name}", fontweight="bold")
    fig.tight_layout()
    figures["03_matrice_confusion.png"] = fig

    # Calibration : plus la courbe colle à la diagonale, plus les pourcentages sont fiables
    fig, ax = plt.subplots(figsize=(7, 6))
    CalibrationDisplay.from_predictions(y_test, proba_raw, n_bins=10, ax=ax, name="Avant calibration")
    CalibrationDisplay.from_predictions(y_test, proba_final, n_bins=10, ax=ax, name=f"Final ({calib_method})")
    ax.set_title("Courbe de calibration (jeu de test)", fontweight="bold")
    fig.tight_layout()
    figures["04_calibration.png"] = fig

    # Courbe de gains cumulés : quelle part des partants on touche en contactant x % des clients
    order = np.argsort(-proba_final)
    cum_churners = np.cumsum(np.asarray(y_test)[order]) / np.asarray(y_test).sum()
    share = np.arange(1, len(order) + 1) / len(order)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(share, cum_churners, color=COLOR_MAIN, lw=2.5, label="Modèle")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", label="Au hasard")
    ax.set_xlabel("Part des clients contactés (des plus risqués aux moins risqués)")
    ax.set_ylabel("Part des partants touchés")
    ax.set_title("Courbe de gains cumulés", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    figures["05_gains_cumules.png"] = fig

    # Équité : recall et taux de contact par groupe
    fig, axes = plt.subplots(1, len(fairness), figsize=(11, 4.5))
    for ax, (attribute, info) in zip(np.atleast_1d(axes), fairness.items(), strict=True):
        labels = list(info["groupes"])
        recall = [info["groupes"][g]["recall"] for g in labels]
        contact = [info["groupes"][g]["taux_contact"] for g in labels]
        x = np.arange(len(labels))
        ax.bar(x - 0.2, recall, width=0.4, color=COLOR_MAIN, label="Recall")
        ax.bar(x + 0.2, contact, width=0.4, color=COLOR_ACCENT, label="Taux de contact")
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.05)
        ax.set_title(attribute, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Contrôle d'équité (jeu de test)", fontweight="bold")
    fig.tight_layout()
    figures["06_equite.png"] = fig

    # Courbe d'apprentissage : un grand écart entre les deux courbes signalerait du sur-apprentissage
    sizes, train_mean, val_mean = learning
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sizes, train_mean, "o-", color=COLOR_MAIN, label="Entraînement")
    ax.plot(sizes, val_mean, "o-", color=COLOR_ACCENT, label="Validation")
    ax.set_xlabel("Nombre de clients d'entraînement")
    ax.set_ylabel("AUC-PR")
    ax.set_title(f"Courbe d'apprentissage - {model_name}", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    figures["07_courbe_apprentissage.png"] = fig

    return figures


def build_shap_figures(explainer_pipeline: Pipeline, X_train, X_test) -> tuple[dict, list[dict]]:
    """Explique le modèle avec SHAP : quelles variables poussent vers le départ, et de combien.

    On explique le pipeline non calibré, sur l'échelle des log-odds : c'est la
    pratique standard, et la calibration (une simple fonction croissante) ne
    change pas l'ordre d'importance des variables.
    """
    import shap  # import local : SHAP est lourd et n'est utile qu'ici

    prep = explainer_pipeline[:-1]
    model = explainer_pipeline[-1]
    background = prep.transform(X_train.sample(200, random_state=RANDOM_STATE))
    sample = prep.transform(X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE))

    explainer = shap.Explainer(model, background)
    values = explainer(sample)
    # Certains modèles renvoient une explication par classe : on garde celle de « part »
    if values.values.ndim == 3:
        values = values[:, :, 1]

    figures = {}
    plt.figure()
    shap.plots.beeswarm(values, max_display=15, show=False)
    plt.title("Impact des variables sur le risque de départ (SHAP)", fontweight="bold")
    plt.tight_layout()
    figures["08_shap_impact.png"] = plt.gcf()

    plt.figure()
    shap.plots.bar(values, max_display=15, show=False)
    plt.title("Importance moyenne des variables (SHAP)", fontweight="bold")
    plt.tight_layout()
    figures["09_shap_importance.png"] = plt.gcf()

    importance = (
        pd.DataFrame({"variable": sample.columns, "importance": np.abs(values.values).mean(axis=0)})
        .sort_values("importance", ascending=False)
        .head(15)
    )
    top = [{"variable": r.variable, "importance": round(float(r.importance), 4)} for r in importance.itertuples()]
    return figures, top


# ==========================================================================
#  Entraînement complet
# ==========================================================================
def load_training_data(path: Path) -> pd.DataFrame:
    """Charge le fichier propre produit par le notebook, ou le reconstruit depuis le brut.

    Le notebook enregistre `churn_clean.csv` avec la même fonction `clean_raw_data`
    que celle utilisée ici : les deux chemins donnent exactement le même tableau.
    """
    if path.exists():
        df = pd.read_csv(path)
    else:
        print(f"{path.name} introuvable : nettoyage du fichier brut {RAW_DATA_PATH.name}.")
        df = clean_raw_data(pd.read_csv(RAW_DATA_PATH))
    # Contrôle complet avant d'apprendre quoi que ce soit : modalités, bornes, cohérence
    return validate_clients(df, with_target=True)


def train_model(df: pd.DataFrame, n_trials: int = 40, params: business.CampaignParams | None = None,
                save: bool = True, output_dir: Path = MODELS_DIR, test_df: pd.DataFrame | None = None) -> dict:
    """Entraîne, évalue et sauvegarde le modèle. Renvoie tout ce qu'il faut pour MLflow.

    Par défaut, `df` est découpé en entraînement (80 %) et test (20 %). Si `test_df`
    est fourni, `df` sert entièrement à l'entraînement et `test_df` à l'évaluation :
    c'est ce qu'utilise le réentraînement, pour évaluer le champion et le challenger
    sur exactement les mêmes clients.
    """
    params = params or business.CampaignParams()

    X = df[MODEL_INPUT_COLUMNS]
    y = df[TARGET].astype(int)
    print(f"Clients : {len(df)} | partants : {y.sum()} ({y.mean():.1%})\n")

    if test_df is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
    else:
        X_train, y_train = X, y
        X_test, y_test = test_df[MODEL_INPUT_COLUMNS], test_df[TARGET].astype(int)
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()
    print(f"Entraînement : {len(X_train)} clients | test : {len(X_test)} clients (mis de côté)\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("1) Comparaison des algorithmes (validation croisée sur l'entraînement)")
    results_df = compare_models(build_candidates(), X_train, y_train, cv)
    model_name = results_df.loc[0, "Model"]
    print(f"  -> Retenu : {model_name}\n")

    print(f"2) Réglage des hyperparamètres de {model_name} ({n_trials} essais Optuna)")
    tuned, best_params, _ = tune_model(
        model_name, X_train, y_train, cv, n_trials, baseline_score=results_df.loc[0, "AUC_PR"]
    )
    base_pipeline = tuned if tuned is not None else build_candidates()[model_name]
    print()

    print("3) Choix de la calibration")
    calib_method, calibrated, oof_proba, calib_scores = select_calibration(base_pipeline, X_train, y_train, cv)
    print(f"  -> Retenue : {calib_method}\n")

    # Le seuil est choisi sur des prédictions hors échantillon de l'entraînement, jamais sur le test
    threshold, _ = business.best_profit_threshold(y_train, oof_proba, X_train["MonthlyCharges"], params)
    print(f"4) Seuil de décision : {threshold:.2f} (gain de campagne maximal avec "
          f"offre à {params.offer_cost:.0f} €, acceptation {params.acceptance_rate:.0%}, "
          f"valeur sur {params.horizon_months} mois)\n")

    # FixedThresholdClassifier garde predict_proba : l'API récupère à la fois la
    # probabilité et la décision, sans avoir à connaître le seuil.
    final_model = FixedThresholdClassifier(calibrated, threshold=threshold, response_method="predict_proba")
    final_model.fit(X_train, y_train)

    # Modèle non calibré : sert à mesurer l'apport de la calibration et à calculer les explications SHAP
    explainer_pipeline = clone(base_pipeline).fit(X_train, y_train)

    print(f"{'=' * 70}\n5) ÉVALUATION SUR LE JEU DE TEST - {model_name}\n{'=' * 70}")
    y_pred = final_model.predict(X_test)
    proba_final = final_model.predict_proba(X_test)[:, 1]
    proba_raw = explainer_pipeline.predict_proba(X_test)[:, 1]
    monthly_test = X_test["MonthlyCharges"]

    profit_model = business.realized_profit(y_test, y_pred, monthly_test, params)
    profit_everyone = business.realized_profit(y_test, np.ones_like(y_test), monthly_test, params)
    profit_individual = business.realized_profit(
        y_test, business.should_contact(proba_final, monthly_test, params), monthly_test, params
    )

    test_metrics = {
        "roc_auc": roc_auc_score(y_test, proba_final),
        "average_precision": average_precision_score(y_test, proba_final),
        "recall": recall_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "brier": brier_score_loss(y_test, proba_final),
        "brier_avant_calibration": brier_score_loss(y_test, proba_raw),
        "log_loss": log_loss(y_test, proba_final),
        "lift_top10": top_decile_lift(y_test, proba_final),
        "taux_contact": float(y_pred.mean()),
    }
    business_metrics = {
        "gain_campagne_modele": round(profit_model, 2),
        "gain_contacter_tout_le_monde": round(profit_everyone, 2),
        "gain_regle_individuelle": round(profit_individual, 2),
        "gain_supplementaire_vs_tout_le_monde": round(profit_model - profit_everyone, 2),
        "gain_par_client_test": round(profit_model / len(y_test), 2),
        "n_clients_test": int(len(y_test)),
    }

    report = classification_report(y_test, y_pred, target_names=["Reste (0)", "Part (1)"], digits=3)
    print(report)
    for name, value in test_metrics.items():
        print(f"  {name:<26} {value:.4f}")
    print(f"\n  Gain de la campagne (test, {len(y_test)} clients) : {profit_model:,.0f} €")
    print(f"  En contactant tout le monde                 : {profit_everyone:,.0f} €")
    print(f"  Avec la règle individuelle (simulateur)     : {profit_individual:,.0f} €\n")

    failed = [
        name for name, minimum in QUALITY_GATES.items()
        if (test_metrics[name] > minimum if name == "brier" else test_metrics[name] < minimum)
    ]
    if failed:
        print(f"/!\\ Seuils de qualité non atteints : {failed}. La CI refusera ce modèle.\n")

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  {tp} partants repérés, {fn} partants manqués, {fp} fidèles contactés pour rien, "
          f"{tn} fidèles laissés tranquilles.\n")

    print("6) Contrôle d'équité")
    fairness = fairness_report(X_test, y_test, y_pred)
    for attribute, info in fairness.items():
        print(f"  {attribute:<14} écart de recall entre groupes : {info['ecart_recall']:.3f}")
    print()

    print("Courbe d'apprentissage et explications SHAP...")
    sizes, train_scores, val_scores = learning_curve(
        clone(base_pipeline), X_train, y_train, cv=cv, scoring="average_precision",
        n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 8),
    )
    curve = business.profit_curve(y_test, proba_final, monthly_test, params)
    figures = build_figures(
        results_df, cm, y_test, proba_raw, proba_final, curve, threshold, profit_everyone,
        model_name, calib_method, fairness,
        (sizes, train_scores.mean(axis=1), val_scores.mean(axis=1)),
    )
    shap_figures, shap_top = build_shap_figures(explainer_pipeline, X_train, X_test)
    figures.update(shap_figures)

    # La fiche qui accompagne le modèle : ce qu'il est, avec quoi il a été fait, ce qu'il vaut
    metadata = {
        "project": "attrition",
        "model": model_name,
        "hyperparameters": best_params,
        "calibration": calib_method,
        "decision_threshold": round(threshold, 4),
        "threshold_strategy": "gain de campagne maximal (validation croisée sur l'entraînement)",
        "campaign_params": params.to_dict(),
        "input_columns": MODEL_INPUT_COLUMNS,
        "engineered_features": ENGINEERED_NUMERIC + ENGINEERED_BINARY,
        "excluded_from_model": EXCLUDED_FROM_MODEL,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
        "business_metrics": business_metrics,
        "quality_gates": QUALITY_GATES,
        "quality_gates_passed": not failed,
        "cv_comparison": results_df.round(4).to_dict(orient="records"),
        "calibration_cv": {m: {k: round(float(v), 4) for k, v in s.items()} for m, s in calib_scores.items()},
        "fairness": fairness,
        "shap_top_features": shap_top,
    }

    if save:
        save_artifacts(final_model, explainer_pipeline, X_train, metadata, Path(output_dir))

    return {
        "model": final_model,
        "metadata": metadata,
        "cv_results": results_df,
        "report": report,
        "figures": figures,
        "X_test": X_test,
    }


def save_artifacts(final_model, explainer_pipeline, X_train, metadata: dict, output_dir: Path) -> None:
    """Sauvegarde le modèle, l'explicateur et la fiche, avec l'empreinte de chaque fichier.

    joblib s'appuie sur pickle, qui peut exécuter du code au chargement. On écrit
    donc l'empreinte SHA-256 de chaque fichier dans la fiche : l'API la recalcule
    avant de charger le modèle et refuse de démarrer si le fichier a été modifié.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILENAME
    explainer_path = output_dir / EXPLAINER_FILENAME

    joblib.dump(final_model, model_path)
    # Pour l'explicateur, on garde aussi un petit échantillon de référence (200 clients)
    background = X_train.sample(200, random_state=RANDOM_STATE)
    joblib.dump({"pipeline": explainer_pipeline, "background": background}, explainer_path)

    metadata["artifacts_sha256"] = {
        MODEL_FILENAME: file_sha256(model_path),
        EXPLAINER_FILENAME: file_sha256(explainer_path),
    }
    card_path = output_dir / MODEL_CARD_FILENAME
    card_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modèle sauvegardé  : {model_path}")
    print(f"Explicateur SHAP   : {explainer_path}")
    print(f"Fiche du modèle    : {card_path}")


# ==========================================================================
#  Suivi MLflow
# ==========================================================================
def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=BASE_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def log_to_mlflow(outputs: dict, data_path: Path, df: pd.DataFrame, extra_tags: dict | None = None,
                  alias: str | None = None) -> str | None:
    """Trace l'expérience : paramètres, métriques, figures, empreinte des données et modèle.

    Chaque entraînement crée aussi une nouvelle version du modèle « attrition » dans
    le registre MLflow : on peut comparer les versions et revenir en arrière. Le
    fichier .joblib de Save_models/ reste celui que l'API utilise.

    `alias` (« champion » ou « challenger ») est posé sur la version créée : dans le
    registre, l'alias champion désigne toujours le modèle en production.
    Renvoie le numéro de version enregistré.
    """
    import mlflow  # import local : MLflow n'est requis que pour l'entraînement
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)

    # Avec une base SQLite, les artefacts vont dans un dossier local (./mlruns par défaut,
    # ou celui de MLFLOW_ARTIFACT_DIR, utilisé dans le conteneur du trainer)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        artifact_dir = Path(os.getenv("MLFLOW_ARTIFACT_DIR") or BASE_DIR / "mlruns")
        location = artifact_dir.resolve().as_uri() if tracking_uri.startswith("sqlite") else None
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=location)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    meta = outputs["metadata"]
    with mlflow.start_run(run_name=f"{meta['model']} - {meta['trained_at']}"):
        mlflow.set_tags({
            "git_commit": git_commit(),
            "data_sha256": file_sha256(data_path) if data_path.exists() else "construit en mémoire",
            "sklearn_version": meta["sklearn_version"],
            "quality_gates_passed": str(meta["quality_gates_passed"]),
            **(extra_tags or {}),
        })
        mlflow.log_params({
            "model": meta["model"],
            "calibration": meta["calibration"],
            "decision_threshold": meta["decision_threshold"],
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            **{f"campaign_{k}": v for k, v in meta["campaign_params"].items()},
            **{f"hp_{k}": v for k, v in meta["hyperparameters"].items()},
        })
        mlflow.log_metrics({f"test_{k}": v for k, v in meta["test_metrics"].items()})
        mlflow.log_metrics({k: v for k, v in meta["business_metrics"].items() if isinstance(v, int | float)})

        for row in outputs["cv_results"].itertuples():
            prefix = "cv_" + row.Model.lower().replace(" ", "_")
            mlflow.log_metrics({f"{prefix}_auc_pr": row.AUC_PR, f"{prefix}_auc_roc": row.AUC_ROC})

        mlflow.log_input(mlflow.data.from_pandas(df, source=str(data_path), targets=TARGET), context="training")
        for name, fig in outputs["figures"].items():
            mlflow.log_figure(fig, f"figures/{name}")
        mlflow.log_text(outputs["report"], "classification_report.txt")
        mlflow.log_dict(meta, "model_card.json")

        example = outputs["X_test"].head(5)
        # Format cloudpickle : le modèle contient notre propre classe FeatureEngineer,
        # que le format skops refuserait. Le modèle enregistré ne sert qu'au registre.
        info = mlflow.sklearn.log_model(
            outputs["model"],
            name="model",
            signature=infer_signature(example, outputs["model"].predict_proba(example)[:, 1]),
            input_example=example,
            registered_model_name=MLFLOW_REGISTERED_MODEL,
            serialization_format="cloudpickle",
        )
    version = str(info.registered_model_version) if info.registered_model_version else None
    if alias and version:
        MlflowClient().set_registered_model_alias(MLFLOW_REGISTERED_MODEL, alias, version)
    print(f"Expérience tracée dans MLflow ({tracking_uri}), version {version}"
          + (f", alias « {alias} »" if alias else ""))
    return version


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraîne le modèle d'attrition.")
    parser.add_argument("--data", type=Path, default=CLEAN_DATA_PATH, help="CSV d'entraînement")
    parser.add_argument("--trials", type=int, default=40, help="Nombre d'essais Optuna (défaut : 40)")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR, help="Dossier du modèle et de sa fiche")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR, help="Dossier des figures")
    parser.add_argument("--no-mlflow", action="store_true", help="Ne pas tracer dans MLflow")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data = load_training_data(args.data)
    outputs = train_model(data, n_trials=args.trials, output_dir=args.output_dir)

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    for filename, figure in outputs["figures"].items():
        figure.savefig(args.figures_dir / filename, dpi=120, bbox_inches="tight")
    print(f"Figures enregistrées dans {args.figures_dir}")

    if not args.no_mlflow:
        log_to_mlflow(outputs, args.data.resolve(), data)
