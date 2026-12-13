"""Figures d'évaluation, enregistrées dans reports/figures (DVC) et dans le run MLflow."""

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : tourne en local, en CI et dans le conteneur

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

from attrition.config import RANDOM_STATE

BLUE, ORANGE = "#2563EB", "#F97316"  # mêmes couleurs que l'interface


def _finish(fig, ax=None, title: str | None = None, grid: str | None = "both") -> plt.Figure:
    if ax is not None:
        if title:
            ax.set_title(title, fontweight="bold")
        if grid:
            ax.grid(axis=grid, alpha=0.3, linestyle="--")
    fig.tight_layout()
    return fig


def evaluation_figures(ev: dict) -> dict[str, plt.Figure]:
    """`ev` : sorties de train_model (comparaison, test, seuil, équité, courbe d'apprentissage)."""
    figures = {}
    y_test, proba = np.asarray(ev["y_test"]), ev["proba_final"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ranked = ev["cv_results"].sort_values("AUC_PR")
    colors = [ORANGE if m == ev["model_name"] else BLUE for m in ranked["Model"]]
    ax.barh(ranked["Model"], ranked["AUC_PR"], xerr=ranked["AUC_PR_std"], color=colors, capsize=4)
    for i, value in enumerate(ranked["AUC_PR"]):
        ax.text(value + 0.01, i, f"{value:.3f}", va="center", fontweight="bold")
    ax.set(xlabel="AUC-PR moyenne (validation croisée)", xlim=(0, 1))
    figures["01_comparaison_modeles.png"] = _finish(fig, ax, "Comparaison des algorithmes", "x")

    fig, ax = plt.subplots(figsize=(9, 5))
    curve, threshold = ev["profit_curve"], ev["threshold"]
    ax.plot(curve["threshold"], curve["profit"], color=BLUE, lw=2.5, label="Avec le modèle")
    ax.axhline(ev["profit_everyone"], color="grey", ls="--", label="Contacter tout le monde")
    ax.axhline(0, color="black", lw=0.8)
    best = curve.loc[(curve["threshold"] - threshold).abs().idxmin(), "profit"]
    ax.scatter([threshold], [best], color=ORANGE, s=90, zorder=5, label=f"Seuil retenu : {threshold:.2f}")
    ax.set(xlabel="Seuil de décision", ylabel="Gain net de la campagne (€, test)")
    ax.legend()
    figures["02_courbe_gain.png"] = _finish(fig, ax, "Rentabilité de la campagne selon le seuil")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(ev["confusion"], display_labels=["Reste", "Part"]).plot(ax=ax, colorbar=False, cmap="Blues")
    figures["03_matrice_confusion.png"] = _finish(fig, ax, f"Matrice de confusion - {ev['model_name']}", None)

    fig, ax = plt.subplots(figsize=(7, 6))
    CalibrationDisplay.from_predictions(y_test, ev["proba_raw"], n_bins=10, ax=ax, name="Avant calibration")
    CalibrationDisplay.from_predictions(y_test, proba, n_bins=10, ax=ax, name=f"Final ({ev['calibration']})")
    figures["04_calibration.png"] = _finish(fig, ax, "Courbe de calibration (test)", None)

    fig, ax = plt.subplots(figsize=(7, 6))
    order = np.argsort(-proba)
    ax.plot(np.arange(1, len(order) + 1) / len(order), np.cumsum(y_test[order]) / y_test.sum(),
            color=BLUE, lw=2.5, label="Modèle")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", label="Au hasard")
    ax.set(xlabel="Part des clients contactés (des plus risqués aux moins risqués)",
           ylabel="Part des partants touchés")
    ax.legend()
    figures["05_gains_cumules.png"] = _finish(fig, ax, "Courbe de gains cumulés")

    fairness = ev["fairness"]
    fig, axes = plt.subplots(1, len(fairness), figsize=(11, 4.5))
    for ax, (attribute, info) in zip(np.atleast_1d(axes), fairness.items(), strict=True):
        labels = list(info["groupes"])
        x = np.arange(len(labels))
        ax.bar(x - 0.2, [info["groupes"][g]["recall"] for g in labels], width=0.4, color=BLUE, label="Recall")
        ax.bar(x + 0.2, [info["groupes"][g]["taux_contact"] for g in labels], width=0.4, color=ORANGE,
               label="Taux de contact")
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.05)
        _finish(fig, ax, attribute, "y")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle("Contrôle d'équité (test)", fontweight="bold")
    figures["06_equite.png"] = _finish(fig)

    sizes, train_mean, val_mean = ev["learning_curve"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sizes, train_mean, "o-", color=BLUE, label="Entraînement")
    ax.plot(sizes, val_mean, "o-", color=ORANGE, label="Validation")
    ax.set(xlabel="Nombre de clients d'entraînement", ylabel="AUC-PR")
    ax.legend(loc="lower right")
    figures["07_courbe_apprentissage.png"] = _finish(fig, ax, f"Courbe d'apprentissage - {ev['model_name']}")
    return figures


def shap_figures(explainer_pipeline: Pipeline, X_train, X_test) -> tuple[dict, list[dict]]:
    """Beeswarm et importance SHAP du pipeline non calibré (la calibration ne change pas l'ordre)."""
    import shap  # lourd : importé seulement ici

    prep, model = explainer_pipeline[:-1], explainer_pipeline[-1]
    background = prep.transform(X_train.sample(200, random_state=RANDOM_STATE))
    sample = prep.transform(X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE))
    values = shap.Explainer(model, background)(sample)
    if values.values.ndim == 3:  # une explication par classe : on garde « part »
        values = values[:, :, 1]

    figures = {}
    for name, plot, title in (
        ("08_shap_impact.png", shap.plots.beeswarm, "Impact des variables sur le risque de départ (SHAP)"),
        ("09_shap_importance.png", shap.plots.bar, "Importance moyenne des variables (SHAP)"),
    ):
        plt.figure()
        plot(values, max_display=15, show=False)
        plt.title(title, fontweight="bold")
        plt.tight_layout()
        figures[name] = plt.gcf()

    importance = (pd.DataFrame({"variable": sample.columns, "importance": np.abs(values.values).mean(axis=0)})
                  .nlargest(15, "importance"))
    top = [{"variable": r.variable, "importance": round(float(r.importance), 4)} for r in importance.itertuples()]
    return figures, top
