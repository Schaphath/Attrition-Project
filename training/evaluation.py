"""Métriques d'évaluation, seuils de qualité et contrôle d'équité."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from attrition.config import QUALITY_GATES

# Le modèle n'utilise pas ces variables : on vérifie qu'il ne les réintroduit pas via d'autres
FAIRNESS_ATTRIBUTES = ["gender", "SeniorCitizen"]


def top_decile_lift(y_true, proba) -> float:
    """Taux de partants dans les 10 % de clients les plus risqués, rapporté au taux moyen."""
    y_true = np.asarray(y_true)
    top = np.argsort(-np.asarray(proba))[: max(1, len(y_true) // 10)]
    return float(y_true[top].mean() / y_true.mean())


def classification_metrics(y_true, proba, pred) -> dict[str, float]:
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "average_precision": average_precision_score(y_true, proba),
        "recall": recall_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, proba),
        "lift_top10": top_decile_lift(y_true, proba),
        "taux_contact": float(np.mean(pred)),
    }


def failed_gates(metrics: dict) -> list[str]:
    """Métriques sous leur seuil de QUALITY_GATES (le Brier doit, lui, rester en dessous)."""
    return [
        name for name, limit in QUALITY_GATES.items()
        if name in metrics and (metrics[name] > limit if name == "brier" else metrics[name] < limit)
    ]


def fairness_report(X: pd.DataFrame, y_true, pred) -> dict:
    """Par groupe : taux de départ réel, taux de contact, recall, précision ; et l'écart de recall."""
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    report = {}
    for attribute in FAIRNESS_ATTRIBUTES:
        groups = {}
        for value in sorted(X[attribute].unique()):
            mask = (X[attribute] == value).to_numpy()
            groups[str(value)] = {
                "n": int(mask.sum()),
                "taux_depart_reel": round(float(y_true[mask].mean()), 4),
                "taux_contact": round(float(pred[mask].mean()), 4),
                "recall": round(float(recall_score(y_true[mask], pred[mask], zero_division=0)), 4),
                "precision": round(float(precision_score(y_true[mask], pred[mask], zero_division=0)), 4),
            }
        recalls = [g["recall"] for g in groups.values()]
        report[attribute] = {"groupes": groups, "ecart_recall": round(max(recalls) - min(recalls), 4)}
    return report
