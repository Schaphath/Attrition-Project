"""Tout ce qui touche au modèle : chargement sécurisé, prédiction, explication.

Le fichier api.py ne s'occupe que du web (routes, authentification, erreurs).
Cette séparation permet de lire chaque fichier sans être noyé dans l'autre.
"""

import hashlib
import hmac
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from attrition import business, retention
from attrition.config import EXPLAINER_FILENAME, MODEL_CARD_FILENAME, MODEL_FILENAME
from attrition.schema import MODEL_INPUT_COLUMNS

logger = logging.getLogger("attrition_api.model")


class IntegrityError(RuntimeError):
    """Un fichier du modèle ne correspond pas à l'empreinte attendue."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_integrity(path: Path, expected: str | None) -> None:
    """Refuse de charger un fichier dont l'empreinte a changé.

    joblib s'appuie sur pickle : charger un fichier piégé peut exécuter du code
    arbitraire. On compare donc l'empreinte SHA-256 du fichier à celle notée par
    train.py dans la fiche du modèle (et, si elle est fournie, à celle passée en
    variable d'environnement, ce qui protège même si la fiche a été modifiée aussi).
    """
    if not expected:
        raise IntegrityError(f"Aucune empreinte de référence pour {path.name} : chargement refusé.")
    actual = sha256(path)
    # compare_digest : comparaison en temps constant, une bonne habitude pour tout secret ou empreinte
    if not hmac.compare_digest(actual, expected.lower()):
        raise IntegrityError(f"L'empreinte de {path.name} ne correspond pas : fichier modifié ou corrompu.")


@dataclass
class ModelService:
    model: Any
    card: dict
    explainer: Any = None
    explainer_columns: list[str] = field(default_factory=list)
    explainer_prep: Any = None

    @property
    def threshold(self) -> float:
        return float(self.model.threshold)

    # ------------------------------------------------------------------
    #  Chargement
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, model_dir: Path, pinned_sha256: str | None = None, with_explainer: bool = True) -> "ModelService":
        card_path = model_dir / MODEL_CARD_FILENAME
        model_path = model_dir / MODEL_FILENAME
        if not model_path.is_file() or not card_path.is_file():
            raise RuntimeError(f"Modèle ou fiche introuvable dans {model_dir}")

        card = json.loads(card_path.read_text(encoding="utf-8"))
        hashes = card.get("artifacts_sha256", {})

        if pinned_sha256:
            verify_integrity(model_path, pinned_sha256)
        verify_integrity(model_path, hashes.get(MODEL_FILENAME))
        model = joblib.load(model_path)

        # Le modèle doit attendre exactement les colonnes que l'API lui envoie
        if card.get("input_columns") != MODEL_INPUT_COLUMNS:
            raise RuntimeError("Les colonnes du modèle ne correspondent pas à celles de l'API : réentraîner le modèle.")

        service = cls(model=model, card=card)
        if with_explainer:
            service._load_explainer(model_dir / EXPLAINER_FILENAME, hashes.get(EXPLAINER_FILENAME))
        return service

    def _load_explainer(self, path: Path, expected_hash: str | None) -> None:
        """Prépare l'explicateur SHAP. S'il manque, l'API fonctionne quand même, sans /explain.

        En revanche, un explicateur présent mais modifié est un signal d'alerte :
        on refuse de démarrer, exactement comme pour le modèle.
        """
        if not path.is_file():
            logger.warning("Explicateur absent (%s) : la route /explain sera indisponible.", path.name)
            return
        verify_integrity(path, expected_hash)

        import shap  # import ici : SHAP est lourd et n'est utile que pour /explain

        bundle = joblib.load(path)
        pipeline, background = bundle["pipeline"], bundle["background"]
        self.explainer_prep = pipeline[:-1]
        background_prepared = self.explainer_prep.transform(background)
        self.explainer_columns = list(background_prepared.columns)
        self.explainer = shap.Explainer(pipeline[-1], background_prepared)
        logger.info("Explicateur SHAP prêt (%d variables).", len(self.explainer_columns))

    # ------------------------------------------------------------------
    #  Prédiction
    # ------------------------------------------------------------------
    def predict(self, clients: pd.DataFrame, params: business.CampaignParams) -> list[dict]:
        """Score un tableau de clients déjà validés. Renvoie une ligne de résultat par client."""
        X = clients[MODEL_INPUT_COLUMNS]
        proba = self.model.predict_proba(X)[:, 1]
        threshold = self.threshold
        value = business.customer_value(X["MonthlyCharges"], params)
        gains = proba * params.acceptance_rate * value - params.offer_cost

        return [
            {
                "churn_probability": round(float(p), 4),
                "will_churn": bool(p >= threshold),
                "risk_level": business.risk_level(float(p), threshold),
                "expected_gain_if_contacted": round(float(g), 2),
            }
            for p, g in zip(proba, gains, strict=True)
        ]

    # ------------------------------------------------------------------
    #  Explication
    # ------------------------------------------------------------------
    def explain(self, client: dict, max_factors: int = 8) -> tuple[list[retention.Factor], list[str]]:
        """Facteurs qui expliquent le score d'un client, et actions de rétention associées."""
        if self.explainer is None:
            raise RuntimeError("Explicateur indisponible")

        X = pd.DataFrame([client])[MODEL_INPUT_COLUMNS]
        prepared = self.explainer_prep.transform(X)
        values = self.explainer(prepared).values
        # Certains modèles renvoient une explication par classe : on garde celle de « part »
        contributions = values[0, :, 1] if values.ndim == 3 else values[0]

        factors = retention.group_contributions(self.explainer_columns, np.asarray(contributions), client)
        actions = retention.suggest_actions(client, factors)
        return factors[:max_factors], actions
