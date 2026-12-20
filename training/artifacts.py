"""Fichiers du modèle dans models/ : écriture, vérification d'empreinte et promotion."""

import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import joblib

from attrition.config import EXPLAINER_FILENAME, MODEL_CARD_FILENAME, MODEL_FILENAME, RANDOM_STATE

# La fiche en dernier : elle porte les empreintes des deux autres
ARTIFACTS = (MODEL_FILENAME, EXPLAINER_FILENAME, MODEL_CARD_FILENAME)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_artifacts(model, explainer_pipeline, X_train, card: dict, output_dir: Path) -> None:
    """Écrit modèle, explicateur et fiche. Les empreintes SHA-256 permettent à l'API de refuser
    un fichier joblib modifié (pickle peut exécuter du code au chargement)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / MODEL_FILENAME)
    joblib.dump({"pipeline": explainer_pipeline, "background": X_train.sample(200, random_state=RANDOM_STATE)},
                output_dir / EXPLAINER_FILENAME)
    card["artifacts_sha256"] = {name: file_sha256(output_dir / name) for name in ARTIFACTS[:2]}
    # newline : sinon CRLF sous Windows, et dvc.lock diffère d'une machine à l'autre
    (output_dir / MODEL_CARD_FILENAME).write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8", newline="\n")


def load_verified(models_dir: Path):
    """Charge le modèle en place après contrôle de son empreinte. Renvoie (modèle, fiche)."""
    card = json.loads((models_dir / MODEL_CARD_FILENAME).read_text(encoding="utf-8"))
    path = models_dir / MODEL_FILENAME
    if file_sha256(path) != card.get("artifacts_sha256", {}).get(MODEL_FILENAME):
        raise RuntimeError(f"Empreinte de {path.name} différente de celle de la fiche : chargement refusé.")
    return joblib.load(path), card


def promote(candidate_dir: Path, models_dir: Path) -> Path:
    """Archive le modèle en place puis installe le candidat, en tout ou rien.

    Copie sous un nom provisoire, puis os.replace (atomique) ; en cas d'échec, l'archive est
    remise en place. copyfile plutôt que copy2 : copier les dates échoue sur un volume Windows monté.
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
