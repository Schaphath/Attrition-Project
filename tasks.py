"""Les commandes du projet, en une seule ligne, sur Windows comme sur Linux et Mac.

    python tasks.py              # liste des commandes
    python tasks.py setup        # environnement virtuel + dépendances + hooks pre-commit
    python tasks.py test         # lint + tests + couverture
    python tasks.py up           # application + surveillance dans Docker

"""

import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Jeu de données public (IBM) et son empreinte : un fichier modifié en chemin est refusé
TELCO_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/"
             "data/Telco-Customer-Churn.csv")
TELCO_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.monitoring.yml"]

REQUIREMENTS = [
    "Notebook/requirements_notebook.txt",   # inclut celles de l'entraînement
    "Api/requirements_api.txt",
    "Interface/requirements_interface.txt",
    "requirements_dev.txt",
]


def run(*command: str) -> None:
    """Lance une commande, affiche ce qui est lancé et s'arrête si elle échoue."""
    print("→", " ".join(command))
    result = subprocess.run(command, cwd=ROOT, check=False)  # noqa: S603 - commandes fixes du projet
    if result.returncode != 0:
        sys.exit(result.returncode)


def py(*args: str) -> None:
    run(str(PYTHON), *args)


# --------------------------------------------------------------------------
#  Les commandes
# --------------------------------------------------------------------------
def setup() -> None:
    """Crée .venv, installe toutes les dépendances et les hooks pre-commit."""
    if not PYTHON.exists():
        run(sys.executable, "-m", "venv", str(VENV))
    py("-m", "pip", "install", "--upgrade", "pip")
    for requirements in REQUIREMENTS:
        py("-m", "pip", "install", "-r", requirements)
    py("-m", "pip", "install", "--no-deps", "-e", ".")
    py("-m", "pre_commit", "install")
    data()
    if not (ROOT / ".env").exists():
        shutil.copy(ROOT / ".env.example", ROOT / ".env")
        print("\n.env créé à partir de .env.example : remplacez chaque « change-me » avant de lancer Docker.")


def data() -> None:
    """Télécharge les données (si absentes), vérifie leur empreinte et prépare le fichier nettoyé."""
    raw = ROOT / "Data" / "raw" / "Telco-Customer-Churn.csv"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print(f"→ téléchargement de {TELCO_URL}")
        with urllib.request.urlopen(TELCO_URL, timeout=60) as response:  # noqa: S310 - URL https fixe
            content = response.read()
        if hashlib.sha256(content).hexdigest() != TELCO_SHA256:
            sys.exit("Empreinte du fichier téléchargé incorrecte : fichier refusé.")
        raw.write_bytes(content)
    # Même nettoyage que le notebook : c'est ce fichier qu'utilisent l'entraînement et la surveillance
    py("-c", "import pandas as pd; from attrition.config import RAW_DATA_PATH, CLEAN_DATA_PATH; "
             "from attrition.features import clean_raw_data; CLEAN_DATA_PATH.parent.mkdir(exist_ok=True); "
             "clean_raw_data(pd.read_csv(RAW_DATA_PATH)).to_csv(CLEAN_DATA_PATH, index=False)")
    print("Données prêtes : Data/process/churn_clean.csv")


def lint() -> None:
    """Vérifie le style et les règles de sécurité du code (ruff)."""
    py("-m", "ruff", "check", ".")


def test() -> None:
    """Lint puis tests avec couverture."""
    lint()
    py("-m", "pytest", "--cov=attrition", "--cov=Api", "--cov=Interface", "--cov=Model",
       "--cov=Monitoring", "--cov-report=term")


def train() -> None:
    """Réentraîne le modèle (environ 10 à 15 minutes) et trace l'expérience dans MLflow."""
    py("Model/train.py")


def notebook() -> None:
    """Réexécute le notebook d'analyse exploratoire."""
    py("-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "Notebook/Analyse-Exploratoire.ipynb")


def up() -> None:
    """Démarre l'application et toute la surveillance dans Docker."""
    run(*COMPOSE, "up", "-d", "--build")
    print("\nInterface http://127.0.0.1:8511 · API http://127.0.0.1:8010/docs · Grafana http://127.0.0.1:3010 "
          "· Emails http://127.0.0.1:8026")


def down() -> None:
    """Arrête tous les conteneurs (les données sont conservées)."""
    run(*COMPOSE, "--profile", "outils", "down")


def logs() -> None:
    """Affiche les logs de tous les services."""
    run(*COMPOSE, "logs", "--tail", "50")


def demo() -> None:
    """Simule l'activité d'un service rétention, puis un changement de clientèle (déclenche les alertes)."""
    py("Demo/simulate.py", "--clients", "800")
    py("Demo/simulate.py", "--clients", "1500", "--drift", "--concept-drift")


def mlflow() -> None:
    """Ouvre l'interface MLflow (expériences et registre des modèles) sur http://127.0.0.1:5010."""
    py("-m", "mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db", "--port", "5010")




COMMANDS = {f.__name__: f for f in (setup, data, lint, test, train, notebook, up, down, logs, demo, mlflow)}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        print("Commandes disponibles :")
        for name, function in COMMANDS.items():
            print(f"  {name:<10} {function.__doc__.splitlines()[0]}")
        sys.exit(0 if len(sys.argv) == 1 else 1)
    COMMANDS[sys.argv[1]]()


if __name__ == "__main__":
    main()
