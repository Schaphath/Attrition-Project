"""Commandes du projet, identiques sous Windows, Linux et Mac.

    python tasks.py            # liste des commandes
    python tasks.py setup      # .venv, dépendances, hooks, données
    python tasks.py train      # rejoue la chaîne DVC puis envoie les résultats sur DagsHub
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
BIN = VENV / ("Scripts" if sys.platform == "win32" else "bin")
PYTHON = BIN / ("python.exe" if sys.platform == "win32" else "python")
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.monitoring.yml"]
REQUIREMENTS = [
    "notebooks/requirements_notebook.txt",  # inclut training/requirements_train.txt
    "api/requirements_api.txt",
    "interface/requirements_interface.txt",
    "requirements_dev.txt",
]


def run(*command: str) -> None:
    print("→", " ".join(command))
    if subprocess.run(command, cwd=ROOT, check=False).returncode:  # noqa: S603 - commandes fixes
        sys.exit(1)


def py(*args: str) -> None:
    run(str(PYTHON), *args)


def setup() -> None:
    """Crée .venv, installe les dépendances et les hooks, récupère les données."""
    if not PYTHON.exists():
        run(sys.executable, "-m", "venv", str(VENV))
    py("-m", "pip", "install", "--upgrade", "pip")
    for requirements in REQUIREMENTS:
        py("-m", "pip", "install", "-r", requirements)
    py("-m", "pip", "install", "--no-deps", "-e", ".")
    py("-m", "pre_commit", "install")
    if not (ROOT / ".env").exists():
        shutil.copy(ROOT / ".env.example", ROOT / ".env")
        print(".env créé : remplacer chaque « change-me » et renseigner le jeton DagsHub.")
    data()


def data() -> None:
    """Télécharge depuis DagsHub les données, modèles et figures de la version courante (dvc pull)."""
    run(str(BIN / "dvc"), "pull")


def train() -> None:
    """Rejoue les étapes DVC modifiées (prepare, train) puis pousse les sorties sur DagsHub."""
    run(str(BIN / "dvc"), "repro")
    run(str(BIN / "dvc"), "push")


def lint() -> None:
    """Contrôle du style et des règles de sécurité (ruff)."""
    py("-m", "ruff", "check", ".")


def test() -> None:
    """Lint puis tests avec couverture."""
    lint()
    py("-m", "pytest", "--cov=attrition", "--cov=api", "--cov=interface", "--cov=training",
       "--cov=monitoring", "--cov-report=term")


def notebook() -> None:
    """Réexécute le notebook d'analyse exploratoire."""
    py("-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "notebooks/Analyse-Exploratoire.ipynb")


def up() -> None:
    """Démarre l'application et la surveillance dans Docker."""
    run(*COMPOSE, "up", "-d", "--build")
    print("\nInterface http://127.0.0.1:8511 · API http://127.0.0.1:8010/docs · Grafana http://127.0.0.1:3010 "
          "· Emails http://127.0.0.1:8026")


def down() -> None:
    """Arrête les conteneurs (les volumes sont conservés)."""
    run(*COMPOSE, "--profile", "outils", "down")


def logs() -> None:
    """Derniers logs de tous les services."""
    run(*COMPOSE, "logs", "--tail", "50")


def demo() -> None:
    """Simule l'activité d'un service rétention puis un changement de clientèle (déclenche les alertes)."""
    py("demo/simulate.py", "--clients", "800")
    py("demo/simulate.py", "--clients", "1500", "--drift", "--concept-drift")


COMMANDS = {f.__name__: f for f in (setup, data, train, lint, test, notebook, up, down, logs, demo)}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        for name, function in COMMANDS.items():
            print(f"  {name:<10} {function.__doc__.splitlines()[0]}")
        sys.exit(0 if len(sys.argv) == 1 else 1)
    COMMANDS[sys.argv[1]]()


if __name__ == "__main__":
    main()
