# Journal des versions

Le format suit [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) et la numérotation
[Semantic Versioning](https://semver.org/lang/fr/).

## [2.0.0] - 2026-11-30

Première version publique du projet.

### Ajouté

- Analyse exploratoire approfondie (IV, V de Cramér, analyse de survie, variables testées).
- Entraînement : 6 algorithmes, Optuna, calibration, seuil choisi par la rentabilité, SHAP, contrôle
  d'équité, suivi MLflow, empreintes SHA-256.
- API FastAPI sécurisée : score, lot avec bilan de campagne, explications et actions de rétention.
- Interface Shiny for Python : comptes conseillers, import CSV, historique et retour terrain, simulateur de campagne.
- Stack Docker durcie, surveillance Prometheus / Grafana / Evidently, alertes par
  email, réentraînement champion / challenger automatique.
- CI/CD GitHub Actions (tests, Trivy, test de démarrage, publication multi-architecture),
  Dependabot, pre-commit.
