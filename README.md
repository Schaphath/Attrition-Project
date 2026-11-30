<div align="center">

<img src="docs/assets/logo.svg" alt="Attrition logo" width="84" height="84">

# Attrition

**Predict which customers will leave, price the retention campaign, and keep the model healthy in production.**

End-to-end, open-source MLOps: exploratory analysis → training → data & model versioning → API and
advisor UI → monitoring → email alerts → automatic champion / challenger retraining.

[![CI/CD](https://github.com/Schaphath/Attrition-Project/actions/workflows/ci_cd.yml/badge.svg)](https://github.com/Schaphath/Attrition-Project/actions/workflows/ci_cd.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-136-16A34A)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Shiny](https://img.shields.io/badge/Shiny_for_Python-447099)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)

[Version française](README.fr.md) · [Quick start](#quick-start) · [Results](#results) · [Architecture](#architecture)

<img src="docs/assets/demo.gif" alt="Demo of the advisor interface" width="88%">

</div>

> [!NOTE]
> Demonstration project trained on the public *Telco Customer Churn* dataset (IBM, 7,043 customers).
> Euro amounts rely on adjustable campaign assumptions. The user interface and code comments are in French.

## Highlights

- **Business-driven threshold.** The decision threshold maximises the profit of the retention campaign:
  on 1,409 unseen customers the model earns **€39,449**, versus **−€656** when calling everyone.
- **Explainable.** Each score comes with its SHAP factors and three concrete retention actions.
- **Fair by design.** Gender is excluded from the model, and a test checks it never changes a score.
- **Versioned.** Data with DVC, every training run and model version in the MLflow registry, SHA-256
  fingerprints checked by the API before loading a model.
- **Monitored.** Data drift (Evidently), *live* recall and precision measured from advisors' feedback,
  seven Prometheus alert rules, emails through Alertmanager.
- **Self-healing.** A drift or recall alert triggers a fair champion / challenger duel; the challenger is
  promoted only if it is better, fair and profitable.
- **Secure.** API key, strict validation, bcrypt with lockout, CSP headers, read-only non-root containers,
  Trivy scans, read-only database user for monitoring.

## Results

| ROC AUC | PR AUC | Recall | Precision | Top-10 % lift | Campaign profit (test set) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.849 | 0.670 | 81 % | 51 % | × 2.9 | **€39,449** |

<p align="center">
  <img src="docs/assets/figures/02_courbe_gain.png" alt="Campaign profit by threshold" width="49%">
  <img src="docs/assets/figures/08_shap_impact.png" alt="SHAP impact" width="44%">
</p>

Six algorithms compared with stratified cross-validation on PR AUC, Optuna tuning, calibration kept only
if it improves the Brier score, profit-maximising threshold, fairness audit (`Model/train.py`).

## Architecture

```mermaid
flowchart LR
    subgraph Build
        D[(Data · DVC)] --> NB[EDA notebook]
        D --> T[train.py]
        T --> R[(MLflow registry)]
        T --> M[Model + card · SHA-256]
        M --> CI[GitHub Actions · tests · Trivy] --> H[(Docker Hub)]
    end
    subgraph Production["docker compose"]
        U((Advisor)) --> I[Shiny UI]
        I -->|API key| A[FastAPI]
        I --> P[(PostgreSQL)]
        A --> PR[Prometheus]
        P -->|read-only| E[Evidently]
        E --> PR
        PR --> AM[Alertmanager] --> N[Notifier] --> MAIL[(Email)]
        N --> TR[Trainer · champion vs challenger]
        PR --> G[Grafana]
    end
    H -.-> Production
```

## Quick start

Requirements: Python 3.12, Git, and Docker with Compose v2 (about 8 GB of RAM for the whole stack).

```bash
git clone https://github.com/Schaphath/Attrition-Project.git
cd Attrition-Project
python tasks.py setup    # virtual env, dependencies, git hooks, data download (SHA-256 checked), .env
```

Edit `.env` and replace every `change-me`
(`python -c "import secrets; print(secrets.token_urlsafe(32))"` gives a strong value), then:

```bash
python tasks.py up       # application + monitoring in Docker (first build takes several minutes)
python tasks.py demo     # simulated traffic, advisors' feedback and a customer shift that fires the alerts
```

| Service | URL |
|---|---|
| Advisor interface (set `ALLOW_REGISTRATION=true` to create the first account) | http://127.0.0.1:8511 |
| API documentation | http://127.0.0.1:8010/docs |
| Grafana (credentials in `.env`) | http://127.0.0.1:3010 |
| Test inbox (Mailpit) | http://127.0.0.1:8026 |
| Prometheus alerts | http://127.0.0.1:9091/alerts |
| Drift reports (Evidently) | http://127.0.0.1:8086 |

`python tasks.py` lists every command: `setup`, `data`, `lint`, `test`, `train`, `notebook`, `up`, `down`,
`logs`, `demo`, `mlflow`.

## Data and model versioning

| What | Tool | How |
|---|---|---|
| Data | **DVC** | `Data/` is tracked by `Data.dvc`. After changing the data: `dvc add Data`, then commit `Data.dvc`. To share it: `dvc remote add -d storage <url>` and `dvc push`. |
| Experiments and models | **MLflow** | `python tasks.py train` logs parameters, metrics, figures, data fingerprint and git commit, and registers a new version of the `attrition` model. `python tasks.py mlflow` opens the UI on http://127.0.0.1:5010. |
| Served model | **Save_models/** | Model, SHAP explainer and model card with SHA-256 fingerprints, baked into the API image: one image tag = one model. |

## Monitoring and alerts

| Alert | Severity | Fires when… |
|---|---|---|
| `ApiIndisponible` | critical | the API has been unreachable for 1 minute |
| `ApiErreursServeur` · `ApiLente` | warning | > 5 % server errors · p95 latency > 1 s |
| `SurveillanceEnPanne` | warning | the Evidently job keeps failing |
| `DeriveDesDonnees` | warning | more than half of the monitored features drifted → **retraining** |
| `RecallReelEnBaisse` | critical | live recall below 60 % on known outcomes → **retraining** |
| `HausseClientsARisque` | warning | more than 60 % of the customers scored in the last hour should be called |

Emails land in Mailpit by default; to use a real mailbox (e.g. Gmail), see
[Monitoring/README.md](Monitoring/README.md).

| Advisor UI | Model & business dashboard | Alert email |
|---|---|---|
| ![Scoring](docs/assets/screenshots/02_nouveau_client.png) | ![Grafana](docs/assets/screenshots/07_grafana_modele.png) | ![Email](docs/assets/screenshots/09_email_alerte.png) |

## Quality and CI/CD

- `python tasks.py test`: `ruff` (with security rules) and the test suite — shared package, model quality
  gates, API, UI with a real PostgreSQL, monitoring. Database tests need the Docker stack running.
- **GitHub Actions** (`.github/workflows/ci_cd.yml`): quality → 5 images built, scanned with Trivy and
  started read-only → multi-arch publication to Docker Hub on `main` and `vX.Y.Z` tags
  (secrets `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`).
- **Dependabot** and **pre-commit** hooks (no secrets, no `.env`, no large files).

## Repository layout

```text
attrition/    shared package: schema, features, campaign economics, retention actions
Notebook/     exploratory analysis             Model/        training, champion / challenger retraining
Save_models/  served model + card (SHA-256)    Api/          FastAPI service
Interface/    Shiny for Python UI              Database/     PostgreSQL schema, read-only monitoring user
Monitoring/   Prometheus, Alertmanager, Grafana, Evidently, notifier
Tests/        test suite                       Demo/         traffic simulation
```

## License

[MIT](LICENSE) © 2026 Madiba. Dataset: *Telco Customer Churn*, IBM sample data.
