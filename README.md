<div align="center">

<img src="docs/assets/logo.svg" alt="Attrition logo" width="84" height="84">

# Attrition

**Predict which customers will leave, price the retention campaign, and keep the model healthy in production.**

End-to-end, open-source MLOps: exploratory analysis → training → data & model versioning → API and
advisor UI → monitoring → email alerts → automatic champion / challenger retraining.

[![CI/CD](https://github.com/Schaphath/Attrition-Project/actions/workflows/ci_cd.yml/badge.svg)](https://github.com/Schaphath/Attrition-Project/actions/workflows/ci_cd.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-137-16A34A)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Shiny](https://img.shields.io/badge/Shiny_for_Python-447099)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)

[Quick start](#quick-start) · [Results](#results) · [Architecture](#architecture)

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
- **Reproducible and versioned.** A DVC pipeline (`prepare → train`) rebuilds data, model and figures;
  everything is stored on DagsHub. The winning model is logged to MLflow on DagsHub with the `champion`
  alias, and the API checks SHA-256 fingerprints before loading it.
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
if it improves the Brier score, profit-maximising threshold, fairness audit (`training/`).

## Architecture

```mermaid
flowchart LR
    subgraph Build["Build · dvc repro"]
        RAW[(data/raw)] --> PREP[prepare] --> CLEAN[(data/processed)]
        CLEAN --> T[train] --> M[models/ + reports/figures]
        RAW & CLEAN & M -.dvc push.-> DH[(DagsHub storage)]
        T -.winner.-> R[(MLflow on DagsHub · champion)]
        M --> CI[GitHub Actions · dvc pull · tests · Trivy] --> H[(Docker Hub)]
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
python tasks.py setup    # virtual env, dependencies, git hooks, .env, then dvc pull (data + model)
```

`dvc pull` needs DagsHub credentials (DagsHub > Settings > Tokens):

```bash
dvc remote modify origin --local access_key_id <token>
dvc remote modify origin --local secret_access_key <token>
```

Edit `.env`: replace every `change-me` (`python -c "import secrets; print(secrets.token_urlsafe(32))"`
gives a strong value) and put the same token in `MLFLOW_TRACKING_PASSWORD`. Then:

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

`python tasks.py` lists every command: `setup`, `data`, `train`, `lint`, `test`, `notebook`, `up`, `down`,
`logs`, `demo`.

## Data and model lifecycle

```text
data/raw ──prepare──▶ data/processed ──train──▶ models/ + reports/figures ──▶ API image
   │                       │                        │            └──▶ MLflow (DagsHub): run + model, alias champion
   └───────────────────────┴────────────────────────┴──▶ DVC remote (DagsHub)
production: predictions + advisors' outcomes (PostgreSQL) ──▶ Evidently ──▶ alert ──▶ retraining duel
```

| Step | Command | Tracked by |
|---|---|---|
| Get the current data, model and figures | `python tasks.py data` (`dvc pull`) | `data/raw.dvc`, `dvc.lock` |
| Rebuild what changed and publish it | `python tasks.py train` (`dvc repro` + `dvc push`) | DVC; the winner is logged to MLflow |
| Change a training parameter | edit `attrition/config.py` (`TEST_SIZE`, `N_TRIALS`, `QUALITY_GATES`…) | `dvc params diff` |
| Compare with the previous model | `dvc metrics diff` | `models/attrition_pipeline.json` |
| Champion / challenger duel | `docker compose … trainer` or `python -m training.retrain_service --once` | MLflow run with feedback data, alias `champion` or `challenger` |

After a promoted challenger, version it with `dvc commit && dvc push`, then commit `dvc.lock`.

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
[monitoring/README.md](monitoring/README.md).

| Advisor UI | Model & business dashboard | Alert email |
|---|---|---|
| ![Scoring](docs/assets/screenshots/02_nouveau_client.png) | ![Grafana](docs/assets/screenshots/07_grafana_modele.png) | ![Email](docs/assets/screenshots/09_email_alerte.png) |

## Quality and CI/CD

- `python tasks.py test`: `ruff` (with security rules) and the test suite — shared package, model quality
  gates, API, UI with a real PostgreSQL, monitoring. Database tests need the Docker stack running.
- **GitHub Actions** (`.github/workflows/ci_cd.yml`): `dvc pull` → quality → 5 images built, scanned with
  Trivy and started read-only → multi-arch publication to Docker Hub on `main` and `vX.Y.Z` tags
  (secrets `DAGSHUB_TOKEN`, `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`).
- **Dependabot** and **pre-commit** hooks (no secrets, no `.env`, no large files).

## Repository layout

```text
attrition/    shared package: config, schema, features, campaign economics, retention actions
data/         raw/ (DVC) and processed/ (pipeline output)      dvc.yaml   the reproducible pipeline
training/     prepare, selection, evaluation, figures, MLflow tracking, champion / challenger retraining
models/       served model + card (SHA-256, DVC)               reports/   evaluation figures (DVC)
notebooks/    exploratory analysis                             api/       FastAPI service
interface/    Shiny for Python UI                              database/  PostgreSQL schema
monitoring/   Prometheus, Alertmanager, Grafana, Evidently, notifier
tests/        test suite                                       demo/      traffic simulation
docs/         README assets and project presentation
```

## License

[MIT](LICENSE) © 2026 Madiba. Dataset: *Telco Customer Churn*, IBM sample data.
