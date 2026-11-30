<div align="center">

<img src="docs/assets/logo.svg" alt="Logo Attrition" width="84" height="84">

# Attrition

**Prédire les départs clients, chiffrer la campagne de rétention, surveiller le modèle en production.**

Un projet MLOps complet et open source : analyse exploratoire → entraînement → versionnage des données et
des modèles → API et interface des conseillers → surveillance → alertes par email → réentraînement
automatique champion / challenger.

[![CI/CD](https://github.com/Schaphath/Attrition-Project/actions/workflows/ci_cd.yml/badge.svg)](https://github.com/Schaphath/Attrition-Project/actions/workflows/ci_cd.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-136-16A34A)
![Licence](https://img.shields.io/badge/licence-MIT-lightgrey)

[English version](README.md) · [Démarrage rapide](#démarrage-rapide) · [Résultats](#résultats) · [Sécurité](#sécurité)

<img src="docs/assets/demo.gif" alt="Démonstration de l'interface des conseillers" width="88%">

</div>

> [!NOTE]
> Projet de démonstration, entraîné sur le jeu public *Telco Customer Churn* (IBM, 7 043 clients).
> Les montants en euros reposent sur des hypothèses de campagne réglables.

## Les points forts

- **Un seuil guidé par la rentabilité.** Le seuil de décision maximise le gain de la campagne de
  rétention : sur 1 409 clients jamais vus, le modèle rapporte **39 449 €**, contre **−656 €** en
  contactant tout le monde.
- **Explicable.** Chaque score est accompagné de ses facteurs SHAP et de trois actions de rétention.
- **Équitable.** Le genre est écarté du modèle, et un test vérifie qu'il ne change jamais un score.
- **Versionné.** Données avec DVC, chaque entraînement et chaque version du modèle dans le registre
  MLflow, empreintes SHA-256 vérifiées par l'API avant de charger un modèle.
- **Surveillé.** Dérive des données (Evidently), recall et précision *réels* mesurés grâce aux retours des
  conseillers, sept règles d'alerte Prometheus, emails via Alertmanager.
- **Il se répare.** Une alerte de dérive ou de baisse du recall lance un duel champion / challenger ;
  le challenger n'est promu que s'il est meilleur, équitable et rentable.

## Résultats

| AUC-ROC | AUC-PR | Recall | Précision | Lift top 10 % | Gain de campagne (test) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0,849 | 0,670 | 81 % | 51 % | × 2,9 | **39 449 €** |

<p align="center">
  <img src="docs/assets/figures/02_courbe_gain.png" alt="Gain de la campagne selon le seuil" width="49%">
  <img src="docs/assets/figures/08_shap_impact.png" alt="Impact SHAP des variables" width="44%">
</p>

L'analyse exploratoire est dans `Notebook/Analyse-Exploratoire.ipynb`, l'entraînement dans
`Model/train.py` : six algorithmes comparés sur l'AUC-PR, réglage Optuna, calibration, seuil maximisant
le gain, audit d'équité.

## Démarrage rapide

Prérequis : Python 3.12, Git, et Docker avec Compose v2 (environ 8 Go de RAM pour toute la stack).

```bash
git clone https://github.com/Schaphath/Attrition-Project.git
cd Attrition-Project
python tasks.py setup    # environnement, dépendances, hooks git, données (empreinte vérifiée), .env
```

Dans le `.env`, remplacer chaque `change-me`
(`python -c "import secrets; print(secrets.token_urlsafe(32))"` donne une valeur solide), puis :

```bash
python tasks.py up       # application + surveillance dans Docker (premier build : plusieurs minutes)
python tasks.py demo     # trafic simulé, retours des conseillers, changement de clientèle qui déclenche les alertes
```

| Service | Adresse |
|---|---|
| Interface des conseillers (`ALLOW_REGISTRATION=true` pour créer le premier compte) | http://127.0.0.1:8511 |
| Documentation de l'API | http://127.0.0.1:8010/docs |
| Grafana (identifiants dans le `.env`) | http://127.0.0.1:3010 |
| Boîte mail de test (Mailpit) | http://127.0.0.1:8026 |
| Alertes Prometheus | http://127.0.0.1:9091/alerts |
| Rapports de dérive (Evidently) | http://127.0.0.1:8086 |

`python tasks.py` liste toutes les commandes : `setup`, `data`, `lint`, `test`, `train`, `notebook`, `up`,
`down`, `logs`, `demo`, `mlflow`.

## Versionnage des données et des modèles

| Quoi | Outil | Comment |
|---|---|---|
| Données | **DVC** | `Data/` est suivi par `Data.dvc`. Après une modification : `dvc add Data`, puis commiter `Data.dvc`. Pour partager : `dvc remote add -d stockage <url>` puis `dvc push`. |
| Expériences et modèles | **MLflow** | `python tasks.py train` trace paramètres, métriques, figures, empreinte des données et commit git, et enregistre une nouvelle version du modèle `attrition`. `python tasks.py mlflow` ouvre l'interface sur http://127.0.0.1:5010. |
| Modèle servi | **Save_models/** | Modèle, explicateur SHAP et fiche avec empreintes SHA-256, intégrés à l'image de l'API : un tag d'image = un modèle. |

## Surveillance et alertes

| Alerte | Gravité | Déclenchée quand… |
|---|---|---|
| `ApiIndisponible` | critique | l'API ne répond plus depuis 1 minute |
| `ApiErreursServeur` · `ApiLente` | attention | plus de 5 % d'erreurs serveur · p95 au-delà d'une seconde |
| `SurveillanceEnPanne` | attention | le job Evidently échoue |
| `DeriveDesDonnees` | attention | plus de la moitié des variables ont dérivé → **réentraînement** |
| `RecallReelEnBaisse` | critique | recall réel sous 60 % sur les issues connues → **réentraînement** |
| `HausseClientsARisque` | attention | plus de 60 % des clients scorés dans l'heure sont à contacter |

Les emails arrivent dans Mailpit par défaut. Pour une vraie boîte mail (Gmail par exemple) :
[Monitoring/README.md](Monitoring/README.md).

| Interface | Tableau de bord « Modèle et métier » | Email d'alerte |
|---|---|---|
| ![Score](docs/assets/screenshots/02_nouveau_client.png) | ![Grafana](docs/assets/screenshots/07_grafana_modele.png) | ![Email](docs/assets/screenshots/09_email_alerte.png) |

## Sécurité

- **Secrets** uniquement dans le `.env`, jamais versionné (`.gitignore` + hook pre-commit) ni copié dans
  une image ; les services refusent de démarrer avec une clé absente, trop courte ou laissée à `change-me`.
- **API** : clé `X-API-Key` comparée en temps constant, empreinte SHA-256 du modèle vérifiée avant le
  chargement, validation stricte des entrées, requêtes limitées à 2 Mo, aucune donnée client dans les logs.
- **Interface** : bcrypt, blocage de 15 minutes après 5 échecs (enregistré en base), chaque conseiller ne
  voit que ses clients, requêtes SQL paramétrées, en-têtes CSP, export CSV protégé contre l'injection de formules.
- **Base** : contraintes `CHECK` sur toutes les colonnes, utilisateur de monitoring en lecture seule.
- **Conteneurs** : non-root, système de fichiers en lecture seule, aucune capacité Linux, ports limités
  à `127.0.0.1`, scan Trivy à chaque build. En production, placer un reverse proxy HTTPS devant l'interface.

## Qualité et CI/CD

- `python tasks.py test` : `ruff` et la suite de tests (paquet partagé, seuils de qualité du modèle, API,
  interface avec une vraie base PostgreSQL, surveillance). Les tests de base exigent la stack Docker démarrée.
- **GitHub Actions** (`.github/workflows/ci_cd.yml`) : qualité → 5 images construites, scannées par Trivy
  et démarrées en lecture seule → publication multi-architecture sur Docker Hub sur `main` et les tags
  `vX.Y.Z` (secrets `DOCKERHUB_USERNAME` et `DOCKERHUB_TOKEN`).

## Licence

[MIT](LICENSE) © 2026 Madiba. Données : *Telco Customer Churn*, jeu d'exemple IBM.
