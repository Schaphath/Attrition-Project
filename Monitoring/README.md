# Surveillance, alertes par email et réentraînement

Ce dossier contient tout ce qui surveille le modèle une fois en production, prévient l'équipe
par email et remplace le modèle quand un meilleur est disponible.

```mermaid
flowchart LR
    API[API<br>/metrics] --> P[Prometheus]
    DB[(PostgreSQL<br>prédictions + issues)] -->|lecture seule| E[Evidently<br>dérive + perf. réelle]
    E -->|/metrics| P
    P -->|règles d'alerte| AM[Alertmanager]
    AM -->|webhook| N[Notifier]
    N -->|SMTP| M[(Boîte mail<br>Mailpit ou Gmail)]
    N -->|dérive / recall en baisse| T[Trainer<br>champion vs challenger]
    T -->|résultat| N
    T --> R[(MLflow<br>registre)]
    P --> G[Grafana]
    DB --> G
```

| Service | Rôle | Adresse |
|---|---|---|
| `prometheus` | Collecte les métriques, évalue les règles d'alerte | http://127.0.0.1:9091 |
| `alertmanager` | Regroupe les alertes, évite les doublons, rappelle si le problème dure | http://127.0.0.1:9094 |
| `notifier` | Met en forme et envoie les emails ; rapport hebdomadaire ; déclenche le réentraînement | réseau interne |
| `mailpit` | Boîte mail de test : tous les emails y arrivent tant qu'aucun vrai SMTP n'est configuré | http://127.0.0.1:8026 |
| `evidently` | Dérive des données et performance réelle (issues saisies par les conseillers) | http://127.0.0.1:8086 |
| `trainer` | Duel champion / challenger, à la demande ou planifié | réseau interne |
| `mlflow` | Expériences et registre des modèles (alias `champion` et `challenger`) | http://127.0.0.1:5010 |
| `grafana` | Tableaux de bord « API » et « Modèle et métier » | http://127.0.0.1:3010 |

## Les règles d'alerte

| Alerte | Gravité | Déclenchée quand… |
|---|---|---|
| `ApiIndisponible` | critique | l'API ne répond plus depuis 1 minute |
| `ApiErreursServeur` | attention | plus de 5 % d'erreurs 5xx pendant 5 minutes |
| `ApiLente` | attention | p95 de `/predict` au-delà d'une seconde pendant 10 minutes |
| `SurveillanceEnPanne` | attention | le job Evidently échoue depuis 15 minutes |
| `DeriveDesDonnees` | attention | plus de la moitié des variables surveillées ont dérivé |
| `RecallReelEnBaisse` | critique | moins de 60 % des clients partis avaient été signalés (au moins 30 issues connues) |
| `HausseClientsARisque` | attention | plus de 60 % des clients scorés dans l'heure sont à contacter (≈ 43 % habituellement) |

Une alerte envoie un email quand elle se déclenche, un rappel si elle dure (toutes les 2 h si critique,
12 h sinon), et un dernier email quand elle est résolue.

## Recevoir les emails dans une vraie boîte mail

Par défaut, les emails partent vers **Mailpit**, une boîte de test locale : rien ne sort de la machine.
Pour les recevoir vraiment, par exemple avec Gmail :

1. Activer la **validation en deux étapes** sur le compte Google.
2. Créer un **mot de passe d'application** (Compte Google, puis Sécurité, puis Mots de passe des
   applications). C'est un code de 16 lettres, différent du mot de passe du compte.
3. Dans le `.env` :

   ```ini
   SMTP_HOST=smtp.gmail.com
   SMTP_PORT=587
   SMTP_SECURITY=starttls
   SMTP_USER=votre.adresse@gmail.com
   SMTP_PASSWORD=le-mot-de-passe-d-application
   SMTP_FROM=votre.adresse@gmail.com
   ALERT_EMAIL_TO=votre.adresse@gmail.com
   REPORT_EMAIL_TO=votre.adresse@gmail.com
   ```

4. Relancer le notifier : `docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d notifier`

Le mot de passe n'est lu que par le notifier, jamais écrit dans un fichier de configuration ni dans les logs.
La connexion au serveur est chiffrée (STARTTLS, certificat vérifié).

## Commandes utiles

```bash
# Envoyer le rapport hebdomadaire tout de suite
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml exec notifier \
  python -c "from notifier import send_weekly_report; send_weekly_report()"

# Lancer un duel champion / challenger à la main
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml exec trainer \
  python retrain_service.py --once

# Voir les emails envoyés et les erreurs éventuelles
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml logs notifier
```

## Le réentraînement champion / challenger

Le modèle en production (le **champion**) n'est remplacé que si le nouveau (le **challenger**)
fait mieux sur les mêmes clients :

- le jeu d'évaluation n'a jamais été vu par le champion : jeu de test d'origine + 30 % des issues
  saisies par les conseillers ;
- le challenger s'entraîne sur le reste (entraînement d'origine + 70 % des issues) ;
- il est promu seulement s'il passe les seuils de qualité, garde un écart de recall hommes / femmes
  sous 10 points, gagne au moins 0,5 point d'AUC-PR et ne fait pas perdre plus de 2 % du gain de campagne.

Promu, il remplace les fichiers de `Save_models/` (l'ancien champion est archivé dans
`Save_models/archive/`) et reçoit l'alias `champion` dans MLflow. La mise en production passe ensuite par
la CI : les tests sont rejoués avant de publier une nouvelle image de l'API. Un humain garde donc la main
sur ce qui part en production.

## Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| Aucun email dans Mailpit | `ALERT_EMAIL_TO` vide, ou aucune alerte en cours | `docker compose … logs notifier` ; vérifier l'onglet Alerts de Prometheus |
| `SMTPAuthenticationError` dans les logs | Mot de passe du compte au lieu du mot de passe d'application | Créer un mot de passe d'application Gmail |
| Panneaux de dérive vides | Moins de `EVIDENTLY_MIN_ROWS` prédictions sur la fenêtre | Normal : lancer `python Demo/simulate.py` |
| Grafana refuse la connexion | Mot de passe changé après le premier démarrage | Le compte est créé une seule fois : `docker compose … exec grafana grafana cli admin reset-admin-password …` |
| Le monitoring ne lit pas la base | Volume créé avant l'ajout de l'utilisateur de monitoring | Relancer `Database/02_monitoring_user.sh` dans le conteneur postgres |
