"""Accès à la base PostgreSQL.

Règles suivies partout dans ce fichier :
  - toutes les requêtes sont paramétrées (%s) : aucune valeur saisie par un
    utilisateur n'est jamais collée dans le texte SQL, ce qui ferme la porte aux
    injections SQL ;
  - chaque requête qui lit ou modifie des prédictions filtre sur user_id :
    un conseiller ne voit et ne modifie que ses propres clients ;
  - les connexions viennent d'un pool, ouvert une fois au démarrage.
"""

import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import pandas as pd
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout
from settings import Settings

# Correspondance entre les noms du modèle et les noms des colonnes en base (snake_case)
COLUMN_MAP = {
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
}

OUTCOMES = ("inconnu", "parti", "resté")
MAX_HISTORY_ROWS = 500


class DatabaseUnavailable(Exception):
    """La base ne répond pas : l'interface affiche un message au lieu de planter."""


class Database:
    def __init__(self, settings: Settings):
        self.pool = ConnectionPool(
            conninfo=settings.db_conninfo,
            # connect_timeout : une adresse qui ne répond pas est abandonnée au bout de 5 s
            # au lieu de bloquer indéfiniment la connexion
            kwargs={"password": settings.db_password, "autocommit": False, "connect_timeout": 5},
            min_size=1,
            max_size=10,
            # Une base injoignable doit produire une erreur rapide, pas une page figée
            timeout=10,
            open=True,
        )

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection]:
        """Connexion issue du pool. Toute panne de la base devient une DatabaseUnavailable.

        Les erreurs liées aux données (contrainte CHECK violée, par exemple) ne sont pas
        concernées : elles signalent un vrai problème et remontent telles quelles.
        """
        try:
            with self.pool.connection() as conn:
                yield conn
        except (PoolTimeout, psycopg.OperationalError) as error:
            raise DatabaseUnavailable("La base de données est injoignable.") from error

    # ------------------------------------------------------------------
    #  Conseillers
    # ------------------------------------------------------------------
    def get_user(self, username: str) -> dict | None:
        with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT id, username, password_hash, full_name, failed_attempts, locked_until "
                "FROM users WHERE username = %s",
                (username,),
            )
            return cur.fetchone()

    def create_user(self, username: str, password_hash: str, full_name: str | None) -> bool:
        """Crée un compte. Renvoie False si l'identifiant est déjà pris."""
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (username, password_hash, full_name) VALUES (%s, %s, %s) "
                "ON CONFLICT (username) DO NOTHING",
                (username, password_hash, full_name),
            )
            return cur.rowcount == 1

    def record_failed_login(self, user_id: int, max_attempts: int, lock_minutes: int) -> None:
        """Compte un échec ; au bout de `max_attempts`, le compte est bloqué quelques minutes.

        Le calcul se fait dans une seule requête SQL : deux tentatives simultanées ne
        peuvent pas « perdre » un échec (pas de lecture puis écriture séparées).
        """
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE users
                SET failed_attempts = failed_attempts + 1,
                    locked_until = CASE
                        WHEN failed_attempts + 1 >= %s THEN now() + make_interval(mins => %s)
                        ELSE locked_until
                    END
                WHERE id = %s
                """,
                (max_attempts, lock_minutes, user_id),
            )

    def record_successful_login(self, user_id: int) -> None:
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE users SET failed_attempts = 0, locked_until = NULL, last_login_at = now() WHERE id = %s",
                (user_id,),
            )

    # ------------------------------------------------------------------
    #  Prédictions
    # ------------------------------------------------------------------
    def save_predictions(self, user_id: int, clients: pd.DataFrame, predictions: list[dict],
                         model_version: str, threshold: float, source: str) -> str | None:
        """Enregistre une ou plusieurs prédictions en une seule transaction.

        Soit tout est enregistré, soit rien : un fichier de 1 000 clients ne peut
        pas être enregistré à moitié. Renvoie l'identifiant du lot (ou None pour
        une prédiction unitaire).
        """
        batch_id = str(uuid.uuid4()) if source == "lot" else None
        db_columns = list(COLUMN_MAP.values())
        # Noms de colonnes fixes (COLUMN_MAP) ; les valeurs passent par les paramètres %s
        sql = (
            "INSERT INTO predictions (user_id, customer_id, source, batch_id, "  # noqa: S608
            + ", ".join(db_columns)
            + ", churn_probability, will_churn, risk_level, decision_threshold, model_version) VALUES ("
            + ", ".join(["%s"] * (4 + len(db_columns) + 5))
            + ")"
        )
        rows = []
        for (_, client), pred in zip(clients.iterrows(), predictions, strict=True):
            customer_id = client.get("customer_id")
            rows.append((
                user_id,
                None if pd.isna(customer_id) or customer_id == "" else str(customer_id),
                source,
                batch_id,
                *[_to_python(client[name]) for name in COLUMN_MAP],
                pred["churn_probability"],
                pred["will_churn"],
                pred["risk_level"],
                threshold,
                model_version,
            ))
        with self._connection() as conn, conn.cursor() as cur:
            cur.executemany(sql, rows)
        return batch_id

    def get_history(self, user_id: int, risk_level: str | None = None, outcome: str | None = None,
                    search: str | None = None, limit: int = MAX_HISTORY_ROWS) -> pd.DataFrame:
        """Dernières prédictions du conseiller, avec filtres facultatifs."""
        conditions = ["user_id = %s"]
        params: list = [user_id]
        if risk_level:
            conditions.append("risk_level = %s")
            params.append(risk_level)
        if outcome:
            conditions.append("outcome = %s")
            params.append(outcome)
        if search:
            # ILIKE avec un paramètre : les caractères spéciaux saisis restent du texte
            conditions.append("customer_id ILIKE %s")
            params.append(f"%{search}%")
        params.append(limit)

        # Le texte SQL n'est assemblé qu'à partir des conditions fixes ci-dessus ;
        # les valeurs saisies passent toutes par les paramètres %s.
        where = " AND ".join(conditions)
        sql = (
            "SELECT id, created_at, customer_id, source, contract, internet_service, tenure, monthly_charges, "  # noqa: S608
            "churn_probability, risk_level, will_churn, outcome, outcome_at, model_version "
            f"FROM predictions WHERE {where} ORDER BY created_at DESC, id DESC LIMIT %s"
        )
        with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return pd.DataFrame(cur.fetchall())

    def set_outcome(self, user_id: int, prediction_ids: Iterable[int], outcome: str) -> int:
        """Enregistre le retour terrain. Ne touche qu'aux prédictions du conseiller connecté."""
        if outcome not in OUTCOMES:
            raise ValueError(f"Retour inconnu : {outcome}")
        ids = [int(i) for i in prediction_ids]
        if not ids:
            return 0
        with self._connection() as conn, conn.cursor() as cur:
            if outcome == "inconnu":
                cur.execute(
                    "UPDATE predictions SET outcome = 'inconnu', outcome_by = NULL, outcome_at = NULL "
                    "WHERE user_id = %s AND id = ANY(%s)",
                    (user_id, ids),
                )
            else:
                cur.execute(
                    "UPDATE predictions SET outcome = %s, outcome_by = %s, outcome_at = now() "
                    "WHERE user_id = %s AND id = ANY(%s)",
                    (outcome, user_id, user_id, ids),
                )
            return cur.rowcount

    def get_portfolio(self, user_id: int) -> pd.DataFrame:
        """Clients actuels du conseiller pour le simulateur de campagne.

        Pour chaque client, on garde la prédiction la plus récente (un client scoré
        plusieurs fois ne doit compter qu'une fois), et seulement ceux dont on ne
        connaît pas encore l'issue. Les prédictions sans identifiant client sont
        gardées telles quelles.
        """
        sql = """
            SELECT DISTINCT ON (COALESCE(customer_id, id::text))
                   id, customer_id, churn_probability, monthly_charges, created_at
            FROM predictions
            WHERE user_id = %s AND outcome = 'inconnu'
            ORDER BY COALESCE(customer_id, id::text), created_at DESC
        """
        with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, (user_id,))
            df = pd.DataFrame(cur.fetchall())
        if not df.empty:
            df["monthly_charges"] = df["monthly_charges"].astype(float)
        return df

    def get_feedback_stats(self, user_id: int) -> dict:
        """Performance réelle du modèle sur les clients dont le conseiller a saisi l'issue."""
        sql = """
            SELECT count(*)                                              AS total,
                   count(*) FILTER (WHERE outcome <> 'inconnu')          AS avec_retour,
                   count(*) FILTER (WHERE outcome = 'parti')             AS partis,
                   count(*) FILTER (WHERE outcome = 'parti' AND will_churn)     AS partis_reperes,
                   count(*) FILTER (WHERE outcome <> 'inconnu' AND will_churn)  AS alertes_avec_retour
            FROM predictions WHERE user_id = %s
        """
        with self._connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, (user_id,))
            stats = cur.fetchone()
        stats["recall_reel"] = stats["partis_reperes"] / stats["partis"] if stats["partis"] else None
        stats["precision_reelle"] = (
            stats["partis_reperes"] / stats["alertes_avec_retour"] if stats["alertes_avec_retour"] else None
        )
        return stats


def _to_python(value):
    """Convertit les types numpy (int64, float64…) en types Python natifs, que psycopg sait envoyer."""
    return value.item() if hasattr(value, "item") else value
