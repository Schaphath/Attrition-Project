#!/bin/sh
# ---------------------------------------------------------------------------
#  Utilisateur PostgreSQL en LECTURE SEULE pour le monitoring
#  (Grafana, job Evidently, rapport hebdomadaire, réentraînement).
#
#  Exécuté automatiquement par l'image postgres, une seule fois, à la création
#  du volume de données (après schema.sql). Le monitoring ne lit que la table
#  predictions : il n'a jamais accès aux comptes ni aux empreintes de mots de passe.
#
#  Le mot de passe vient de la variable MONITORING_DB_PASSWORD (fichier .env) :
#  il est passé à psql comme variable, jamais écrit dans un fichier.
# ---------------------------------------------------------------------------
set -eu

if [ -z "${MONITORING_DB_USER:-}" ] || [ -z "${MONITORING_DB_PASSWORD:-}" ]; then
    echo "MONITORING_DB_USER ou MONITORING_DB_PASSWORD absent : utilisateur de monitoring non créé." >&2
    exit 0
fi

psql -v ON_ERROR_STOP=1 \
     --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v ro_user="$MONITORING_DB_USER" -v ro_password="$MONITORING_DB_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE %I LOGIN', :'ro_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'ro_user')
\gexec

ALTER ROLE :"ro_user" WITH LOGIN PASSWORD :'ro_password';
-- Même si une requête tentait d'écrire, la session refuserait
ALTER ROLE :"ro_user" SET default_transaction_read_only = on;

SELECT format('GRANT CONNECT ON DATABASE %I TO %I', current_database(), :'ro_user')
\gexec
GRANT USAGE ON SCHEMA public TO :"ro_user";
GRANT SELECT ON predictions TO :"ro_user";
SQL

echo "Utilisateur de monitoring en lecture seule créé : $MONITORING_DB_USER"
