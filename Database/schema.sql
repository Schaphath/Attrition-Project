-- =====================================================================
--  Schéma PostgreSQL du projet Attrition (v2.0.0)
--
--  Exécuté automatiquement par l'image postgres à la création du volume.
--  Les bornes et modalités des colonnes reprennent celles de attrition/schema.py :
--  la base est la troisième ligne de défense, après l'interface et l'API.
--  Si une règle change là-bas, elle doit changer ici aussi (un test le vérifie).
-- =====================================================================

-- ---------------------------------------------------------------------
--  1. Les conseillers
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id               BIGSERIAL PRIMARY KEY,
    -- En minuscules uniquement : « Martin » et « martin » ne peuvent pas coexister
    username         VARCHAR(30)  NOT NULL
        CONSTRAINT uq_users_username UNIQUE
        CONSTRAINT chk_username_format CHECK (username ~ '^[a-z0-9_.-]{3,30}$'),
    -- Empreinte bcrypt, jamais le mot de passe
    password_hash    VARCHAR(255) NOT NULL,
    full_name        VARCHAR(100),
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login_at    TIMESTAMPTZ,

    -- Protection contre la force brute. Stockée en base (et non en mémoire) pour
    -- résister à un redémarrage et fonctionner avec plusieurs copies de l'interface.
    failed_attempts  INTEGER      NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
    locked_until     TIMESTAMPTZ
);

-- ---------------------------------------------------------------------
--  2. Les prédictions
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    id                 BIGSERIAL PRIMARY KEY,

    -- Conseiller qui a demandé la prédiction. RESTRICT : on ne perd jamais l'historique.
    user_id            BIGINT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,

    -- Identifiant client pseudonymisé (jamais de nom ni d'email), même format que l'API
    customer_id        VARCHAR(50)
        CONSTRAINT chk_customer_id CHECK (customer_id IS NULL OR customer_id ~ '^[A-Za-z0-9_-]{1,50}$'),

    -- Origine : saisie d'un client ou fichier importé (les lignes d'un même fichier partagent un batch_id)
    source             VARCHAR(10) NOT NULL DEFAULT 'unitaire'
        CONSTRAINT chk_source CHECK (source IN ('unitaire', 'lot')),
    batch_id           UUID,

    -- Le profil du client au moment de la prédiction (indispensable pour mesurer la dérive)
    gender             VARCHAR(6)  NOT NULL CHECK (gender IN ('Female', 'Male')),
    senior_citizen     SMALLINT    NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner            VARCHAR(3)  NOT NULL CHECK (partner IN ('No', 'Yes')),
    dependents         VARCHAR(3)  NOT NULL CHECK (dependents IN ('No', 'Yes')),
    tenure             SMALLINT    NOT NULL CHECK (tenure BETWEEN 0 AND 120),
    phone_service      VARCHAR(3)  NOT NULL CHECK (phone_service IN ('No', 'Yes')),
    multiple_lines     VARCHAR(20) NOT NULL CHECK (multiple_lines IN ('No', 'No phone service', 'Yes')),
    internet_service   VARCHAR(12) NOT NULL CHECK (internet_service IN ('DSL', 'Fiber optic', 'No')),
    online_security    VARCHAR(20) NOT NULL CHECK (online_security IN ('No', 'No internet service', 'Yes')),
    online_backup      VARCHAR(20) NOT NULL CHECK (online_backup IN ('No', 'No internet service', 'Yes')),
    device_protection  VARCHAR(20) NOT NULL CHECK (device_protection IN ('No', 'No internet service', 'Yes')),
    tech_support       VARCHAR(20) NOT NULL CHECK (tech_support IN ('No', 'No internet service', 'Yes')),
    streaming_tv       VARCHAR(20) NOT NULL CHECK (streaming_tv IN ('No', 'No internet service', 'Yes')),
    streaming_movies   VARCHAR(20) NOT NULL CHECK (streaming_movies IN ('No', 'No internet service', 'Yes')),
    contract           VARCHAR(15) NOT NULL CHECK (contract IN ('Month-to-month', 'One year', 'Two year')),
    paperless_billing  VARCHAR(3)  NOT NULL CHECK (paperless_billing IN ('No', 'Yes')),
    payment_method     VARCHAR(30) NOT NULL CHECK (payment_method IN (
        'Bank transfer (automatic)', 'Credit card (automatic)', 'Electronic check', 'Mailed check')),
    monthly_charges    NUMERIC(7, 2) NOT NULL CHECK (monthly_charges BETWEEN 10 AND 250),
    total_charges      NUMERIC(9, 2) NOT NULL CHECK (total_charges BETWEEN 0 AND 30000),

    -- Ce que le modèle a répondu
    churn_probability  DOUBLE PRECISION NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    will_churn         BOOLEAN     NOT NULL,
    risk_level         VARCHAR(7)  NOT NULL CHECK (risk_level IN ('faible', 'modéré', 'élevé')),
    decision_threshold DOUBLE PRECISION NOT NULL CHECK (decision_threshold BETWEEN 0 AND 1),
    -- Sans la version, impossible de comparer deux modèles ou de retrouver l'origine d'une erreur
    model_version      VARCHAR(20) NOT NULL,

    -- Retour terrain : ce qui s'est réellement passé, saisi plus tard par le conseiller.
    -- C'est la vérité terrain qui permet de mesurer la performance RÉELLE du modèle.
    outcome            VARCHAR(8)  NOT NULL DEFAULT 'inconnu'
        CONSTRAINT chk_outcome CHECK (outcome IN ('inconnu', 'parti', 'resté')),
    outcome_by         BIGINT REFERENCES users(id) ON DELETE RESTRICT,
    outcome_at         TIMESTAMPTZ,
    -- Un retour sans auteur ni date ne vaut rien : les trois champs vont ensemble
    CONSTRAINT chk_outcome_complete CHECK (
        (outcome = 'inconnu' AND outcome_by IS NULL AND outcome_at IS NULL)
        OR (outcome <> 'inconnu' AND outcome_by IS NOT NULL AND outcome_at IS NOT NULL)
    ),

    created_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------------------
--  3. Index
-- ---------------------------------------------------------------------
-- Historique d'un conseiller trié par date : la requête principale de l'interface
CREATE INDEX IF NOT EXISTS idx_predictions_user_date ON predictions (user_id, created_at DESC);

-- Recherche d'un client chez un conseiller
CREATE INDEX IF NOT EXISTS idx_predictions_user_customer ON predictions (user_id, customer_id);

-- Prédictions dont on attend encore le retour terrain (suivi de performance)
CREATE INDEX IF NOT EXISTS idx_predictions_outcome_pending
    ON predictions (created_at DESC) WHERE outcome = 'inconnu';

-- Fenêtre glissante utilisée par le monitoring (dérive des données)
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (created_at DESC);
