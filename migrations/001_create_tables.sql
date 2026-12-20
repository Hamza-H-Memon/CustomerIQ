CREATE TABLE customers (
    customer_id      INTEGER PRIMARY KEY,
    credit_score     INTEGER NOT NULL,
    country          TEXT NOT NULL,
    gender           TEXT NOT NULL,
    age              INTEGER NOT NULL,
    tenure           INTEGER NOT NULL,
    balance          NUMERIC(12, 2) NOT NULL,
    products_number  INTEGER NOT NULL,
    credit_card      BOOLEAN NOT NULL,
    active_member    BOOLEAN NOT NULL,
    estimated_salary NUMERIC(12, 2) NOT NULL,
    churned          BOOLEAN NOT NULL,
    split            TEXT NOT NULL CHECK (split IN ('train', 'test'))
);

CREATE TABLE model_versions (
    model_version_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name             TEXT NOT NULL,
    threshold        NUMERIC(4, 3) NOT NULL,
    fn_cost          INTEGER NOT NULL,
    fp_cost          INTEGER NOT NULL,
    trained_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE predictions (
    prediction_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id      INTEGER NOT NULL REFERENCES customers (customer_id),
    model_version_id INTEGER NOT NULL REFERENCES model_versions (model_version_id),
    churn_score      DOUBLE PRECISION NOT NULL CHECK (churn_score BETWEEN 0 AND 1),
    flagged          BOOLEAN NOT NULL,
    segment          TEXT NOT NULL,
    explanation      JSONB NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (customer_id, model_version_id)
);

CREATE INDEX idx_predictions_customer ON predictions (customer_id);
CREATE INDEX idx_predictions_segment ON predictions (segment);
