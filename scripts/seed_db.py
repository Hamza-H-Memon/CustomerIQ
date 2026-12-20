import json
import os
from pathlib import Path

import joblib
import pandas as pd
import psycopg
import shap
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "artifacts" / "models"

load_dotenv(ROOT / ".env")


def connect():
    return psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    )


def native(v):
    """Turn a NumPy scalar into a plain Python value so it can be stored as JSON."""
    return v.item() if hasattr(v, "item") else v


def load_customers() -> pd.DataFrame:
    """Raw customers plus a train/test column, matched to the saved splits by row position."""
    raw = pd.read_csv(DATA_DIR / "raw_churn_data.csv")
    train_idx = pd.read_parquet(DATA_DIR / "X_train.parquet").index
    test_idx = pd.read_parquet(DATA_DIR / "X_test.parquet").index

    # Every raw row must belong to exactly one split.
    assert len(train_idx) + len(test_idx) == len(raw)
    assert set(train_idx).isdisjoint(test_idx)

    raw["split"] = "train"
    raw.loc[test_idx, "split"] = "test"
    raw["credit_card"] = raw["credit_card"].astype(bool)
    raw["active_member"] = raw["active_member"].astype(bool)
    raw["churned"] = raw["churn"].astype(bool)
    return raw


def load_artifacts():
    with open(MODEL_DIR / "model_config.json") as f:
        cfg = json.load(f)
    model = joblib.load(MODEL_DIR / "churn_model.joblib")
    seg = joblib.load(MODEL_DIR / "segmentation.joblib")
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")[cfg["feature_names"]]
    return cfg, model, seg, X_test


def score_test_customers(cfg, model, seg, X_test) -> pd.DataFrame:
    """Churn score, flag and segment for each test customer."""
    raw = pd.read_csv(DATA_DIR / "raw_churn_data.csv")
    scores = model.predict_proba(X_test)[:, 1]
    Z = seg["scaler"].transform(X_test[seg["features"]])
    segment_ids = seg["kmeans"].predict(Z)

    return pd.DataFrame(
        {
            "customer_id": raw.loc[X_test.index, "customer_id"].values,
            "churn_score": scores,
            "flagged": scores >= cfg["threshold"],
            "segment": pd.Series(segment_ids).map(seg["segment_names"]).values,
        },
        index=X_test.index,
    )


def build_explanations(model, X_test, scores) -> list[dict]:
    """One SHAP explanation per test customer, biggest contributions first."""
    explainer = shap.TreeExplainer(model)
    features = list(X_test.columns)
    explanations = []
    max_error = 0.0

    for start in range(0, len(X_test), 500):
        chunk = X_test.iloc[start:start + 500]
        sv = explainer(chunk)
        contrib = sv.values[:, :, 1]
        base = sv.base_values[:, 1]
        records = chunk.to_dict("records")

        for i, rec in enumerate(records):
            error = abs(base[i] + contrib[i].sum() - scores[start + i])
            max_error = max(max_error, float(error))
            items = [
                {"feature": f, "value": native(rec[f]),
                 "contribution": round(float(contrib[i, j]), 4)}
                for j, f in enumerate(features)
            ]
            items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
            explanations.append({"base_value": round(float(base[i]), 4),
                                 "contributions": items})
        print(f"explained {min(start + 500, len(X_test))}/{len(X_test)}")

    print("max additivity error:", max_error)
    assert max_error < 1e-6, "explanations do not add up to the scores"
    return explanations


def seed_customers(conn, customers: pd.DataFrame) -> None:
    cols = ["customer_id", "credit_score", "country", "gender", "age", "tenure",
            "balance", "products_number", "credit_card", "active_member",
            "estimated_salary", "churned", "split"]
    placeholders = ", ".join(f"%({c})s" for c in cols)
    sql = f"INSERT INTO customers ({', '.join(cols)}) VALUES ({placeholders})"
    with conn.cursor() as cur:
        cur.executemany(sql, customers[cols].to_dict("records"))
    print(f"customers inserted: {len(customers)}")


def seed_model_version(conn, cfg) -> int:
    row = conn.execute(
        "INSERT INTO model_versions (name, threshold, fn_cost, fp_cost) "
        "VALUES (%s, %s, %s, %s) RETURNING model_version_id",
        ("random_forest_v1", cfg["threshold"], cfg["fn_cost"], cfg["fp_cost"]),
    ).fetchone()
    print(f"model version id: {row[0]}")
    return row[0]


def seed_predictions(conn, scored, explanations, model_version_id) -> None:
    rows = [
        {
            "customer_id": int(cid),
            "model_version_id": model_version_id,
            "churn_score": float(score),
            "flagged": bool(flag),
            "segment": segment,
            "explanation": Jsonb(expl),
        }
        for cid, score, flag, segment, expl in zip(
            scored["customer_id"], scored["churn_score"], scored["flagged"],
            scored["segment"], explanations)
    ]
    sql = (
        "INSERT INTO predictions "
        "(customer_id, model_version_id, churn_score, flagged, segment, explanation) "
        "VALUES (%(customer_id)s, %(model_version_id)s, %(churn_score)s, "
        "%(flagged)s, %(segment)s, %(explanation)s)"
    )
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    print(f"predictions inserted: {len(rows)}")


def main():
    # Do all the slow work first, so a failure leaves the database untouched.
    customers = load_customers()
    cfg, model, seg, X_test = load_artifacts()
    scored = score_test_customers(cfg, model, seg, X_test)
    print("flagged test customers:", int(scored["flagged"].sum()))
    explanations = build_explanations(model, X_test, scored["churn_score"].values)

    with connect() as conn:
        conn.execute("TRUNCATE predictions, customers, model_versions RESTART IDENTITY")
        seed_customers(conn, customers)
        model_version_id = seed_model_version(conn, cfg)
        seed_predictions(conn, scored, explanations, model_version_id)


if __name__ == "__main__":
    main()