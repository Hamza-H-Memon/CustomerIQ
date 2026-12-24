import os
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from api.main import app

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")

PAYLOAD_FIELDS = ["credit_score", "country", "gender", "age", "tenure", "balance",
                  "products_number", "credit_card", "active_member", "estimated_salary"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def stored(client):
    return client.get("/customers/15634551").json()


@pytest.fixture
def payload(stored):
    return {k: stored[k] for k in PAYLOAD_FIELDS}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "database": "up"}


def test_summary_matches_phase_5_cost(client):
    body = client.get("/summary").json()
    assert body["total_cost"] == 125310
    assert body["flagged"] == 282
    assert body["churners_caught"] + body["missed_churners"] == body["actual_churners"]


def test_customer_filters(client):
    assert client.get("/customers").json()["total"] == 2000
    assert client.get("/customers?flagged=true").json()["total"] == 282
    assert client.get("/customers?segment=Germany&flagged=true").json()["total"] == 131


def test_limit_is_capped(client):
    assert client.get("/customers?limit=500").status_code == 422


def test_unknown_customer_is_404(client):
    assert client.get("/customers/999").status_code == 404


def test_predict_reproduces_stored_prediction(client, stored, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    live = r.json()
    assert live["churn_score"] == pytest.approx(stored["churn_score"], abs=1e-9)
    assert live["flagged"] == stored["flagged"]
    assert live["segment"] == stored["segment"]
    old = {c["feature"]: c["contribution"] for c in stored["explanation"]["contributions"]}
    new = {c["feature"]: c["contribution"] for c in live["explanation"]["contributions"]}
    assert old.keys() == new.keys()
    for feature in old:
        assert abs(old[feature] - new[feature]) <= 1.5e-4


@pytest.mark.parametrize("change", [
    {"country": "Italy"},
    {"gender": "Other"},
    {"age": 5},
    {"products_number": 7},
    {"balance": -1},
    {"churn": 1},
])
def test_predict_rejects_bad_input(client, payload, change):
    payload.update(change)
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_missing_field(client, payload):
    del payload["age"]
    assert client.post("/predict", json=payload).status_code == 422


def test_api_credentials_cannot_write():
    with psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["API_DB_USER"],
        password=os.environ["API_DB_PASSWORD"],
    ) as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM predictions WHERE false")
        conn.rollback()