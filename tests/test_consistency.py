import os
from pathlib import Path

import pandas as pd
import psycopg
import pytest
from dotenv import load_dotenv
from psycopg.rows import dict_row

from api.scoring import Scorer

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")

RAW_COLUMNS = ["credit_score", "country", "gender", "age", "tenure", "balance",
               "products_number", "credit_card", "active_member", "estimated_salary"]

STORED_SQL = """
SELECT c.customer_id, c.credit_score, c.country, c.gender, c.age, c.tenure,
       c.balance::float AS balance, c.products_number, c.credit_card,
       c.active_member, c.estimated_salary::float AS estimated_salary,
       p.churn_score, p.flagged, p.segment, p.explanation
FROM predictions p
JOIN customers c USING (customer_id)
WHERE p.model_version_id = (SELECT MAX(model_version_id) FROM model_versions)
ORDER BY c.customer_id
"""


@pytest.fixture(scope="module")
def stored():
    with psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        row_factory=dict_row,
    ) as conn:
        return conn.execute(STORED_SQL).fetchall()


@pytest.fixture(scope="module")
def rescored(stored):
    raw = pd.DataFrame(stored)[RAW_COLUMNS]
    return Scorer().score(raw)


def test_every_test_customer_is_stored(stored):
    assert len(stored) == 2000


def test_scores_match(stored, rescored):
    worst = max(abs(s["churn_score"] - r["churn_score"]) for s, r in zip(stored, rescored))
    assert worst < 1e-9, f"largest score difference: {worst}"


def test_flags_and_segments_match(stored, rescored):
    wrong = [
        s["customer_id"] for s, r in zip(stored, rescored)
        if s["flagged"] != r["flagged"] or s["segment"] != r["segment"]
    ]
    assert not wrong, f"{len(wrong)} customers differ, first few: {wrong[:5]}"


def test_explanations_match(stored, rescored):
    problems = []
    for s, r in zip(stored, rescored):
        a, b = s["explanation"], r["explanation"]
        if abs(a["base_value"] - b["base_value"]) > 1.5e-4:
            problems.append((s["customer_id"], "base_value"))
            continue
        old = {c["feature"]: c for c in a["contributions"]}
        new = {c["feature"]: c for c in b["contributions"]}
        if old.keys() != new.keys():
            problems.append((s["customer_id"], "features"))
            continue
        for f in old:
            same_contribution = abs(old[f]["contribution"] - new[f]["contribution"]) <= 1.5e-4
            same_value = old[f]["value"] == pytest.approx(new[f]["value"])
            if not (same_contribution and same_value):
                problems.append((s["customer_id"], f))
                break
    assert not problems, f"{len(problems)} explanations differ, first few: {problems[:5]}"