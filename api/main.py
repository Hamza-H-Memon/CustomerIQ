from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from psycopg import Connection

from api.db import get_conn, make_pool
from api.schemas import (
    CustomerDetail,
    CustomerInput,
    CustomerPage,
    PredictionResult,
    SegmentStats,
    Summary,
)
from api.scoring import Scorer

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = make_pool()
    app.state.pool.open(wait=True, timeout=10)
    app.state.scorer = Scorer()
    yield
    app.state.pool.close()


app = FastAPI(title="CustomerIQ API", lifespan=lifespan)

SEGMENTS_SQL = """
SELECT p.segment,
       COUNT(*) AS customers,
       SUM(p.flagged::int) AS flagged,
       AVG(c.churned::int)::float AS churn_rate,
       AVG(p.churn_score) AS avg_score
FROM predictions p
JOIN customers c USING (customer_id)
WHERE p.model_version_id = (SELECT MAX(model_version_id) FROM model_versions)
GROUP BY p.segment
ORDER BY p.segment
"""

SUMMARY_SQL = """
SELECT m.model_version_id,
       m.name AS model_name,
       m.threshold::float AS threshold,
       COUNT(*) AS scored_customers,
       SUM(p.flagged::int) AS flagged,
       SUM(c.churned::int) AS actual_churners,
       SUM((c.churned AND p.flagged)::int) AS churners_caught,
       SUM((c.churned AND NOT p.flagged)::int) AS missed_churners,
       SUM((NOT c.churned AND p.flagged)::int) AS false_alarms,
       SUM(CASE WHEN c.churned AND NOT p.flagged THEN m.fn_cost
                WHEN NOT c.churned AND p.flagged THEN m.fp_cost
                ELSE 0 END) AS total_cost
FROM predictions p
JOIN customers c USING (customer_id)
JOIN model_versions m USING (model_version_id)
WHERE m.model_version_id = (SELECT MAX(model_version_id) FROM model_versions)
GROUP BY m.model_version_id, m.name, m.threshold
"""

FILTERS = """
WHERE p.model_version_id = (SELECT MAX(model_version_id) FROM model_versions)
  AND (%(segment)s::text IS NULL OR p.segment = %(segment)s::text)
  AND (%(flagged)s::boolean IS NULL OR p.flagged = %(flagged)s::boolean)
"""

COUNT_SQL = "SELECT COUNT(*) AS total FROM predictions p" + FILTERS

CUSTOMERS_SQL = (
    """
SELECT c.customer_id, c.country, c.age, c.balance::float AS balance,
       c.products_number, c.active_member, c.churned,
       p.churn_score, p.flagged, p.segment
FROM predictions p
JOIN customers c USING (customer_id)
"""
    + FILTERS
    + """
ORDER BY p.churn_score DESC, c.customer_id
LIMIT %(limit)s OFFSET %(offset)s
"""
)

DETAIL_SQL = """
SELECT c.customer_id, c.credit_score, c.country, c.gender, c.age, c.tenure,
       c.balance::float AS balance, c.products_number, c.credit_card,
       c.active_member, c.estimated_salary::float AS estimated_salary,
       c.churned, c.split,
       p.churn_score, p.flagged, p.segment, p.explanation
FROM predictions p
JOIN customers c USING (customer_id)
WHERE c.customer_id = %s
  AND p.model_version_id = (SELECT MAX(model_version_id) FROM model_versions)
"""


@app.get("/health")
def health(request: Request):
    try:
        with request.app.state.pool.connection() as conn:
            conn.execute("SELECT 1")
    except Exception:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok", "database": "up"}


@app.get("/segments", response_model=list[SegmentStats])
def segments(conn: Connection = Depends(get_conn)):
    return conn.execute(SEGMENTS_SQL).fetchall()


@app.get("/summary", response_model=Summary)
def summary(conn: Connection = Depends(get_conn)):
    row = conn.execute(SUMMARY_SQL).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no predictions found")
    return row


@app.get("/customers", response_model=CustomerPage)
def customers(
    segment: str | None = None,
    flagged: bool | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    conn: Connection = Depends(get_conn),
):
    params = {"segment": segment, "flagged": flagged, "limit": limit, "offset": offset}
    total = conn.execute(COUNT_SQL, params).fetchone()["total"]
    items = conn.execute(CUSTOMERS_SQL, params).fetchall()
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@app.get("/customers/{customer_id}", response_model=CustomerDetail)
def customer_detail(customer_id: int, conn: Connection = Depends(get_conn)):
    row = conn.execute(DETAIL_SQL, (customer_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no prediction for this customer")
    return row

@app.post("/predict", response_model=PredictionResult)
def predict(customer: CustomerInput, request: Request):
    raw = pd.DataFrame([customer.model_dump()])
    return request.app.state.scorer.score(raw)[0]