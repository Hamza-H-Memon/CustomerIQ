from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from psycopg import Connection

from api.db import get_conn, make_pool
from api.schemas import SegmentStats, Summary


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = make_pool()
    app.state.pool.open(wait=True, timeout=10)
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