from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.db import make_pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = make_pool()
    app.state.pool.open(wait=True, timeout=10)
    yield
    app.state.pool.close()


app = FastAPI(title="CustomerIQ API", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    try:
        with request.app.state.pool.connection() as conn:
            conn.execute("SELECT 1")
    except Exception:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok", "database": "up"}