import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Request
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")


def make_pool() -> ConnectionPool:
    # The API only reads data, so it connects as the read-only role.
    return ConnectionPool(
        kwargs={
            "host": os.environ["DB_HOST"],
            "port": os.environ["DB_PORT"],
            "dbname": os.environ["DB_NAME"],
            "user": os.environ["API_DB_USER"],
            "password": os.environ["API_DB_PASSWORD"],
            "row_factory": dict_row,
        },
        min_size=1,
        max_size=5,
        open=False,
    )


def get_conn(request: Request):
    """Lend one pooled connection to an endpoint, then return it."""
    with request.app.state.pool.connection() as conn:
        yield conn