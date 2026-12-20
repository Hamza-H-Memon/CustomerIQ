import os
from pathlib import Path

from dotenv import load_dotenv
from psycopg_pool import ConnectionPool

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")


def make_pool() -> ConnectionPool:
    return ConnectionPool(
        kwargs={
            "host": os.environ["DB_HOST"],
            "port": os.environ["DB_PORT"],
            "dbname": os.environ["DB_NAME"],
            "user": os.environ["DB_USER"],
            "password": os.environ["DB_PASSWORD"],
        },
        min_size=1,
        max_size=5,
        open=False,
    )