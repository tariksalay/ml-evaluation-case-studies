"""Second line of defence: even a query that slipped through runs read only, with a time limit."""
import sqlite3
import time

from .schema import PRIVATE


def run_sqlite(path: str, sql: str, timeout_s: float = 2.0):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_READ}

        def authorize(action, table, column, *_):
            if action not in allowed or (action == sqlite3.SQLITE_READ and (table, column) in PRIVATE):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorize)
        deadline = time.monotonic() + timeout_s
        db.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        cursor = db.execute(sql)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]
    finally:
        db.close()


def run_postgres(reader_dsn: str, sql: str, timeout_ms: int = 2000):
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(reader_dsn, row_factory=dict_row) as db:
        db.read_only = True
        db.execute("SELECT set_config('statement_timeout', %s, true)", (str(timeout_ms),))
        rows = db.execute(sql).fetchall()
        db.rollback()
        return rows
