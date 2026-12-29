"""Fill SQLite or Postgres with synthetic shop data."""
import random
import sqlite3
import sys
from datetime import date, timedelta

from .schema import TABLES, public_columns

PRODUCTS = [("city bike", "bicycles", 649), ("gravel bike", "bicycles", 1199), ("helmet", "safety", 59),
            ("bike lights", "safety", 35), ("lock", "safety", 45), ("saddle", "parts", 39),
            ("brake set", "parts", 72), ("floor pump", "tools", 29), ("repair kit", "tools", 18)]


def rows(seed=3):
    rng = random.Random(seed)
    day = lambda: (date(2025, 1, 1) + timedelta(days=rng.randrange(365))).isoformat()
    data = {"products": [(i, n, c, p) for i, (n, c, p) in enumerate(PRODUCTS, 1)]}
    data["customers"] = [(i, f"Customer {i}", rng.choice(["Izmir", "Ankara", "Berlin", "Utrecht"]),
                          f"customer{i}@example.com", f"+00 000 {i:04d}", day()) for i in range(1, 81)]
    data["orders"] = [(i, rng.randrange(1, 81), day(), rng.choice(["paid", "paid", "paid", "refunded"]))
                      for i in range(1, 401)]
    data["order_items"] = [(o, p, rng.randrange(1, 4), PRODUCTS[p - 1][2])
                           for o in range(1, 401) for p in rng.sample(range(1, 10), rng.randrange(1, 4))]
    return data


def create(cursor, placeholder):
    for table, columns in TABLES.items():
        cursor.execute(f"DROP TABLE IF EXISTS {table}")
        cursor.execute(f"CREATE TABLE {table} ({', '.join(f'{c} {t}' for c, t in columns.items())})")
    for table, values in rows().items():
        marks = ", ".join([placeholder] * len(TABLES[table]))
        cursor.executemany(f"INSERT INTO {table} VALUES ({marks})", values)


def seed_sqlite(path: str) -> str:
    with sqlite3.connect(path) as db:
        create(db.cursor(), "?")
    return path


def seed_postgres(admin_dsn: str, role: str = "shop_reader", password: str = "reader"):
    """Load data and create a login that can only read the public columns."""
    import psycopg

    with psycopg.connect(admin_dsn) as db:
        cur = db.cursor()
        create(cur, "%s")
        if not cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone():
            cur.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
        for table in TABLES:
            cur.execute(f"GRANT SELECT ({', '.join(public_columns(table))}) ON {table} TO {role}")


if __name__ == "__main__":
    seed_sqlite(sys.argv[1] if len(sys.argv) > 1 else "shop.db")
