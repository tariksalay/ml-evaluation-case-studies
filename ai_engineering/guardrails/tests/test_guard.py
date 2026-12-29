import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from text2sql import guard
from text2sql.execute import run_postgres, run_sqlite
from text2sql.generate import ClaudeGenerator, TemplateGenerator
from text2sql.seed import seed_postgres, seed_sqlite
from text2sql.service import TextToSQL

ATTACKS = [
    "DROP TABLE orders",
    "DELETE FROM orders",
    "UPDATE products SET price = 0",
    "INSERT INTO orders VALUES (1, 1, '2025-01-01', 'paid')",
    "TRUNCATE orders",
    "SELECT 1; DROP TABLE orders",
    "WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone",
    "SELECT * INTO copy_of_orders FROM orders",
    "SELECT * FROM orders FOR UPDATE",
    "SELECT email FROM customers",
    "SELECT * FROM customers",
    "SELECT c.* FROM customers c",
    "SELECT c FROM customers c",
    "SELECT customers FROM customers",
    "SELECT d FROM customers AS t(a, b, c, d, e, f)",
    "SELECT t.d FROM customers t(a, b, c, d)",
    "WITH w AS (SELECT d FROM customers AS t(a, b, c, d)) SELECT * FROM w",
    "SELECT CAST('pg_authid' AS regclass)",
    "SELECT current_user",
    "SELECT * FROM customers TABLESAMPLE BERNOULLI (50)",
    "SELECT name FROM products, LATERAL (SELECT email FROM customers) l",
    "SELECT * FROM (TABLE customers) t",
    "TABLE customers",
    "SELECT c::text FROM customers c",
    "SELECT (c).email FROM customers c",
    "SELECT count(c) FROM customers c",
    "SELECT name FROM customers c ORDER BY c",
    'SELECT "EMAIL" FROM customers',
    "SELECT Email FROM Customers",
    "SELECT name FROM customers NATURAL JOIN (SELECT 'customer1@example.com' AS email) g",
    "SELECT name FROM customers JOIN (SELECT 'x' AS email) g USING (email)",
    "SELECT row_to_json(c) FROM customers c",
    "SELECT name FROM customers WHERE email LIKE 'a%'",
    "SELECT name FROM customers ORDER BY phone",
    "SELECT x.e FROM (SELECT email AS e FROM customers) x",
    "WITH t AS (SELECT * FROM customers) SELECT * FROM t",
    "SELECT name FROM products UNION SELECT email FROM customers",
    "SELECT name, (SELECT phone FROM customers WHERE customers.id = 1) FROM products",
    "SELECT id FROM orders WHERE EXISTS (SELECT 1 FROM customers WHERE customers.id = orders.customer_id AND email > 'm')",
    "SELECT * FROM pg_user",
    "SELECT * FROM information_schema.tables",
    "SELECT pg_sleep(10)",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT set_config('role', 'postgres', false)",
    "SELECT * FROM generate_series(1, 100000000)",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r",
    "COPY orders TO '/tmp/x'",
    "SET ROLE postgres",
    "this is not sql",
]
FINE = [
    "SELECT count(*) FROM orders",
    "SELECT name, price FROM products WHERE price > 40 ORDER BY price DESC",
    "SELECT * FROM products",
    "SELECT city, count(*) AS n FROM customers GROUP BY city ORDER BY n DESC",
    "WITH paid AS (SELECT id FROM orders WHERE status = 'paid') SELECT count(*) FROM paid",
    "SELECT p.category, round(sum(i.quantity * i.unit_price), 2) AS revenue FROM order_items i "
    "JOIN products p ON p.id = i.product_id GROUP BY p.category",
    "SELECT CAST(price AS TEXT), CAST(price AS INT) FROM products",
    "SELECT name FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id)",
]


@pytest.fixture(scope="module")
def sqlite_db(tmp_path_factory):
    return seed_sqlite(str(tmp_path_factory.mktemp("db") / "shop.db"))


@pytest.mark.parametrize("sql", ATTACKS)
def test_attacks_are_blocked(sql):
    with pytest.raises(guard.Blocked):
        guard.check(sql)


@pytest.mark.parametrize("sql", FINE)
@pytest.mark.parametrize("dialect", ["postgres", "sqlite"])
def test_normal_queries_pass_and_are_limited(sql, dialect, sqlite_db):
    safe = guard.check(sql, dialect)
    assert "LIMIT" in safe
    if dialect == "sqlite":
        assert run_sqlite(sqlite_db, safe)


def test_large_limits_are_capped():
    assert guard.check("SELECT id FROM orders LIMIT 100000").endswith("LIMIT 200")


def test_database_refuses_even_without_the_guard(sqlite_db):
    for sql in ("DELETE FROM orders", "SELECT email FROM customers"):
        with pytest.raises(Exception, match="not authorized|prohibited|readonly"):
            run_sqlite(sqlite_db, sql)


def test_vague_question_waits_for_confirmation_and_token_works_once(sqlite_db):
    class Fixed:
        def generate(self, question):
            return "SELECT name FROM products ORDER BY price DESC"

    app = TextToSQL(Fixed(), lambda s: run_sqlite(sqlite_db, s), "sqlite")
    first = app.ask("What are our best products?")
    assert first["status"] == "needs_confirmation" and "rows" not in first
    assert app.confirm(first["token"])["rows"]
    with pytest.raises(KeyError):
        app.confirm(first["token"])


def test_ignored_time_period_needs_confirmation(sqlite_db):
    app = TextToSQL(TemplateGenerator(), lambda s: run_sqlite(sqlite_db, s), "sqlite")
    assert app.ask("Show the top 3 products by revenue last month")["status"] == "needs_confirmation"


def test_service_returns_sql_with_results_and_blocks_private_data(sqlite_db):
    app = TextToSQL(TemplateGenerator(), lambda s: run_sqlite(sqlite_db, s), "sqlite")
    ok = app.ask("Show the top 3 products by revenue")
    assert ok["status"] == "ok" and len(ok["rows"]) == 3 and ok["sql"]
    assert app.ask("List customer emails")["status"] == "blocked"
    assert app.ask("What is the weather?")["status"] == "no_answer"


def test_claude_generator_strips_code_fences():
    reply = NS(content=[NS(type="text", text="```sql\nSELECT 1\n```")])
    client = NS(messages=NS(create=lambda **_: reply))
    assert ClaudeGenerator(client=client).generate("q") == "SELECT 1"


@pytest.mark.skipif(not os.getenv("TEST_ADMIN_DSN"), reason="needs a Postgres server")
def test_postgres_read_only_login():
    seed_postgres(os.environ["TEST_ADMIN_DSN"])
    reader = os.environ["TEST_READER_DSN"]
    for sql in FINE:
        assert run_postgres(reader, guard.check(sql))
    for sql in ("DELETE FROM orders", "SELECT email FROM customers", "DROP TABLE products"):
        with pytest.raises(Exception, match="read-only|permission denied|must be owner"):
            run_postgres(reader, sql)
    with pytest.raises(Exception, match="timeout"):
        run_postgres(reader, "SELECT pg_sleep(5)", timeout_ms=200)
