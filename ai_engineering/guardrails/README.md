# Guardrails: text to SQL that stays read only

**What it solves:** people want to ask the database questions in plain language, but a model can write SQL that deletes rows, reads private columns or runs forever. Every query is checked on its syntax tree first, then run read only.

```mermaid
flowchart LR
  Q[Question + schema] --> M[Model writes SQL] --> G{Syntax tree checks}
  G -- unsafe --> X[Blocked, with reason]
  G -- safe --> C{Confident?}
  C -- no --> U[Show SQL, wait for confirmation]
  C -- yes --> R[Run on read only replica] --> O[Rows + SQL]
  U --> R
```

## Two layers
1. **sqlglot checks:** one `SELECT` only; allow listed tables, functions and casts; every column resolved to its table, so private ones (email, phone) cannot hide behind `*`, aliases or subqueries; at most 200 rows.
2. **The database itself:** a login with column level grants, a read only transaction and a time limit (Postgres), or a read only file with an authorizer (SQLite).

## Run it
```bash
pip install -r requirements.txt
pytest -q
uvicorn text2sql.api:app      # POST /query {"question": "Show the top 3 products by revenue"}
```
By default it uses SQLite and a few question templates. Set `ANTHROPIC_API_KEY` to let Claude write SQL. For Postgres, load data with `text2sql.seed.seed_postgres(admin_dsn)` and set `READER_DSN` to the read only login. The seed creates `shop_reader` with the password `reader`, for local use only.

## Tested
The tests throw dozens of hostile queries at the guard, check that normal ones still run, and check against Postgres that the database refuses on its own. Set `TEST_ADMIN_DSN` and `TEST_READER_DSN` to include the Postgres test.

Writing them exposed two real holes, now closed: `SELECT c FROM customers c` returns the whole row, and `customers AS t(a, b, c, d)` renames `email` to `d`.

## Limits
- Passing tests do not prove there is no other way around the syntax checks. That is why the database permissions matter most.
- The confidence score is a handful of rules, not a probability.
- The Claude generator is tested with a stand in client only. Data is synthetic.
