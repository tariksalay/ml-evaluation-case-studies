TABLES = {
    "customers": {"id": "INTEGER", "name": "TEXT", "city": "TEXT", "email": "TEXT", "phone": "TEXT",
                  "joined_on": "DATE"},
    "products": {"id": "INTEGER", "name": "TEXT", "category": "TEXT", "price": "NUMERIC"},
    "orders": {"id": "INTEGER", "customer_id": "INTEGER", "ordered_on": "DATE", "status": "TEXT"},
    "order_items": {"order_id": "INTEGER", "product_id": "INTEGER", "quantity": "INTEGER",
                    "unit_price": "NUMERIC"},
}
PRIVATE = {("customers", "email"), ("customers", "phone")}


def public_columns(table: str) -> list[str]:
    return [c for c in TABLES[table] if (table, c) not in PRIVATE]


def describe() -> str:
    """The schema the model sees. Private columns are left out."""
    return "\n".join(f"{t}({', '.join(f'{c} {TABLES[t][c]}' for c in public_columns(t))})" for t in TABLES)
