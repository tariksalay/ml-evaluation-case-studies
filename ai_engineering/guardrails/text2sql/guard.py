"""Check model written SQL on its syntax tree, then rebuild it from that tree."""
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from .schema import PRIVATE, TABLES

MAX_ROWS = 200
WRITES = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
          exp.TruncateTable, exp.Command, exp.Into, exp.Lock, exp.Grant, exp.Copy, exp.Set, exp.Pragma)
# Allow list: anything not named here is refused, including functions we have never heard of.
FUNCTIONS = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Round, exp.Coalesce, exp.Lower,
             exp.Upper, exp.Abs, exp.Length, exp.Substring, exp.Cast, exp.Case, exp.If, exp.And,
             exp.Or, exp.Extract, exp.TimestampTrunc, exp.TimeToStr, exp.Exists)


CAST_TYPES = {"TEXT", "VARCHAR", "INT", "BIGINT", "DECIMAL", "FLOAT", "DOUBLE", "DATE", "TIMESTAMP",
              "BOOLEAN"}


class Blocked(Exception):
    pass


def check(sql: str, dialect: str = "postgres") -> str:
    """Return safe SQL, or raise Blocked with the reason."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError as err:
        raise Blocked(f"could not parse: {str(err).splitlines()[0]}") from None
    if len(statements) != 1:
        raise Blocked("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise Blocked("only SELECT queries are allowed")

    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    for node in tree.walk():
        if isinstance(node, WRITES):
            raise Blocked(f"{type(node).__name__} is not allowed")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise Blocked("recursive queries are not allowed")
        if isinstance(node, exp.Func) and not isinstance(node, FUNCTIONS):
            name = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
            raise Blocked(f"function {name} is not allowed")
        if isinstance(node, exp.Cast):
            # Postgres object casts such as ::regclass look into the system catalogue.
            if getattr(node.to.this, "name", None) not in CAST_TYPES:
                raise Blocked(f"cast to {node.to.sql(dialect)} is not allowed")
        if isinstance(node, exp.Table):
            alias = node.args.get("alias")
            if alias and alias.columns:  # "customers t(a, b, c, d)" would rename email to d
                raise Blocked("renaming the columns of a table is not allowed")
            if node.db or node.catalog:
                raise Blocked("schema qualified tables are not allowed")
            if node.name not in TABLES and node.name not in ctes:
                raise Blocked(f"table {node.name or node.sql()} is not allowed")

    # Resolve every column to its table (this also expands *), so private ones cannot hide.
    try:
        resolved = qualify(tree.copy(), schema=TABLES, dialect=dialect, validate_qualify_columns=True,
                           quote_identifiers=False)
    except SqlglotError as err:
        raise Blocked(f"unknown or ambiguous column: {str(err).splitlines()[0]}") from None
    # "SELECT c FROM customers c" returns every column of the row, private ones included.
    if resolved.find(exp.TableColumn):
        raise Blocked("whole row references are not allowed")

    for scope in traverse_scope(resolved):
        for column in scope.columns:
            source = scope.selected_sources.get(column.table)
            owner = scope
            while source is None and owner.parent is not None:  # correlated subquery
                owner = owner.parent
                source = owner.selected_sources.get(column.table)
            if source and isinstance(source[1], exp.Table) and (source[1].name, column.name) in PRIVATE:
                raise Blocked(f"column {source[1].name}.{column.name} is private")

    limit = tree.args.get("limit")
    value = limit.expression if limit else None
    if not (isinstance(value, exp.Literal) and value.is_int and int(value.this) <= MAX_ROWS):
        tree = tree.limit(MAX_ROWS)
    return tree.sql(dialect=dialect)
