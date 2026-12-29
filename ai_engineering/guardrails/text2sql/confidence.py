"""A transparent score from checks on the question and the query. It is not a probability."""
import re

from .schema import TABLES, public_columns

KNOWN = {w for t in TABLES for name in [t, *public_columns(t)] for w in name.split("_")} | {
    "revenue", "many", "top", "average", "total", "refunded", "paid", "sold", "month", "year"}
PERIOD = {"last", "since", "today", "yesterday", "week", "month", "year", "quarter"}
VAGUE = {"best", "good", "recent", "popular", "big", "important", "active", "loyal"}


def score(question: str, sql: str) -> tuple[float, list[str]]:
    words = re.findall(r"[a-z]+", question.lower())
    value, reasons = 1.0, []
    vague = sorted(set(words) & VAGUE)
    if vague:
        value -= 0.4
        reasons.append(f"'{', '.join(vague)}' has no fixed definition")
    missing = [n for n in re.findall(r"\d+", question) if n not in sql]
    if missing:
        value -= 0.4
        reasons.append(f"number {', '.join(missing)} from the question is not used")
    if set(words) & PERIOD and not re.search(r"(ordered_on|joined_on)", sql):
        value -= 0.4
        reasons.append("the question names a period but the query has no date filter")
    if not any(w in KNOWN or w.rstrip("s") in KNOWN for w in words):
        value -= 0.4
        reasons.append("the question mentions nothing in the schema")
    return max(value, 0.0), reasons
