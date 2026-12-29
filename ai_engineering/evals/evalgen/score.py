import re
from datetime import datetime, timezone

import duckdb

from .schema import EvalCase


def contains(answer: str, fact: str) -> bool:
    # Word boundaries, so "3" is not found inside "30".
    return re.search(rf"(?<![\w.]){re.escape(fact)}(?![\w]|\.\d)", answer, flags=re.I) is not None


def passes(case: EvalCase, answer: str) -> bool:
    return (all(contains(answer, f) for f in case.must_include)
            and not any(contains(answer, f) for f in case.must_not_include))


def run(cases, model, version: str, db_path) -> dict:
    """Score the approved cases only; drafts nobody checked must not gate a release."""
    approved = [c for c in cases if c.approved]
    if not approved:
        raise ValueError("no approved cases: review the drafts first")
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for case in approved:
        answer = model(case.prompt)
        rows.append((version, case.id, case.prompt, answer, passes(case, answer), case.traffic, now))
    with duckdb.connect(str(db_path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs (version TEXT, case_id TEXT, prompt TEXT, "
                   "answer TEXT, passed BOOLEAN, traffic INTEGER, run_at TEXT)")
        db.execute("DELETE FROM runs WHERE version = ?", [version])
        db.executemany("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    total = sum(r[5] for r in rows)
    return {"version": version, "cases": len(rows), "pass_rate": sum(r[4] for r in rows) / len(rows),
            "traffic_weighted": sum(r[5] for r in rows if r[4]) / total}


def regressions(db_path, baseline: str, candidate: str) -> list[dict]:
    with duckdb.connect(str(db_path), read_only=True) as db:
        return db.execute("""
            SELECT b.case_id, b.prompt, b.answer AS before, c.answer AS after, b.traffic
            FROM runs b JOIN runs c ON b.case_id = c.case_id
            WHERE b.version = ? AND c.version = ? AND b.passed AND NOT c.passed
            ORDER BY b.traffic DESC, b.case_id""", [baseline, candidate]).df().to_dict("records")
