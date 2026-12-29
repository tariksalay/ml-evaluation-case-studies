import uuid

from . import confidence, guard

THRESHOLD = 0.7


class TextToSQL:
    def __init__(self, generator, execute, dialect: str):
        self.generator, self.execute, self.dialect = generator, execute, dialect
        self.pending: dict[str, str] = {}  # single process demo; use Redis for more workers

    def ask(self, question: str) -> dict:
        raw = self.generator.generate(question)
        if raw is None:
            return {"status": "no_answer", "reason": "the schema cannot answer this"}
        try:
            sql = guard.check(raw, self.dialect)
        except guard.Blocked as err:
            return {"status": "blocked", "reason": str(err), "sql": raw}
        value, reasons = confidence.score(question, sql)
        if value < THRESHOLD:
            token = uuid.uuid4().hex
            self.pending[token] = sql  # the server keeps the SQL, so it cannot be swapped
            return {"status": "needs_confirmation", "sql": sql, "confidence": value,
                    "reasons": reasons, "token": token}
        return {"status": "ok", "sql": sql, "confidence": value, "rows": self.execute(sql)}

    def confirm(self, token: str) -> dict:
        sql = self.pending.pop(token)  # one use only
        return {"status": "ok", "sql": sql, "rows": self.execute(sql)}
