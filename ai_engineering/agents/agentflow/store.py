"""Short term memory in Redis; the audit log and refund ledger in Postgres (or SQLite)."""
import json
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, Column, DateTime, Integer, MetaData, String, Table, create_engine, insert, select
from sqlalchemy.exc import IntegrityError

meta = MetaData()
steps = Table("agent_steps", meta,
              Column("id", Integer, primary_key=True), Column("thread_id", String(80), index=True),
              Column("tool", String(60)), Column("args", JSON), Column("ok", Boolean),
              Column("output", JSON), Column("approved", Boolean, nullable=True),
              Column("at", DateTime(timezone=True)))
refunds = Table("refunds", meta, Column("order_id", String(20), primary_key=True))


class Memory:
    def __init__(self, redis_client, ttl_seconds: int = 30 * 86400, keep: int = 5):
        self.redis, self.ttl, self.keep = redis_client, ttl_seconds, keep

    def recall(self, customer: str) -> list[str]:
        return [json.loads(x) for x in self.redis.lrange(f"memory:{customer}", 0, -1)]

    def remember(self, customer: str, note: str) -> None:
        key = f"memory:{customer}"
        self.redis.rpush(key, json.dumps(note))
        self.redis.ltrim(key, -self.keep, -1)
        self.redis.expire(key, self.ttl)


class Ledger:
    def __init__(self, url: str):
        self.engine = create_engine(url)
        meta.create_all(self.engine)

    def claim_refund(self, order_id: str) -> bool:
        """The primary key makes a second refund impossible, even across workers."""
        try:
            with self.engine.begin() as db:
                db.execute(insert(refunds).values(order_id=order_id))
            return True
        except IntegrityError:
            return False

    def log(self, thread_id, tool, args, ok, output, approved=None):
        with self.engine.begin() as db:
            db.execute(insert(steps).values(thread_id=thread_id, tool=tool, args=args, ok=ok,
                                            output=output, approved=approved,
                                            at=datetime.now(timezone.utc)))

    def history(self, thread_id):
        with self.engine.connect() as db:
            rows = db.execute(select(steps).where(steps.c.thread_id == thread_id).order_by(steps.c.id))
            return [{k: v for k, v in row._mapping.items() if k not in ("id", "at")} for row in rows]
