import os

import redis
from langgraph.types import Command

from .graph import build_graph
from .planner import ClaudePlanner, RulePlanner
from .store import Ledger, Memory


class AgentService:
    def __init__(self, planner, memory, ledger, checkpointer):
        self.ledger = ledger
        self.graph = build_graph(planner, memory, ledger, checkpointer)

    @staticmethod
    def _config(thread_id):
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}

    def start(self, thread_id: str, customer: str, task: str) -> dict:
        if self.graph.get_state(self._config(thread_id)).values:
            raise ValueError("this thread already exists")
        self.graph.invoke({"thread_id": thread_id, "customer": customer, "task": task,
                           "observations": [], "status": "running"}, self._config(thread_id))
        return self.status(thread_id)

    def decide(self, thread_id: str, approved: bool) -> dict:
        if self.status(thread_id)["status"] != "waiting_for_approval":
            raise ValueError("nothing is waiting for approval on this thread")
        self.graph.invoke(Command(resume=bool(approved)), self._config(thread_id))
        return self.status(thread_id)

    def status(self, thread_id: str) -> dict:
        snapshot = self.graph.get_state(self._config(thread_id))
        if not snapshot.values:
            raise KeyError(thread_id)
        pending = [i.value for task in snapshot.tasks for i in task.interrupts]
        return {"thread_id": thread_id,
                "status": "waiting_for_approval" if pending else snapshot.values.get("status"),
                "pending": pending[0] if pending else None,
                "result": snapshot.values.get("result"),
                "steps": self.ledger.history(thread_id)}


def from_env() -> AgentService:
    database = os.getenv("DATABASE_URL", "sqlite:///agent.db")
    memory = Memory(redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                                         decode_responses=True))
    if database.startswith("postgresql"):
        import psycopg
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row

        dsn = database.replace("postgresql+psycopg", "postgresql")
        saver = PostgresSaver(psycopg.connect(dsn, autocommit=True, row_factory=dict_row))
    else:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(sqlite3.connect("checkpoints.db", check_same_thread=False))
    saver.setup()
    planner = ClaudePlanner() if os.getenv("ANTHROPIC_API_KEY") else RulePlanner()
    return AgentService(planner, memory, Ledger(database), saver)
