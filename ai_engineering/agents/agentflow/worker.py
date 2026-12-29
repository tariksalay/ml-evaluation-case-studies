import os
from functools import lru_cache

from celery import Celery

from .service import from_env

url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
app = Celery("agentflow", broker=url, backend=url)


@lru_cache
def service():
    return from_env()


@app.task(name="agentflow.start")
def start(thread_id, customer, task):
    return service().start(thread_id, customer, task)["status"]


@app.task(name="agentflow.decide")
def decide(thread_id, approved):
    return service().decide(thread_id, approved)["status"]
