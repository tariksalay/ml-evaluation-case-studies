import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import worker

app = FastAPI(title="Agent orchestration")


class Task(BaseModel):
    customer: str = Field(pattern=r"^[\w.@+]{1,60}$")
    request: str = Field(min_length=3, max_length=1000)


class Decision(BaseModel):
    approved: bool


@app.post("/tasks", status_code=202)
def create(body: Task):
    thread_id = uuid.uuid4().hex
    worker.start.delay(thread_id, body.customer, body.request)
    return {"thread_id": thread_id}


@app.get("/tasks/{thread_id}")
def read(thread_id: str):
    try:
        return worker.service().status(thread_id)
    except KeyError:
        raise HTTPException(404, "unknown or not started yet") from None


@app.post("/tasks/{thread_id}/decision", status_code=202)
def decide(thread_id: str, body: Decision):
    if read(thread_id)["status"] != "waiting_for_approval":
        raise HTTPException(409, "nothing is waiting for approval")
    worker.decide.delay(thread_id, body.approved)
    return {"thread_id": thread_id}
