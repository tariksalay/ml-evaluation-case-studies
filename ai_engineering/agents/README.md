# Agents: orchestration with a human in the loop

**What it solves:** an agent that can pay refunds must not be able to pay the wrong one. This project plans one step at a time, validates every tool call, stops for a person before money moves, and records what it did.

```mermaid
flowchart LR
  P[Plan] --> T{Needs approval?}
  T -- yes --> H[Wait for a person] --> A[Act]
  T -- no --> A
  A --> R[Reflect] --> P
  P -- reply drafted --> D[Done]
```

| Piece | Job |
|---|---|
| LangGraph | plan, act, reflect graph that can pause and resume |
| Pydantic | typed input schema for every tool |
| Redis | short term memory per customer, Celery queue |
| Postgres | graph checkpoints, audit log, one refund per order |
| FastAPI and Celery | accept requests, run them in a worker |

## Guarantees, and where they live
- **No refund without approval:** the graph interrupts before the tool runs.
- **No overpayment or late refund:** checked inside the tool, so no prompt can skip it.
- **No double refund:** a database primary key, safe across workers.
- **No endless loop:** eight steps, then it hands over to a person.

## Run it
```bash
pip install -r requirements.txt
pytest -q

export DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/agents
celery -A agentflow.worker worker &
uvicorn agentflow.api:app
# POST /tasks {"customer": "ana@example.com", "request": "Please refund order PW-1001"}
# GET  /tasks/{id}
# POST /tasks/{id}/decision {"approved": true}
```
Without `ANTHROPIC_API_KEY` a rule based planner handles refund requests. With it, Claude plans.

## Tested
Seven tests cover approval, rejection, double refunds, late returns, a planner that keeps asking for too much, and noisy model output. The API, worker, Redis and Postgres were also run together end to end. The Claude planner is tested against a stand in client only. There is no login on the API, so add one before exposing it. Orders are fictional.
