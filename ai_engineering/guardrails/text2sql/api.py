import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .execute import run_postgres, run_sqlite
from .generate import ClaudeGenerator, TemplateGenerator
from .seed import seed_sqlite
from .service import TextToSQL

app = FastAPI(title="Text to SQL with guardrails")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Confirm(BaseModel):
    token: str


@lru_cache
def service() -> TextToSQL:
    generator = ClaudeGenerator() if os.getenv("ANTHROPIC_API_KEY") else TemplateGenerator()
    dsn = os.getenv("READER_DSN")  # a replica, with the read only login
    if dsn:
        return TextToSQL(generator, lambda sql: run_postgres(dsn, sql), "postgres")
    path = seed_sqlite("shop.db")
    return TextToSQL(generator, lambda sql: run_sqlite(path, sql), "sqlite")


@app.post("/query")
def query(body: Question):
    return service().ask(body.question)


@app.post("/confirm")
def confirm(body: Confirm):
    try:
        return service().confirm(body.token)
    except KeyError:
        raise HTTPException(404, "unknown or used token") from None
