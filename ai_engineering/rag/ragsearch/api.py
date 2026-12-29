from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .pipeline import build_pipeline

app = FastAPI(title="Hybrid search RAG")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@lru_cache
def pipeline():
    return build_pipeline()


@app.post("/ask")
def ask(body: Question):
    return pipeline().ask(body.question)
