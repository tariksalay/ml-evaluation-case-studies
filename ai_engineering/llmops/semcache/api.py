import os
from functools import lru_cache

import redis
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .cache import SemanticCache
from .embed import LocalEmbedder, OpenAIEmbedder
from .model import ClaudeModel, EchoModel
from .service import CachedModel

app = FastAPI(title="Semantic caching layer")


class Request(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    system: str = Field(default="", max_length=8000)


@lru_cache
def service() -> CachedModel:
    client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    embedder = OpenAIEmbedder() if os.getenv("OPENAI_API_KEY") else LocalEmbedder()
    model = ClaudeModel() if os.getenv("ANTHROPIC_API_KEY") else EchoModel()
    return CachedModel(SemanticCache(client, embedder), model, client)


@app.post("/complete")
def complete(body: Request):
    return service().complete(body.prompt, body.system)


@app.get("/stats")
def stats():
    return service().stats()


@app.get("/", response_class=HTMLResponse)
def dashboard():
    s = service().stats()
    cards = [("Requests", s["requests"]), ("Hit rate", f"{s['hit_rate']:.0%}"),
             ("Tokens saved", s["tokens_saved"]), ("Tokens used", s["tokens_used"])]
    body = "".join(f"<div><small>{name}</small><b>{value}</b></div>" for name, value in cards)
    return ("<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=5>"
            "<title>Semantic cache</title><style>body{font-family:system-ui;margin:40px}"
            "main{display:flex;gap:16px;flex-wrap:wrap}div{border:1px solid #ddd;border-radius:8px;"
            "padding:16px 24px}small{display:block;color:#666}b{font-size:2rem}</style>"
            f"<h1>Semantic cache</h1><main>{body}</main>")
