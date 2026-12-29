import sys
from pathlib import Path
from types import SimpleNamespace as NS

import fakeredis
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semcache.cache import SemanticCache
from semcache.embed import LocalEmbedder, OpenAIEmbedder
from semcache.guard import same_facts
from semcache.model import ClaudeModel, EchoModel
from semcache.service import CachedModel


@pytest.fixture
def redis_client():
    client = fakeredis.FakeRedis()
    client.flushall()
    return client


def make(redis_client, **kwargs):
    return CachedModel(SemanticCache(redis_client, LocalEmbedder(), **kwargs), EchoModel(), redis_client)


def test_repeat_is_a_hit_and_saves_tokens(redis_client):
    app = make(redis_client)
    assert not app.complete("How long does delivery take?")["cached"]
    assert app.complete("how long does delivery take")["cached"]
    assert app.stats()["hits"] == 1 and app.stats()["tokens_saved"] > 0


def test_answers_do_not_cross_system_prompts(redis_client):
    app = make(redis_client)
    app.complete("What is the return policy?", system="Answer in English")
    assert not app.complete("What is the return policy?", system="Answer in Turkish")["cached"]


@pytest.mark.parametrize("a,b", [("Where is order PW-1001?", "Where is order PW-1002?"),
                                 ("Free shipping over 75 euros?", "Free shipping over 50 euros?"),
                                 ("Can I return used items?", "Can I not return used items?")])
def test_guard_blocks_look_alikes(redis_client, a, b):
    app = make(redis_client, threshold=0.5)
    app.complete(a)
    assert not same_facts(a, b) and not app.complete(b)["cached"]


def test_index_is_rebuilt_after_a_restart(redis_client):
    make(redis_client).complete("Do you sell gift cards?")
    assert make(redis_client).complete("Do you sell gift cards?")["cached"]


def test_expired_entries_are_not_served(redis_client):
    app = make(redis_client)
    app.complete("Do you sell gift cards?")
    for key in redis_client.keys("sc:*:*"):
        redis_client.delete(key)
    assert not app.complete("Do you sell gift cards?")["cached"]


def test_hosted_adapters():
    openai_client = NS(embeddings=NS(create=lambda **_: NS(data=[NS(embedding=[3.0, 4.0])])))
    assert OpenAIEmbedder(client=openai_client).embed("x").tolist() == pytest.approx([0.6, 0.8])
    reply = NS(content=[NS(type="text", text="hi")], usage=NS(input_tokens=5, output_tokens=2))
    claude = ClaudeModel(client=NS(messages=NS(create=lambda **_: reply)))
    assert claude.complete("x", "") == {"text": "hi", "tokens": 7}
