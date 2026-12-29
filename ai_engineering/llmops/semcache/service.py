import time


class CachedModel:
    def __init__(self, cache, model, redis_client):
        self.cache, self.model, self.redis = cache, model, redis_client

    def complete(self, prompt: str, system: str = "") -> dict:
        started = time.perf_counter()
        ns = self.cache.namespace(self.model.name, system)
        hit, vector = self.cache.lookup(ns, prompt)
        if hit:
            response = hit["response"]
            self._count(hits=1, tokens_saved=response["tokens"])
        else:
            response = self.model.complete(prompt, system)
            self.cache.store(ns, prompt, vector, response)
            self._count(misses=1, tokens_used=response["tokens"])
        return {"text": response["text"], "cached": bool(hit),
                "similarity": round(hit["similarity"], 3) if hit else None,
                "matched_prompt": hit["matched"] if hit else None,
                "ms": round((time.perf_counter() - started) * 1000, 1)}

    def _count(self, **amounts):
        for name, value in amounts.items():
            self.redis.hincrby("sc:stats", name, value)

    def stats(self) -> dict:
        raw = {k.decode(): int(v) for k, v in self.redis.hgetall("sc:stats").items()}
        hits, misses = raw.get("hits", 0), raw.get("misses", 0)
        return {"requests": hits + misses, "hits": hits, "misses": misses,
                "hit_rate": round(hits / (hits + misses), 3) if hits + misses else 0.0,
                "tokens_used": raw.get("tokens_used", 0), "tokens_saved": raw.get("tokens_saved", 0)}
