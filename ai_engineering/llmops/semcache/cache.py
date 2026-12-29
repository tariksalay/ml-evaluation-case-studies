import hashlib
import json

import faiss
import numpy as np

from .guard import same_facts


class SemanticCache:
    """FAISS finds the nearest earlier prompt; Redis holds the answer and expires it."""

    def __init__(self, redis_client, embedder, threshold: float | None = None,
                 ttl_seconds: int = 24 * 3600, guard: bool = True):
        self.redis, self.embedder, self.ttl, self.guard = redis_client, embedder, ttl_seconds, guard
        self.threshold = embedder.default_threshold if threshold is None else threshold
        self.indexes: dict[str, faiss.IndexIDMap] = {}

    @staticmethod
    def namespace(model: str, system: str) -> str:
        # An answer must never cross to another model or another system prompt.
        return hashlib.sha256(f"{model}\x00{system}".encode()).hexdigest()[:16]

    def _index(self, ns):
        if ns not in self.indexes:
            index = faiss.IndexIDMap(faiss.IndexFlatIP(self.embedder.dims))
            for key in self.redis.scan_iter(f"sc:{ns}:*"):
                raw = self.redis.hget(key, "vector")
                if raw:
                    index.add_with_ids(np.frombuffer(raw, dtype="float32")[None, :],
                                       np.array([int(key.decode().rsplit(":", 1)[1])]))
            self.indexes[ns] = index
        return self.indexes[ns]

    def lookup(self, ns: str, prompt: str):
        vector = self.embedder.embed(prompt)
        index = self._index(ns)
        if index.ntotal:
            scores, ids = index.search(vector[None, :], min(5, index.ntotal))
            for score, entry_id in zip(scores[0], ids[0]):
                if score < self.threshold:
                    break
                entry = self.redis.hgetall(f"sc:{ns}:{entry_id}")
                if not entry:  # expired in Redis, so drop it from the index too
                    index.remove_ids(np.array([entry_id]))
                    continue
                if self.guard and not same_facts(prompt, entry[b"prompt"].decode()):
                    continue
                return {"response": json.loads(entry[b"response"]), "similarity": float(score),
                        "matched": entry[b"prompt"].decode()}, vector
        return None, vector

    def store(self, ns: str, prompt: str, vector, response: dict) -> None:
        entry_id = self.redis.incr("sc:next_id")
        key = f"sc:{ns}:{entry_id}"
        self.redis.hset(key, mapping={"prompt": prompt, "response": json.dumps(response),
                                      "vector": vector.tobytes()})
        self.redis.expire(key, self.ttl)
        self._index(ns).add_with_ids(vector[None, :], np.array([entry_id]))
