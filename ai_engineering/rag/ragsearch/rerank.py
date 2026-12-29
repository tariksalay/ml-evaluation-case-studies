import math
import os
from collections import Counter

from .text import tokens


class LexicalReranker:
    """Offline fallback: share of the query's rare terms that a chunk covers."""

    def __init__(self, chunks):
        df = Counter(t for c in chunks for t in set(tokens(c.searchable)))
        self.idf = {t: math.log(1 + len(chunks) / n) for t, n in df.items()}
        self.default = math.log(1 + len(chunks))

    def rerank(self, query, candidates, k):
        wanted = set(tokens(query))
        total = sum(self.idf.get(t, self.default) for t in wanted) or 1.0

        def score(chunk):
            return sum(self.idf.get(t, self.default) for t in wanted & set(tokens(chunk.searchable))) / total

        return sorted(candidates, key=score, reverse=True)[:k]  # stable: ties keep fused order


class CohereReranker:
    def __init__(self, model: str = "rerank-v3.5", client=None):
        if client is None:
            import cohere

            client = cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])
        self.client, self.model = client, model

    def rerank(self, query, candidates, k):
        res = self.client.rerank(model=self.model, query=query,
                                 documents=[c.searchable for c in candidates],
                                 top_n=min(k, len(candidates)))
        return [candidates[r.index] for r in res.results]
