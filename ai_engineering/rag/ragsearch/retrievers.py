import os

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .text import tokens


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.ids = [c.id for c in chunks]
        self.index = BM25Okapi([tokens(c.searchable) for c in chunks])

    def search(self, query: str, k: int) -> list[str]:
        scores = self.index.get_scores(tokens(query))
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.ids[i] for i in order if scores[i] > 0]


class MemoryVectorRetriever:
    """Exact cosine search in memory. Vectors are unit length, so a dot product is enough."""

    def __init__(self, chunks, embedder):
        self.ids = [c.id for c in chunks]
        self.embedder = embedder
        self.matrix = embedder.embed_documents([c.searchable for c in chunks])

    def search(self, query: str, k: int) -> list[str]:
        scores = self.matrix @ self.embedder.embed_query(query)
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")[:k]]


class PineconeRetriever:
    """Same interface, vectors stored in a Pinecone index (create it with cosine metric)."""

    def __init__(self, chunks, embedder, index=None, namespace: str = "pedalworks"):
        if index is None:
            from pinecone import Pinecone

            index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(os.environ["PINECONE_INDEX"])
        self.index, self.embedder, self.namespace = index, embedder, namespace
        vectors = embedder.embed_documents([c.searchable for c in chunks])
        index.upsert(namespace=namespace,
                     vectors=[{"id": c.id, "values": v.tolist(), "metadata": {"doc": c.doc}}
                              for c, v in zip(chunks, vectors)])

    def search(self, query: str, k: int) -> list[str]:
        res = self.index.query(vector=self.embedder.embed_query(query).tolist(),
                               top_k=k, namespace=self.namespace)
        return [match.id for match in res.matches]
