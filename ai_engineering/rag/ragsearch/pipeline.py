import os
from dataclasses import dataclass
from pathlib import Path

from .answer import ClaudeAnswerer, ExtractiveAnswerer, verify
from .chunking import load_chunks
from .embed import CohereEmbedder, LocalEmbedder
from .fusion import reciprocal_rank_fusion
from .rerank import CohereReranker, LexicalReranker
from .retrievers import BM25Retriever, MemoryVectorRetriever, PineconeRetriever

DOCS = Path(__file__).resolve().parents[1] / "docs"


@dataclass
class Pipeline:
    chunks: dict
    bm25: object
    vectors: object
    reranker: object
    answerer: object

    def retrieve(self, query: str, k: int = 3, candidates: int = 10):
        fused = reciprocal_rank_fusion([self.bm25.search(query, candidates),
                                        self.vectors.search(query, candidates)])
        return self.reranker.rerank(query, [self.chunks[i] for i in fused[:candidates]], k)

    def ask(self, question: str, k: int = 3) -> dict:
        found = self.retrieve(question, k)
        answer = self.answerer.answer(question, found)
        problems = verify(answer, found)
        return {
            "answer": answer,
            "verified": not problems,
            "problems": problems,
            "sources": [{"n": i, "doc": c.doc, "section": c.section} for i, c in enumerate(found, 1)],
        }


def build_pipeline(docs: Path = DOCS, live: bool | None = None) -> Pipeline:
    """live=True uses Cohere, Pinecone and Claude. By default it does so only when all keys are set."""
    keys = ("ANTHROPIC_API_KEY", "COHERE_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX")
    live = all(os.getenv(k) for k in keys) if live is None else live
    chunks = load_chunks(docs)
    if live:
        vectors = PineconeRetriever(chunks, CohereEmbedder())
        reranker, answerer = CohereReranker(), ClaudeAnswerer()
    else:
        vectors = MemoryVectorRetriever(chunks, LocalEmbedder())
        reranker, answerer = LexicalReranker(chunks), ExtractiveAnswerer()
    return Pipeline({c.id: c for c in chunks}, BM25Retriever(chunks), vectors, reranker, answerer)
