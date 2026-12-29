import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ragsearch import build_pipeline
from ragsearch.answer import ClaudeAnswerer, verify
from ragsearch.chunking import load_chunks
from ragsearch.embed import CohereEmbedder
from ragsearch.fusion import reciprocal_rank_fusion
from ragsearch.rerank import CohereReranker
from ragsearch.retrievers import PineconeRetriever

DOCS = Path(__file__).resolve().parents[1] / "docs"
chunks = load_chunks(DOCS)


def test_fusion_prefers_items_found_by_both_retrievers():
    assert reciprocal_rank_fusion([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"


def test_exact_code_is_found():
    out = build_pipeline(live=False).ask("My display shows E42")
    assert out["sources"][0]["section"] == "Display error codes"
    assert "[1]" in out["answer"] and out["verified"]


def test_unanswerable_question_is_refused():
    assert build_pipeline(live=False).ask("Who won the world cup?")["answer"].startswith("I do not know")


def test_verifier_catches_wrong_numbers_and_missing_citations():
    carbon = [c for c in chunks if c.doc == "warranty" and c.section == "Coverage periods"]
    assert verify("Carbon frames carry a 3 year warranty [1].", carbon) == []
    assert "number not in source" in verify("Carbon frames carry a 10 year warranty [1].", carbon)[0]
    assert "no citation" in verify("Carbon frames carry a 3 year warranty.", carbon)[0]
    assert "does not exist" in verify("Carbon frames carry a 3 year warranty [4].", carbon)[0]
    assert "weak support" in verify("Every customer receives a free helmet [1].", carbon)[0]


# The hosted services are tested against stand in clients, which checks the requests we build.
class FakeCohere:
    def embed(self, model, texts, input_type, embedding_types):
        return NS(embeddings=NS(float_=[[float(len(t)), 1.0] for t in texts]))

    def rerank(self, model, query, documents, top_n):
        return NS(results=[NS(index=len(documents) - 1 - i) for i in range(top_n)])


class FakeIndex:
    def upsert(self, namespace, vectors):
        self.vectors = vectors

    def query(self, vector, top_k, namespace):
        return NS(matches=[NS(id=v["id"]) for v in self.vectors[:top_k]])


def test_cohere_and_pinecone_adapters():
    embedder, index = CohereEmbedder(client=FakeCohere()), FakeIndex()
    retriever = PineconeRetriever(chunks, embedder, index=index)
    assert len(index.vectors) == len(chunks)
    assert retriever.search("warranty", 3) == [c.id for c in chunks[:3]]
    assert CohereReranker(client=FakeCohere()).rerank("q", chunks[:4], 2) == [chunks[3], chunks[2]]


def test_claude_adapter_sends_numbered_sources():
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return NS(content=[NS(type="text", text="Yes [1].")])

    client = NS(messages=NS(create=create))
    assert ClaudeAnswerer(client=client).answer("Question?", chunks[:2]) == "Yes [1]."
    assert "[2] (" in seen["messages"][0]["content"]
