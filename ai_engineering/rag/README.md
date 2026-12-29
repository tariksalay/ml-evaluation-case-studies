# RAG: hybrid search over internal documents

**What it solves:** staff ask questions in their own words or type exact codes like `E42`. Keyword search misses the first kind, vector search can miss the second, and a model can state things no document says. This project combines both searches and checks every claim against its cited source.

```mermaid
flowchart LR
  Q[Question] --> B[BM25 keyword search]
  Q --> V[Vector search]
  B --> F[Reciprocal rank fusion]
  V --> F
  F --> R[Rerank top 10] --> A[Answer with citations] --> C{Every claim in its source?}
```

## Run it
```bash
pip install -r requirements.txt
python scripts/ask.py "My display shows E42"
python scripts/evaluate.py
uvicorn ragsearch.api:app      # POST /ask {"question": "..."}
pytest -q
```
Set `ANTHROPIC_API_KEY`, `COHERE_API_KEY`, `PINECONE_API_KEY` and `PINECONE_INDEX` to use Claude, Cohere and Pinecone. Without them everything runs offline.

## Results (offline mode)
24 labelled questions over 8 documents of a fictional bike shop.

![Retrieval quality by method](results/retrieval.png)

| Retrieval | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| BM25 only | 0.71 | 0.79 | 0.78 |
| Vectors only | 0.83 | 0.83 | 0.86 |
| Hybrid (rank fusion) | 0.75 | 0.83 | 0.82 |
| Hybrid + rerank | 0.75 | 0.88 | 0.82 |

Reranking finds the right section in the top 3 most often, but vectors alone rank it first more often. With a set this small, one question moves a score by 0.04, so these gaps are not conclusive.

## Limits
- Offline mode uses latent semantic vectors, a word overlap reranker and quoted sentences instead of a language model.
- The Cohere, Pinecone and Claude adapters are tested against stand in clients, not the live services.
- The claim check compares words and numbers. It catches invented figures, not every wrong reading of a sentence.
- All documents are fictional.
