# LLMOps: semantic caching layer

**What it solves:** customers ask the same thing in slightly different words, and every call costs time and tokens. The cache answers a repeat from Redis. The hard part is not serving the answer to a different question.

```mermaid
flowchart LR
  P[Prompt] --> E[Embed] --> S[FAISS nearest prompts]
  S --> G{Above threshold, same numbers and negation?}
  G -- yes --> C[Cached answer from Redis]
  G -- no --> M[Call the model] --> W[Store prompt, vector, answer]
```

## What the benchmark says
36 labelled pairs: 18 paraphrases that should hit, 18 look alikes that must not.

![Threshold sweep](results/threshold_sweep.png)

| Threshold | Right hits | Wrong hits | Wrong hits with guard |
|---|---|---|---|
| 0.60 | 100% | 89% | 67% |
| 0.70 | 89% | 72% | 50% |
| 0.80 | 56% | 39% | 17% |
| 0.90 | 6% | 11% | 0% |
| 0.92 | 0% | 11% | 0% |

**Finding:** matching on spelling is not enough. No threshold gives many right hits and no wrong ones. The offline default is therefore a strict 0.92, which in practice serves near exact repeats only. For real paraphrases use a semantic embedder, and pick its threshold from labelled pairs like these before trusting it.

## Run it
```bash
pip install -r requirements.txt
pytest -q
python scripts/benchmark.py
uvicorn semcache.api:app     # POST /complete, GET /stats, dashboard at /
```
Needs Redis. `OPENAI_API_KEY` switches to OpenAI embeddings and `ANTHROPIC_API_KEY` to Claude.

## Limits
- The benchmark covers the offline embedder only. The OpenAI and Claude adapters are tested with stand in clients.
- The guard checks numbers, codes and negation. It cannot tell "helmet" from "bicycle".
- Do not cache personal or time sensitive answers, or give each user their own namespace.
