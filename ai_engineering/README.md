# AI engineering projects

Six small systems, one per skill. They share a fictional bike shop, Pedalworks, and all data is synthetic.

| Skill | Project | What it solves | Main result |
|---|---|---|---|
| RAG | [Hybrid search over internal docs](rag) | Answers that cite the right document | Right section in the top 3 for 88% of 24 questions |
| Agents | [Orchestration with approval](agents) | An agent that cannot refund on its own | No refund without a person, no double refund |
| LLMOps | [Semantic caching layer](llmops) | Paying twice for the same question | Spelling similarity alone is not safe for paraphrases |
| Evals | [Eval set generator](evals) | Test cases that match real traffic | Catches 7 regressions planted through two mistakes |
| Finetuning | [LoRA pipeline](finetuning) | A small model for ticket triage | Baseline to beat: 19% both labels right. Full training run not done yet |
| Guardrails | [Text to SQL](guardrails) | Model written SQL that cannot do damage | Unsafe test queries blocked, read only at the database |

## Run
Each folder is independent. Use a virtual environment per project:

```bash
cd rag                      # or any other folder
pip install -r requirements.txt
pytest -q
```

## What has and has not been tested
Everything runs offline, without API keys. The adapters for hosted services (Claude, Cohere, Pinecone, OpenAI) are not tested against the live services. Each folder's README lists its own limits.
