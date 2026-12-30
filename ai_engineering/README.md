# AI engineering projects

<p align="center"><img src="../assets/ai_engineering.png" alt="Six AI engineering projects with one key number each; Guardrails, Evals and RAG are highlighted" width="100%"></p>

Six small systems, one per skill. They share a fictional bike shop, Pedalworks, and all data is synthetic.

## Highlights
| Project | What it solves | Main result |
|---|---|---|
| ⭐ **[Guardrails: text to SQL](guardrails)** | Model written SQL that cannot do damage | 49 attack queries blocked, read only at the database |
| ⭐ **[Evals: eval set generator](evals)** | Test cases that match real traffic | Catches 7 regressions coming from two planted mistakes |
| ⭐ **[RAG: hybrid search](rag)** | Answers that cite the right document | Right section in the top 3 for 88% of 24 questions |

## Also here
| Project | What it solves | Main result |
|---|---|---|
| [Agents: approval in the loop](agents) | An agent that cannot refund on its own | No refund without a person, no double refund |
| [LLMOps: semantic cache](llmops) | Paying twice for the same question | Spelling similarity alone is not safe for paraphrases |
| [Finetuning: LoRA pipeline](finetuning) | A small model for ticket triage | Both labels right on 42% of new wording, up from 6% before training. Category is still weak |

## What is inside
| Folder | Code | Built with | Visuals and data | Tests |
|---|---|---|---|---|
| [guardrails](guardrails) | syntax tree guard, read only execution, confidence check, API | sqlglot, SQLAlchemy, Postgres, FastAPI | flow diagram, sample shop database | 72 |
| [evals](evals) | log clustering, case drafting, scoring, release gate, review app | DuckDB, pandas, Pydantic, Streamlit | version chart, 600 log rows | 5 |
| [rag](rag) | chunking, BM25, vectors, rank fusion, rerank, citation check, API | LangChain splitters, rank_bm25, FastAPI | retrieval chart, 8 documents, 24 questions | 6 |
| [agents](agents) | plan, act, reflect graph, typed tools, memory, audit log, worker | LangGraph, Redis, Postgres, Celery, FastAPI | flow diagram | 7 |
| [llmops](llmops) | embed, search, guard, cache, API, dashboard | FAISS, Redis, FastAPI | threshold chart, 36 labelled pairs | 8 |
| [finetuning](finetuning) | data, baseline, LoRA training, merge, benchmark, report | PyTorch, Transformers, PEFT, W&B | results charts, Kaggle notebook, synthetic tickets | 3 |

## Run
Each folder is independent. Use a virtual environment per project:

```bash
cd rag                      # or any other folder
pip install -r requirements.txt
pytest -q
```
`python make_charts.py` rebuilds the RAG and Evals charts.

## What has and has not been tested
The tests run offline, without API keys. The fine tuning run needed a GPU and was done once on Kaggle. The adapters for hosted services (Claude, Cohere, Pinecone, OpenAI) are not tested against the live services. Each folder's README lists its own limits.
