# Evals: eval dataset generator from production logs

**What it solves:** hand written test questions rarely match what users ask. This builds the eval set from the logs, puts the busiest and most disliked questions first, waits for a review, and blocks a new model version that breaks an answer the old one got right.

```mermaid
flowchart LR
  L[Logs] --> D[DuckDB: group repeats] --> C[Cluster] --> R[Pick common and disliked prompts]
  R --> E[Draft expected facts] --> H{Human review} --> S[Score versions] --> G[Gate on regressions]
```

## Run it
```bash
pip install -r requirements.txt
python scripts/make_logs.py
python -m evalgen build
streamlit run app.py                # review and approve drafts
python -m evalgen approve-all       # or this shortcut, for the demo only
python -m evalgen run v1
python -m evalgen run v2
python -m evalgen gate v1 v2        # exit code 1 on a regression
pytest -q
```

## What happens on the sample logs
600 synthetic requests become 26 distinct prompts, 14 clusters and 16 draft cases. `v1` and `v2` are simulated models, and `v2` has two mistakes planted (a 14 day return window and a 50 euro shipping limit).

![v1 and v2 pass rates](results/versions.png)

| Version | Cases passed | Weighted by traffic |
|---|---|---|
| v1 | 100% | 100% |
| v2 | 56% | 55% |

The gate reports 7 regressions and fails, all of them from the two planted mistakes.

## Limits
- Clusters are not perfect: against the generator's hidden intent labels they were 90% pure, and one mixed gift card and return questions. That is why each draft uses answers to its own prompt only, and why review comes before scoring.
- Offline drafting copies the most liked answer. With `ANTHROPIC_API_KEY`, Claude drafts instead (tested here with a stand in client).
- Scoring checks required and forbidden facts, not tone or reasoning.
