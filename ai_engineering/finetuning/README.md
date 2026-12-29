# Finetuning: LoRA pipeline for support ticket triage

**What it solves:** label each support ticket with a category and priority, as JSON, using a small model you can host. The pipeline trains a LoRA adapter, merges it, and benchmarks it against the untouched base model.

```mermaid
flowchart LR
  D[Instruction data] --> Q[Base model, 4 bit on GPU] --> L[Attach LoRA: rank, alpha]
  L --> T[Train, log loss to W&B] --> M[Merge into full precision] --> B[Benchmark base vs merged]
```

## Run it
```bash
pip install -r requirements.txt
python -m loraft.baseline                    # the number to beat
python -m loraft.train                       # Qwen2.5 0.5B, needs a GPU and a model download
python -m loraft.report                      # charts and results table
pytest -q                                    # whole pipeline on a tiny local model, CPU
```
`kaggle_run.ipynb` runs all of it on a free Kaggle GPU.
Set `WANDB_API_KEY` to sync to Weights & Biases. Without it runs are logged offline.

## Choices that keep the benchmark honest
- Train, validation and test use **different sentence templates**, so memorised wording does not count. Test has five unseen templates per category.
- Base and merged models run in the same precision, with the same chat format and the allowed labels in the prompt. Only the adapter differs.
- The loss covers only the answer, not the prompt.
- Merging happens into full precision weights, not the 4 bit ones.
- A simple baseline comes first.

| Model on 300 held out tickets | Category | Priority | Both right |
|---|---|---|---|
| TF-IDF + logistic regression | 40% | 47% | 19% |

New wording defeats word counting. A fine tune is worth keeping only if it clearly beats this.

## Status
The pipeline is tested end to end on a tiny untrained model, which checks the code and says nothing about quality. **The full Qwen run has not been done**, so there are no fine tuned results here yet. The data is synthetic and template based.
