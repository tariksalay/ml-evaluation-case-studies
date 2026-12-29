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
pytest -q                                    # whole pipeline on a tiny local model, CPU
```
Set `WANDB_API_KEY` to sync to Weights & Biases. Without it runs are logged offline.

## Choices that keep the benchmark honest
- Train, validation and test use **different sentence templates**, so memorised wording does not count.
- The loss covers only the answer, not the prompt.
- Merging happens into full precision weights, not the 4 bit ones.
- A simple baseline comes first.

| Model on 200 held out tickets | Category | Priority | Both right |
|---|---|---|---|
| TF-IDF + logistic regression | 45% | 97% | 44% |

Category is the hard part: new wording defeats word counting. A fine tune is worth keeping only if it clearly beats this.

## Status
The pipeline is tested end to end on a tiny untrained model, which checks the code and says nothing about quality. **The full Qwen run has not been done**, so there are no fine tuned results here yet. The data is synthetic and template based.
