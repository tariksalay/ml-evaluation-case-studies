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

## Results
One run on a Kaggle Tesla T4: Qwen2.5 0.5B Instruct, LoRA rank 16, alpha 32, 3 epochs, 1,500 training tickets, seed 13.

| Model on 300 held out tickets | Category | Priority | Both right | Valid JSON |
|---|---|---|---|---|
| TF-IDF + logistic regression | 39.7% | 47.0% | 19.0% | 100% |
| Base model | 20.3% | 30.7% | 6.0% | 100% |
| **Fine tuned** | **43.7%** | **95.0%** | **42.3%** | **100%** |

The fine tune beats both the base model and the simple baseline, mostly because it learned priority.

![Benchmark of the three models on unseen wording](results/benchmark.png)

**Category is still weak.** The fine tuned model answers `repair` for 210 of 300 tickets. It gets all 60 repair tickets and 49 of 62 billing tickets right, but only 11 of 58 account, 6 of 57 warranty and 5 of 63 delivery tickets. The base model answers `account` for 297 of 300.

<img src="results/confusion.png" alt="Confusion matrix of true and predicted category for the fine tuned model" width="520">

**The loss did not show this.** Training and validation loss both fell close to zero. Validation has only one sentence template per category, so it was too narrow to reveal how poorly category carries over to new wording. More varied training and validation sentences would be the first thing to try; that has not been done.

![Training and validation loss](results/loss.png)

All numbers and every prediction are in [results/results.json](results/results.json).

## Status
The full run is done, once, with one seed. The pipeline is also tested on a tiny untrained model, which checks the code and says nothing about quality. The data is synthetic and template based, so these numbers say nothing about real tickets.
