# 4. Human review routing for a moderation classifier (Databricks notebook)

> **In short:** a threshold that passes on average can fail for one group. This notebook checks a moderation threshold per language and replaces it with per language thresholds that are verified on held out data.

**[Read the 2 page PDF report](report.pdf)**

Comments scored 0.9 or more are removed, comments below a lower threshold are published, and the rest go to human reviewers. Limits: **at most 5% of harmful comments published unreviewed in every language**, and **at most 25% of comments reviewed**. The notebook [`review_routing_per_language.ipynb`](review_routing_per_language.ipynb) checks the global threshold per language and replaces it.

![Per language routing](figures/per_language_routing.png)

| language | global 0.25: missed | per language: missed | per language: reviewed |
|:--|--:|--:|--:|
| de | 1.9% | 2.3% | 16.9% |
| en | 0.5% | 3.2% | 10.6% |
| es | 4.7% | 4.7% | 20.4% |
| tr | **18.5%** | 2.3% | 58.7% |

(test split; overall review share with per language thresholds: 20.1%)

## Findings
* The global threshold of 0.25 passes on average (4.4% missed) and misses 18.5% of harmful Turkish comments.
* The single threshold that protects Turkish (0.10) would send 52% of all comments to review, double the budget.
* Per language thresholds chosen on the calibration split meet every limit on the untouched test split. Tuning exactly to 5% overfits the calibration split, so they are tuned to 4%.
* Turkish still needs 59% of its comments reviewed: the classifier needs more Turkish training data, and thresholds should be recalibrated after each model update.

## Run it in Databricks
1. Run `python make_data.py` and upload `data/moderation_scores.csv` to the volume `/Volumes/workspace/default/inputs`.
2. Import `review_routing_per_language_databricks.py` or the `.ipynb` via Workspace > Import, then Run all.
