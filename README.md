<p align="center"><img src="assets/banner.png" alt="ML Evaluation Case Studies: four results that looked ready to ship, and what they really were" width="100%"></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/PyCharm-000000?logo=pycharm&logoColor=white" alt="PyCharm">
<img src="https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle">
<img src="https://img.shields.io/badge/Databricks-FF3621?logo=databricks&logoColor=white" alt="Databricks">
<img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">
</p>

**[Read all four reports in one PDF](ML_Evaluation_Case_Studies.pdf)** · **[Run all four on Kaggle](https://www.kaggle.com/tariksalay/code)** · **[Six AI engineering projects](ai_engineering)**

A model metric is only useful if it survives contact with data the model has never seen. Each case study here starts from a result that looked ready to ship, finds what was inflating it, and ends with a number or a decision that holds up. Every dataset is synthetic and rebuilt by a script in its folder, so all results are reproducible.

## The case studies

<table>
<tr>
<td width="50%" valign="top">

### [01 · Leakage audit](01-leakage-audit-pycharm)
**PyCharm project** · package, scripts, pytest · [PDF report](01-leakage-audit-pycharm/report.pdf)

**Problem:** a loan default model reports a perfect 1.00 AUC.<br>
**Cause:** columns known only after default, a target encoding built on all rows, and repeat customers in train and test.<br>
**Result:** removing one leak per step gives an honest **0.71 AUC** on next year's applicants, with tests that keep the leaks out.

<a href="01-leakage-audit-pycharm"><img src="01-leakage-audit-pycharm/reports/auc_by_step.png" alt="AUC by audit step"></a>
</td>
<td width="50%" valign="top">

### [02 · Benchmark contamination](02-benchmark-contamination-kaggle)
**Kaggle notebook** · [PDF report](02-benchmark-contamination-kaggle/report.pdf)

**Problem:** a new code model gains 8.1 points on a benchmark.<br>
**Cause:** benchmark repositories leaked into the training corpus, and related problems were bootstrapped as independent.<br>
**Result:** on clean repositories the gain is **0.9 points**, and a "significant" lead between two candidates is **not proven** once repositories are resampled.

<a href="02-benchmark-contamination-kaggle"><img src="02-benchmark-contamination-kaggle/figures/gain_by_split.png" alt="Gain by cleaning method"></a>
</td>
</tr>
<tr>
<td width="50%" valign="top">

### [03 · Reward model length bias](03-reward-model-length-bias-databricks)
**Databricks notebook** · [PDF report](03-reward-model-length-bias-databricks/report.pdf)

**Problem:** picking the best of 16 answers with a reward model gives answers people rate no better than a single sample.<br>
**Cause:** the reward model learned that longer means better.<br>
**Result:** a length controlled score keeps answer length flat and lifts the human score with every extra sample.

<a href="03-reward-model-length-bias-databricks"><img src="03-reward-model-length-bias-databricks/figures/best_of_n.png" alt="Best of n curves"></a>
</td>
<td width="50%" valign="top">

### [04 · Review routing per language](04-review-routing-databricks)
**Databricks notebook** · [PDF report](04-review-routing-databricks/report.pdf)

**Problem:** a moderation threshold meets the 5% miss limit on average.<br>
**Cause:** the classifier is much weaker in Turkish, where 18.5% of harmful comments slip through.<br>
**Result:** per language thresholds, chosen on calibration and verified on test, keep **every language under 5%** within the review budget.

<a href="04-review-routing-databricks"><img src="04-review-routing-databricks/figures/per_language_routing.png" alt="Per language routing"></a>
</td>
</tr>
</table>

## What these show
| Skill | Where |
|---|---|
| Leakage detection, group and time based validation | 01 |
| Benchmark decontamination at the source level | 02 |
| Grouped (cluster) bootstrap for model comparisons | 02 |
| Reward modeling (Bradley Terry), best of n selection | 03 |
| Threshold calibration under per group constraints | 04 |
| Reproducible Python: package layout, tests, executed notebooks | all |

## AI engineering projects
<a href="ai_engineering"><img src="assets/ai_engineering.png" alt="Six AI engineering projects; Guardrails, Evals and RAG are highlighted" width="100%"></a>

| Skill | Project | Main result |
|---|---|---|
| ⭐ Guardrails | **[Text to SQL with guardrails](ai_engineering/guardrails)** | 49 attack queries blocked, read only at the database |
| ⭐ Evals | **[Eval set generator from logs](ai_engineering/evals)** | 7 regressions caught before release |
| ⭐ RAG | **[Hybrid search over internal docs](ai_engineering/rag)** | Right section in the top 3 for 88% of questions |
| Agents | [Orchestration with human approval](ai_engineering/agents) | No refund without a person |
| LLMOps | [Semantic caching layer](ai_engineering/llmops) | Shows why spelling similarity is not enough |
| Finetuning | [LoRA fine tuning pipeline](ai_engineering/finetuning) | Both labels right on 42% of new wording (base model 6%, simple baseline 19%) |

What is in each folder: [project index](ai_engineering).

## Run locally
```bash
pip install -r requirements.txt

# 01: PyCharm project
cd 01-leakage-audit-pycharm
python scripts/make_data.py && python scripts/run_audit.py && pytest -q

# 02 to 04: regenerate the data, then open the notebook
cd ../02-benchmark-contamination-kaggle && python make_data.py && jupyter notebook

# PDF reports for all four case studies (after running them)
cd .. && python make_reports.py
```
Each folder's README explains how to run it in its own environment: PyCharm, Kaggle or Databricks. To run them in the browser instead, the [kaggle](kaggle) folder has self contained versions of all four, also published on [Kaggle](https://www.kaggle.com/tariksalay/code).

---
<sub>Author: <a href="https://tariksalay.github.io">Tarik Salay</a> · <a href="https://www.linkedin.com/in/tariksalay/">LinkedIn</a> · MIT License</sub>
