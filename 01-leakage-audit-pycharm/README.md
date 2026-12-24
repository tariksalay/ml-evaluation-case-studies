# 1. Leakage audit of a loan default model (PyCharm project)

> **In short:** a model that scores a perfect AUC is usually leaking. This audit finds three leaks, removes them one at a time, and reports the AUC the model will really have in production.

**[Read the 2 page PDF report](report.pdf)**

An inherited default model reports an AUC of **1.000**. That is not a great model, it is a leak. This project removes one leak per step and re-measures on data the model has not seen, until the number is one the team can rely on.

![AUC by audit step](reports/auc_by_step.png)

| step | test rows | AUC | precision in top 10% | base rate |
|:--|--:|--:|--:|--:|
| 1 inherited pipeline | 1511 | 1.000 | 1.000 | 0.242 |
| 2 drop post outcome columns | 1511 | 0.907 | 0.862 | 0.242 |
| 3 drop customer default rate | 1511 | 0.705 | 0.546 | 0.242 |
| 4 split by customer | 1547 | 0.689 | 0.477 | 0.226 |
| 5 train 2023-24, test 2025 | 2030 | 0.713 | 0.670 | 0.284 |

![Lift in the top 10%](reports/lift_top10.png)

## What the audit found
1. **Post outcome columns.** `days_past_due` and `collections_flag` are only known after a loan defaults. They cannot exist at application time.
2. **Target encoding on all rows.** `customer_default_rate` was computed from every row, test rows included, so each test row carried its own label.
3. **Repeat customers.** The same customer applies up to five times. A random row split puts the same person in train and test; splitting by customer removes that shortcut.
4. **Time.** The model will score next year's applicants, and default rates rise in 2025. Training on 2023 to 2024 and testing on 2025 is the closest estimate of real use: **AUC 0.71**, and the top 10% of scores catch defaults at 2.4 times the base rate.

## Project layout
```
src/leakage_audit/audit.py   splits, encoding and the audit steps
scripts/make_data.py         builds data/loan_applications.csv (synthetic)
scripts/run_audit.py         runs the audit, writes reports/
tests/test_audit.py          guards: no post outcome features, no shared customers, no future data, no test labels in encodings
```

## Run it in PyCharm
1. Open the folder as a project and create a virtual environment from `pyproject.toml` (or `pip install -r ../requirements.txt`).
2. Right click `src` and choose Mark Directory as > Sources Root.
3. Run `scripts/make_data.py`, then `scripts/run_audit.py`.
4. Run the tests with a pytest run configuration on `tests/`.
