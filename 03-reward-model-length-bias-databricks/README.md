# 3. Best of n with a length biased reward model (Databricks notebook)

> **In short:** a reward model that likes long answers turns best of n into a search for padding. This notebook measures the bias, shows its cost, and removes it with a length controlled score.

**[Read the 2 page PDF report](report.pdf)**

We sample 16 responses per prompt and keep the one the reward model likes best. The reward model agrees with people on 67% of held out pairs, but a rule that simply prefers the longer answer reaches 64%. The notebook [`reward_model_length_bias.ipynb`](reward_model_length_bias.ipynb) shows what that means for selection.

![Best of n](figures/best_of_n.png)

| n | raw reward: human score | raw reward: tokens | length controlled: human score | length controlled: tokens |
|--:|--:|--:|--:|--:|
| 1 | 4.73 | 326 | 4.73 | 326 |
| 4 | 4.72 | 457 | 5.29 | 332 |
| 16 | 4.83 | 543 | 5.58 | 348 |

## Findings
* With the raw reward, best of 16 picks answers 67% longer than a single sample, and people rate them no better: the extra samples are spent on padded answers.
* Removing the reward's linear trend in length keeps the picked length flat and the human score rises with every doubling of n.
* The preference pairs came from an older model that rarely padded, so the reward model never learned that padding is bad. Fresh pairs on current outputs are the durable fix; length control is the stopgap.

## Run it in Databricks
1. Run `python make_data.py` and upload the two CSV files from `data/` to a Unity Catalog volume at `/Volumes/workspace/default/inputs` (Catalog > workspace > default > Volumes).
2. Import `reward_model_length_bias_databricks.py` (Databricks source format) or the `.ipynb` via Workspace > Import, then Run all. Locally the notebook reads `./data`.
