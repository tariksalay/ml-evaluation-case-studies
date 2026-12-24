# 2. Benchmark contamination in a code model evaluation (Kaggle notebook)

> **In short:** before publishing a benchmark gain, check whether the benchmark is in the training data. This notebook removes contaminated sources, re-measures the gain, and shows why related test items must be resampled together.

**[Read the 2 page PDF report](report.pdf)**

A new model version passes **8.1 points** more problems on a 431 problem code benchmark. The notebook [`benchmark_contamination.ipynb`](benchmark_contamination.ipynb) checks how much of that gain comes from benchmark repositories that leaked into the training corpus, then uses the clean set to decide between two release candidates.

![Gain by split](figures/gain_by_split.png)

| split | problems | gain (points) |
|:--|--:|--:|
| all problems | 431 | 8.1 |
| overlap >= 0.3 only | 81 | 32.1 |
| problem level cleaning, cutoff 0.3 | 350 | 2.6 |
| repository level cleaning, cutoff 0.3 | 335 | 0.9 |
| repository level cleaning, cutoff 0.5 | 335 | 0.9 |

## Findings
* Problems that overlap with the training corpus gain 32 points. Dropping only those still leaves a contaminated gain, because the rest of a leaked repository shares code with them. Removing whole repositories gives 0.9 points, the same at both cutoffs, and its 95% interval includes zero.
* **Candidate X vs Y:** X leads by 5.1 points on clean repositories. A bootstrap over problems gives an interval of 1.2 to 9.0 points, but problems from one repository are related; a bootstrap over repositories gives -0.3 to 10.3. The lead is not proven yet.

![Intervals](figures/x_vs_y_intervals.png)

## Run it on Kaggle
1. Run `python make_data.py` locally and upload `data/code_benchmark_results.csv` as a Kaggle Dataset named `code-benchmark-results`.
2. Create a notebook, import `benchmark_contamination.ipynb` and attach the dataset. The notebook reads from `/kaggle/input/...` when it exists and from `./data` otherwise.
