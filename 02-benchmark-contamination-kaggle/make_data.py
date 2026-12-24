"""Generate a synthetic code benchmark: problems grouped by source repository (fully artificial)."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(72)
n_repos = 90
sizes = rng.integers(2, 9, n_repos)
leaked = rng.random(n_repos) < 0.22            # repository was crawled into the new training corpus
repo_skill = rng.normal(0, 0.9, n_repos)         # how hard the repository's problems are
x_fit = rng.normal(0, 0.6, n_repos)              # how well each candidate happens to suit a repository
y_fit = rng.normal(0, 0.6, n_repos)
sig = lambda v: 1 / (1 + np.exp(-v))
rows = []
for r in range(n_repos):
    for k in range(sizes[r]):
        ov = 0.15 + 0.85 * rng.beta(1.5, 1.8) if leaked[r] else 0.35 * rng.beta(1, 12)
        base = -0.1 + repo_skill[r] + rng.normal(0, 0.6)
        u = rng.random()
        mem = (1.3 + 1.8 * ov) if leaked[r] else 0.0
        rows.append(dict(
            problem_id=f"PRB{len(rows):04d}", repo=f"repo_{r:03d}",
            language=rng.choice(["python", "javascript", "go", "rust"], p=[0.45, 0.3, 0.15, 0.1]),
            solution_overlap=round(ov, 3),
            v1_pass=int(rng.random() < sig(base)),
            v2_pass=int(rng.random() < sig(base + 0.10 + mem)),
            cand_x_pass=int(u < sig(base + 0.35 + x_fit[r] + 0.12 + 0.9 * mem)),
            cand_y_pass=int(u < sig(base + 0.35 + y_fit[r] + 0.4 * mem)),
        ))
out = Path(__file__).resolve().parent / "data" / "code_benchmark_results.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(len(rows), "problems written to", out)
