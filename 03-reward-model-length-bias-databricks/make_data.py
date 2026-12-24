"""Generate synthetic preference pairs and best of 16 candidates for a chat assistant (fully artificial)."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(303)


def responses(n, pad_rate):
    depth = rng.beta(2.5, 2.5, n)                      # how complete the answer really is
    padded = rng.random(n) < pad_rate                  # filler: restating the question, generic caveats
    tokens = np.clip(rng.normal(90 + 320 * depth + 260 * padded, 50), 20, 1500).round()
    bullets = rng.poisson(1 + 4 * depth + 2 * padded)
    cites = (rng.random(n) < 0.2 + 0.4 * depth).astype(int)
    apologizes = (rng.random(n) < 0.25).astype(int)
    quality = 3.0 * depth + 0.4 * cites - 1.1 * padded - 0.3 * apologizes + rng.normal(0, 0.3, n)
    return pd.DataFrame({"tokens": tokens.astype(int), "bullets": bullets, "cites_source": cites,
                         "apologizes": apologizes, "quality": quality})


out = Path(__file__).resolve().parent / "data"
# preference pairs were collected on an older model that rarely padded
n = 3000
a, b = responses(n, 0.06), responses(n, 0.06)
p_a = 1 / (1 + np.exp(-(a.quality - b.quality) / 0.35))
pairs = pd.DataFrame({"pair_id": [f"PR{i:05d}" for i in range(n)]})
for col in ["tokens", "bullets", "cites_source", "apologizes"]:
    pairs[f"{col}_a"], pairs[f"{col}_b"] = a[col], b[col]
pairs["prefers_a"] = (rng.random(n) < p_a).astype(int)
pairs.to_csv(out / "preference_pairs.csv", index=False)

# the current model pads more often; 16 sampled responses per prompt, human scored on a 1 to 10 scale
cands = []
for p in range(300):
    c = responses(16, 0.3)
    c.insert(0, "sample", range(16)); c.insert(0, "prompt_id", f"Q{p:03d}")
    c["human_score"] = np.clip(np.round(5 + 1.6 * (c.quality - 1.4) + rng.normal(0, 0.5, 16)), 1, 10).astype(int)
    cands.append(c.drop(columns="quality"))
pd.concat(cands).to_csv(out / "candidates_best_of_16.csv", index=False)
print("pairs", len(pairs), "candidates", 300 * 16)
