"""Generate synthetic moderation data: classifier scores and human labels per language (fully artificial)."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(404)
langs = {"en": (16000, 0.10, 2.6), "de": (6000, 0.09, 2.2), "es": (5500, 0.11, 2.1), "tr": (4500, 0.12, 1.3)}
rows = []
for lang, (n, rate, sep) in langs.items():
    harmful = rng.random(n) < rate
    logit = rng.normal(-2.2, 1.0, n) + sep * harmful * rng.normal(1.6, 0.35, n)   # sep: how well the model separates
    score = 1 / (1 + np.exp(-logit))
    for h, s in zip(harmful, score):
        rows.append({"comment_id": f"M{len(rows):06d}", "language": lang, "score": round(float(s), 4), "harmful": int(h)})
df = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df["split"] = np.where(rng.random(len(df)) < 0.5, "calibration", "test")
df.to_csv(Path(__file__).resolve().parent / "data" / "moderation_scores.csv", index=False)
print(len(df), "comments")
