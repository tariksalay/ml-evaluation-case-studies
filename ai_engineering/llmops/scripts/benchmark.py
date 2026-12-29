"""How often would the cache serve a right or a wrong answer at each similarity threshold?"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from semcache.embed import LocalEmbedder
from semcache.guard import same_facts

embedder = LocalEmbedder()
pairs = list(csv.DictReader(open(ROOT / "scripts" / "pairs.csv", encoding="utf-8")))
scored = [(float(embedder.embed(p["first"]) @ embedder.embed(p["second"])),
           same_facts(p["first"], p["second"]), p["same_answer"] == "1") for p in pairs]


def rates(threshold, guard):
    served = [(score >= threshold and (facts or not guard), same) for score, facts, same in scored]
    good = sum(s for s, same in served if same) / sum(same for _, same in served)
    bad = sum(s for s, same in served if not same) / sum(not same for _, same in served)
    return good, bad


thresholds = [t / 100 for t in range(50, 100, 2)]
print("| Threshold | Right hits | Wrong hits | Wrong hits with guard |")
print("|---|---|---|---|")
for t in (0.60, 0.70, 0.80, 0.90, 0.92):
    print(f"| {t:.2f} | {rates(t, False)[0]:.0%} | {rates(t, False)[1]:.0%} | {rates(t, True)[1]:.0%} |")

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
ax.plot(thresholds, [rates(t, True)[0] for t in thresholds], color="#2a78d6", lw=2,
        label="Right answer served (paraphrase)")
ax.plot(thresholds, [rates(t, False)[1] for t in thresholds], color="#e34948", lw=2,
        label="Wrong answer served, similarity only")
ax.plot(thresholds, [rates(t, True)[1] for t in thresholds], color="#e34948", lw=2, ls="--",
        label="Wrong answer served, with guard")
ax.set_xlabel("Similarity threshold")
ax.set_ylabel("Share of pairs")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, 1)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
ax.set_title("Cache hits on 36 labelled prompt pairs (offline embedder)")
fig.tight_layout()
fig.savefig(ROOT / "results" / "threshold_sweep.png")
