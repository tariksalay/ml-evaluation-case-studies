"""Run the leakage audit and write the results table and chart to reports/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "common"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_style as ps
from leakage_audit.audit import load, run_audit

ps.apply()
df = load(ROOT / "data" / "loan_applications.csv")
results = run_audit(df)
print(results.to_string(index=False))
results.to_csv(ROOT / "reports" / "audit_results.csv", index=False)

# chart: one bar per audit step, the leak removed written beside it
removed = ["all leaks present", "removed: post outcome columns", "removed: target encoding on all rows",
           "removed: same customer in train and test", "tested on the next year (honest estimate)"]
labels = ["Inherited pipeline", "Drop post outcome columns", "Drop customer default rate", "Split by customer", "Train 2023-24, test 2025"]
colors = [ps.RED, ps.GRAY, ps.GRAY, ps.GRAY, ps.BLUE]
fig, ax = plt.subplots(figsize=(9, 4.2))
y = list(range(len(results)))[::-1]
ax.barh(y, results["auc"] - 0.5, left=0.5, height=0.5, color=colors)
for yi, auc, note in zip(y, results["auc"], removed):
    ax.text(auc + 0.008, yi, f"{auc:.3f}", va="center", fontsize=10.5, fontweight="bold")
    ax.text(auc + 0.085, yi, note, va="center", fontsize=9.5, color=ps.MUTED)
ax.set_yticks(y, labels)
ax.set_xlim(0.5, 1.36); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.axvline(0.5, color=ps.GRAY, lw=0.8)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Test AUC (0.5 = random guessing)")
ax.set_title("A perfect AUC was three leaks; the honest model scores 0.71")
ps.subtitle(ax, "Each step removes one leak and re-measures on data the model has not seen")
fig.savefig(ROOT / "reports" / "auc_by_step.png")

# chart 2: how much better than random is the top 10% of scores
fig, ax = plt.subplots(figsize=(9, 3.2))
lift = results["precision_top10"] / results["base_rate"]
ax.barh(y, lift, height=0.5, color=colors)
for yi, v, p, b in zip(y, lift, results["precision_top10"], results["base_rate"]):
    ax.text(v + 0.05, yi, f"{v:.1f}x   ({p:.0%} defaults in the top 10% vs {b:.0%} overall)", va="center", fontsize=9.5)
ax.set_yticks(y, labels); ax.set_xlim(0, 6.2); ax.grid(axis="y", visible=False)
ax.axvline(1, color=ps.GRAY, lw=0.8, ls="--"); ax.text(1.05, max(y) + 0.42, "random", color=ps.MUTED, fontsize=9)
ax.set_xlabel("Lift in the top 10% of scores (defaults caught vs the base rate)")
ax.set_title("The honest model still finds defaults at 2.4x the base rate")
fig.savefig(ROOT / "reports" / "lift_top10.png")
