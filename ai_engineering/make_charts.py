"""Rebuild the RAG and Evals charts shown in the READMEs from the code itself.

Run from this folder, with rag/ and evals/ requirements and matplotlib installed.
"""
import csv
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "rag"), str(ROOT / "evals")]

from evalgen import demo_models, score  # noqa: E402
from evalgen.schema import EvalCase  # noqa: E402
from ragsearch import build_pipeline  # noqa: E402
from ragsearch.fusion import reciprocal_rank_fusion  # noqa: E402

GREY, BLUE, GREEN, INK = "#a3a19b", "#2a78d6", "#128a6e", "#1f1f1d"


def grouped_bars(groups, series, title, path, fmt, top):
    fig, ax = plt.subplots(figsize=(9, 4), dpi=160)
    width = 0.8 / len(series)
    for i, (name, values, colour) in enumerate(series):
        x = [j - 0.4 + width * (i + 0.5) for j in range(len(groups))]
        bars = ax.bar(x, values, width - 0.02, label=name, color=colour)
        ax.bar_label(bars, fmt=fmt, fontsize=8, color=INK, padding=2)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, top)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def retrieval():
    pipe = build_pipeline()
    rows = list(csv.DictReader(open(ROOT / "rag" / "scripts" / "questions.csv", encoding="utf-8")))
    stages = [
        ("BM25 only", lambda q: pipe.bm25.search(q, 10), GREY),
        ("Vectors only", lambda q: pipe.vectors.search(q, 10), BLUE),
        ("Hybrid + rerank", lambda q: [c.id for c in pipe.retrieve(q, k=10)], GREEN),
    ]
    series = []
    for name, search, colour in stages:
        ranks = []
        for row in rows:
            found = [(pipe.chunks[i].doc, pipe.chunks[i].section) for i in search(row["question"])]
            target = (row["doc"], row["section"])
            ranks.append(found.index(target) + 1 if target in found else None)
        hit = lambda k: sum(r is not None and r <= k for r in ranks) / len(ranks)  # noqa: E731
        series.append((name, [hit(1), hit(3), sum(1 / r for r in ranks if r) / len(ranks)], colour))
    grouped_bars(["Hit@1", "Hit@3", "MRR"], series, f"Finding the right section, {len(rows)} questions",
                 ROOT / "rag" / "results" / "retrieval.png", "%.2f", 1.05)


def versions():
    text = (ROOT / "evals" / "data" / "cases.jsonl").read_text(encoding="utf-8")
    # Approved in memory for the chart only; the file keeps its drafts unapproved.
    cases = [EvalCase.model_validate_json(line).model_copy(update={"approved": True}) for line in text.splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        results = [score.run(cases, getattr(demo_models, v), v, Path(tmp) / "runs.duckdb") for v in ("v1", "v2")]
    series = [(r["version"], [100 * r["pass_rate"], 100 * r["traffic_weighted"]], colour)
              for r, colour in zip(results, (GREY, BLUE))]
    grouped_bars(["Cases passed (%)", "Weighted by traffic (%)"], series, "The new version breaks what worked before",
                 ROOT / "evals" / "results" / "versions.png", "%.0f", 112)


if __name__ == "__main__":
    retrieval()
    versions()
