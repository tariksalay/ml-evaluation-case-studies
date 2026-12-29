"""Compare retrieval stages on the labelled questions: is the right section found, and how high?"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragsearch import build_pipeline
from ragsearch.fusion import reciprocal_rank_fusion

pipe = build_pipeline()
rows = list(csv.DictReader(open(ROOT / "scripts" / "questions.csv", encoding="utf-8")))


def fused(q):
    return reciprocal_rank_fusion([pipe.bm25.search(q, 10), pipe.vectors.search(q, 10)])


STAGES = {
    "BM25 only": lambda q: pipe.bm25.search(q, 10),
    "Vectors only": lambda q: pipe.vectors.search(q, 10),
    "Hybrid (rank fusion)": fused,
    "Hybrid + rerank": lambda q: [c.id for c in pipe.retrieve(q, k=10)],
}

print(f"| Retrieval ({len(rows)} questions) | Hit@1 | Hit@3 | MRR |")
print("|---|---|---|---|")
for name, search in STAGES.items():
    ranks = []
    for row in rows:
        found = [(pipe.chunks[i].doc, pipe.chunks[i].section) for i in search(row["question"])]
        target = (row["doc"], row["section"])
        ranks.append(found.index(target) + 1 if target in found else None)
    hit = lambda k: sum(r is not None and r <= k for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    print(f"| {name} | {hit(1):.2f} | {hit(3):.2f} | {mrr:.2f} |")
