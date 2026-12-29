"""Turn outputs/results.json into the charts and table shown in the README."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .baseline import run as run_baseline
from .data import TOPICS
from .metrics import parse

GREY, BLUE, GREEN, INK = "#a3a19b", "#2a78d6", "#128a6e", "#1f1f1d"
METRICS = [("category", "Category"), ("priority", "Priority"), ("exact", "Both right"), ("valid_json", "Valid JSON")]


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def benchmark_chart(rows, path):
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    width = 0.26
    for i, (name, scores, colour) in enumerate(rows):
        x = [j + (i - 1) * width for j in range(len(METRICS))]
        bars = ax.bar(x, [scores[k] * 100 for k, _ in METRICS], width - 0.02, label=name, color=colour)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK, padding=2)
    ax.set_xticks(range(len(METRICS)), [label for _, label in METRICS])
    ax.set_ylim(0, 112)
    ax.set_ylabel("% of held out tickets")
    style(ax, "Held out tickets, wording never seen in training")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def loss_chart(steps, history, path):
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    ax.plot(range(1, len(steps) + 1), steps, color=BLUE, linewidth=1, label="training batch")
    per_epoch = len(steps) // len(history)
    ax.plot([per_epoch * h["epoch"] for h in history], [h["val_loss"] for h in history], "o-", color=GREEN,
            linewidth=2, markersize=8, label="validation, end of epoch")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    style(ax, "Loss during LoRA training")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion_chart(predictions, path):
    labels = list(TOPICS)
    guesses = labels + ["other"]
    table = [[0] * len(guesses) for _ in labels]
    for row in predictions:
        guess = parse(row["merged"]).get("category")
        table[labels.index(row["label"]["category"])][guesses.index(guess if guess in labels else "other")] += 1
    fig, ax = plt.subplots(figsize=(6.4, 5), dpi=160)
    ax.imshow(table, cmap="Blues")
    ax.set_xticks(range(len(guesses)), guesses, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    top = max(map(max, table))
    for i, line in enumerate(table):
        for j, value in enumerate(line):
            ax.text(j, i, value, ha="center", va="center", color="white" if value > top / 2 else INK)
    ax.set_xlabel("fine tuned model said")
    ax.set_ylabel("true category")
    ax.set_title("Where the fine tuned model is wrong", loc="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="outputs/results.json")
    p.add_argument("--to", default="results")
    args = p.parse_args(argv)
    result = json.loads(Path(args.results).read_text(encoding="utf-8"))
    setup = result["setup"]
    baseline = run_baseline(setup["train_size"], setup["eval_size"])
    rows = [("TF-IDF baseline", baseline, GREY), ("Base model", result["base"], BLUE),
            ("Fine tuned", result["merged"], GREEN)]
    out = Path(args.to)
    out.mkdir(parents=True, exist_ok=True)
    benchmark_chart(rows, out / "benchmark.png")
    loss_chart(result["step_loss"], result["history"], out / "loss.png")
    confusion_chart(result["predictions"], out / "confusion.png")
    table = ["| Model | " + " | ".join(label for _, label in METRICS) + " |", "|---" * 5 + "|"]
    table += [f"| {name} | " + " | ".join(f"{s[k]:.1%}" for k, _ in METRICS) + " |" for name, s, _ in rows]
    (out / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps({**result, "baseline": baseline}, indent=1), encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
