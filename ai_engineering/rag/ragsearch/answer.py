import os
import re

from .text import numbers, tokens

PROMPT = """Answer the question using only the numbered sources.
Put the source number in square brackets at the end of every sentence, like [2].
If the sources do not answer it, reply exactly: I do not know from these documents.

{sources}

Question: {question}"""


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", text.strip()) if s.strip()]


class ExtractiveAnswerer:
    """Offline fallback: quotes the sentences that best match the question."""

    def answer(self, question, chunks, max_sentences: int = 2):
        wanted = set(tokens(question))
        scored = [
            (len(wanted & set(tokens(f"{chunk.section} {s}"))), -rank, s, rank)
            for rank, chunk in enumerate(chunks, start=1)
            for s in sentences(chunk.text)
        ]
        best = [x for x in sorted(scored, reverse=True) if x[0] >= 2][:max_sentences]
        if not best:
            return "I do not know from these documents."
        return " ".join(f"{s.rstrip('.')} [{rank}]." for _, _, s, rank in best)


class ClaudeAnswerer:
    def __init__(self, model: str | None = None, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-6")

    def answer(self, question, chunks):
        sources = "\n\n".join(f"[{i}] ({c.doc}, {c.section}) {c.text}" for i, c in enumerate(chunks, 1))
        msg = self.client.messages.create(
            model=self.model, max_tokens=600,
            messages=[{"role": "user", "content": PROMPT.format(sources=sources, question=question)}])
        return "".join(b.text for b in msg.content if b.type == "text").strip()


def verify(answer: str, chunks, min_overlap: float = 0.6) -> list[str]:
    """Return the problems found. A claim passes only if its cited source contains it."""
    if answer.startswith("I do not know"):
        return []
    problems = []
    for sentence in sentences(answer):
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", sentence)]
        claim = re.sub(r"\s*\[\d+\]", "", sentence)
        if not cited:
            problems.append(f"no citation: {claim}")
            continue
        if any(n < 1 or n > len(chunks) for n in cited):
            problems.append(f"cites a source that does not exist: {claim}")
            continue
        support = " ".join(chunks[n - 1].searchable for n in cited)
        missing = numbers(claim) - numbers(support)
        words = set(tokens(claim))
        overlap = len(words & set(tokens(support))) / max(len(words), 1)
        if missing:
            problems.append(f"number not in source ({', '.join(sorted(missing))}): {claim}")
        elif overlap < min_overlap:
            problems.append(f"weak support ({overlap:.0%}): {claim}")
    return problems
