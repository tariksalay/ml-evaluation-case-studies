"""Two prompts can look almost identical and still need different answers."""
import re

NEGATIONS = {"not", "no", "never", "without", "cannot", "dont", "don't", "isn't", "can't", "won't"}


def signature(text: str) -> tuple:
    words = re.findall(r"[a-z']+", text.lower())
    codes = re.findall(r"\b[a-z]*\d+(?:[.\-:]\d+)*[a-z]*\b", text.lower())  # amounts, order ids, E42
    return tuple(sorted(codes)), sum(w in NEGATIONS or w.endswith("n't") for w in words) % 2


def same_facts(a: str, b: str) -> bool:
    return signature(a) == signature(b)
