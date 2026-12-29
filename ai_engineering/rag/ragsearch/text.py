import re

STOPWORDS = set(
    "a an and any are as at be before by can do does for from how i if in is it its me my "
    "of on or our should so that the their them there they this to we what when where which "
    "who will with you your".split()
)


def stem(word: str) -> str:
    """A deliberately light stemmer: plural and common verb endings only."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOPWORDS]


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))
