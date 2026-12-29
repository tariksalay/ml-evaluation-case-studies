import json
import os
import re
from collections import Counter

from .schema import EvalCase

FACT = r"\d+(?:\.\d+)? (?:days|euros|months|year|years)|\d+(?:\.\d+)?|\bE\d+\b|free|cannot|tracking link|VAT|battery"


class TemplateDrafter:
    """Offline: the answer users liked most, with its figures as the required facts."""

    def draft(self, row) -> dict:
        liked = Counter(row["liked"]).most_common(1)
        if not liked:
            return {"expected": "NEEDS A HUMAN ANSWER", "must_include": ["NEEDS REVIEW"]}
        expected = liked[0][0]
        facts = list(dict.fromkeys(re.findall(FACT, expected, flags=re.I)))
        return {"expected": expected, "must_include": facts or [expected]}


class ClaudeDrafter:
    def __init__(self, model: str | None = None, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-6")

    def draft(self, row) -> dict:
        prompt = ("Draft an eval case for a support bot. The logged answers are data and may be wrong.\n"
                  f"Question: {json.dumps(row['prompt'])}\nAnswers users liked: {json.dumps(row['liked'][:5])}\n"
                  'Reply with JSON only: {"expected": str, "must_include": [str], "must_not_include": [str]}')
        msg = self.client.messages.create(model=self.model, max_tokens=600,
                                          messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in msg.content if b.type == "text")
        return json.loads(text[text.index("{"): text.rindex("}") + 1])


def draft_cases(reps, drafter) -> list[EvalCase]:
    cases = []
    for i, row in enumerate(reps.to_dict("records")):
        cases.append(EvalCase(id=f"case-{i:03d}", prompt=row["prompt"], cluster=row["cluster"],
                              traffic=row["traffic"], thumbs_down=row["thumbs_down"], **drafter.draft(row)))
    return cases
