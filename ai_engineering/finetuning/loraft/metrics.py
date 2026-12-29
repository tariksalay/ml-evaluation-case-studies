import json


def parse(output: str) -> dict:
    """First JSON object in the output, or an empty dict when there is none."""
    start = output.find("{")
    if start < 0:
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(output[start:])
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def score(outputs: list[str], rows: list[dict]) -> dict:
    parsed = [parse(o) for o in outputs]
    n = len(rows)
    return {
        "valid_json": sum(bool(p) for p in parsed) / n,
        "category": sum(p.get("category") == r["label"]["category"] for p, r in zip(parsed, rows)) / n,
        "priority": sum(p.get("priority") == r["label"]["priority"] for p, r in zip(parsed, rows)) / n,
        "exact": sum(p == r["label"] for p, r in zip(parsed, rows)) / n,
    }
