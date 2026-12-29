import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalgen import demo_models, score
from evalgen.cluster import cluster, load_logs, representatives
from evalgen.draft import ClaudeDrafter, TemplateDrafter, draft_cases
from evalgen.schema import EvalCase

LOGS = Path(__file__).resolve().parents[1] / "data" / "production_logs.csv"


def case(**kw):
    base = dict(id="c", prompt="what is your return policy", cluster=0, traffic=5, thumbs_down=1,
                expected="30 days", must_include=["30 days"], approved=True)
    return EvalCase(**{**base, **kw})


def test_numbers_match_whole_values_only():
    assert not score.contains("Within 30 days", "3")
    assert score.contains("It costs 5.90 euros.", "5.90 euros")
    assert not score.contains("It costs 45.50", "45")


def test_unreviewed_cases_cannot_gate(tmp_path):
    with pytest.raises(ValueError):
        score.run([case(approved=False)], demo_models.v1, "v1", tmp_path / "e.db")


def test_planted_regression_is_caught(tmp_path):
    db = tmp_path / "e.db"
    score.run([case()], demo_models.v1, "v1", db)
    score.run([case()], demo_models.v2, "v2", db)
    assert [r["case_id"] for r in score.regressions(db, "v1", "v2")] == ["c"]
    assert score.regressions(db, "v1", "v1") == []


def test_pipeline_builds_cases_from_logs():
    prompts = load_logs(LOGS)
    assert prompts["traffic"].sum() == 600
    cases = draft_cases(representatives(prompts, cluster(prompts)), TemplateDrafter())
    assert cases and not any(c.approved for c in cases)


def test_claude_drafter_parses_json():
    text = '{"expected": "30 days", "must_include": ["30 days"], "must_not_include": ["60 days"]}'
    client = NS(messages=NS(create=lambda **_: NS(content=[NS(type="text", text=text)])))
    out = ClaudeDrafter(client=client).draft({"prompt": "returns", "liked": []})
    assert out["must_not_include"] == ["60 days"]
