import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loraft import train
from loraft.data import generate
from loraft.metrics import parse, score
from loraft.tiny import build


def test_splits_share_no_ticket_text():
    seen = {r["text"] for r in generate("train", 600)}
    for split in ("val", "test"):
        assert not seen & {r["text"] for r in generate(split, 200)}


def test_parsing_and_scoring():
    assert parse('sure {"category": "repair", "priority": "low"} bye')["category"] == "repair"
    assert parse("no json here") == {}
    rows = [{"label": {"category": "repair", "priority": "low"}}]
    assert score(['{"category": "repair", "priority": "high"}'], rows) == {
        "valid_json": 1.0, "category": 1.0, "priority": 0.0, "exact": 0.0}


def test_whole_pipeline_on_a_tiny_model(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    result = train.main(["--model", build(str(tmp_path / "base")), "--out", str(tmp_path / "out"),
                         "--epochs", "4", "--train-size", "64", "--eval-size", "8", "--lr", "0.01"])
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    assert (tmp_path / "out" / "adapter" / "adapter_config.json").exists()
    assert (tmp_path / "out" / "merged" / "model.safetensors").exists()
