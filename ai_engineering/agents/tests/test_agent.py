import sys
from pathlib import Path
from types import SimpleNamespace as NS

import fakeredis
import pytest
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentflow.planner import ClaudePlanner, RulePlanner
from agentflow.service import AgentService
from agentflow.store import Ledger, Memory


@pytest.fixture
def make(tmp_path):
    def build(planner=None):
        memory = Memory(fakeredis.FakeRedis(decode_responses=True))
        ledger = Ledger(f"sqlite:///{tmp_path}/test.db")
        return AgentService(planner or RulePlanner(), memory, ledger, InMemorySaver())

    return build


def refunded(state):
    return [s for s in state["steps"] if s["tool"] == "issue_refund" and s["ok"]]


def test_refund_waits_for_a_person(make):
    agent = make()
    state = agent.start("t1", "ana", "Please refund order PW-1001")
    assert state["status"] == "waiting_for_approval" and not refunded(state)
    state = agent.decide("t1", True)
    assert state["status"] == "done" and len(refunded(state)) == 1
    assert "59.00 euros" in state["result"]


def test_rejection_moves_no_money(make):
    agent = make()
    agent.start("t1", "ana", "Please refund order PW-1001")
    state = agent.decide("t1", False)
    assert state["status"] == "done" and not refunded(state)


def test_same_order_is_never_refunded_twice(make):
    agent = make()
    for thread in ("a", "b"):
        agent.start(thread, "ana", "Refund PW-1003 please")
        state = agent.decide(thread, True)
    assert not refunded(state)
    assert any("already refunded" in str(s["output"]) for s in state["steps"])


def test_late_return_and_unknown_order_never_reach_the_refund_tool(make):
    agent = make()
    for thread, task in (("late", "Refund PW-1002"), ("none", "Refund PW-9999")):
        state = agent.start(thread, "bo", task)
        assert state["status"] == "done"
        assert "issue_refund" not in [s["tool"] for s in state["steps"]]


def test_decision_without_a_pending_action_is_refused(make):
    agent = make()
    agent.start("t1", "ana", "Hello, where is my parcel?")
    with pytest.raises(ValueError):
        agent.decide("t1", True)


def test_a_misbehaving_planner_is_stopped_and_cannot_overpay(make):
    class Greedy:
        def next_action(self, task, observations, history):
            return {"tool": "issue_refund", "args": {"order_id": "PW-1001", "amount": 999}}

    agent = make(Greedy())
    state = agent.start("t1", "x", "give me money")
    while state["status"] == "waiting_for_approval":
        state = agent.decide("t1", True)
    assert state["status"] == "stopped" and not refunded(state)


def test_claude_planner_parses_json_and_survives_noise():
    def client(text):
        return NS(messages=NS(create=lambda **_: NS(content=[NS(type="text", text=text)])))

    good = ClaudePlanner(client=client('Sure: {"final": "done"}'))
    assert good.next_action("t", [], []) == {"final": "done"}
    assert ClaudePlanner(client=client("no idea")).next_action("t", [], [])["tool"] == "invalid"
