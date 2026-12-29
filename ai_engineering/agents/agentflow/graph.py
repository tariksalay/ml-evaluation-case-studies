from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import tools

MAX_STEPS = 8


class State(TypedDict, total=False):
    task: str
    customer: str
    thread_id: str
    action: dict
    observations: list[dict]
    result: str
    status: str


def build_graph(planner, memory, ledger, checkpointer):
    def plan(state):
        action = planner.next_action(state["task"], state.get("observations", []),
                                     memory.recall(state["customer"]))
        return {"action": action}

    def act(state):
        action = state["action"]
        name, args = action.get("tool", ""), action.get("args", {})
        approved = None
        spec = tools.REGISTRY.get(name)
        if spec and spec.needs_approval:
            # The graph stops here. On resume the node runs again from its first line,
            # so nothing with a side effect may come before this call.
            approved = interrupt({"tool": name, "args": args}) is True
        if approved is False:
            ok, output = False, {"error": "a person rejected this action"}
        else:
            try:
                ok, output = True, tools.call(name, args, ledger)
            except tools.ToolError as err:
                ok, output = False, {"error": str(err)}
        ledger.log(state["thread_id"], name, args, ok, output, approved)
        seen = {"tool": name, "ok": ok, "output": output}
        return {"observations": state.get("observations", []) + [seen]}

    def reflect(state):
        """Decide whether to keep going. A failed tool goes back to the planner, up to a limit."""
        if len(state.get("observations", [])) >= MAX_STEPS:
            return {"status": "stopped", "result": "step limit reached, handed to a person"}
        return {}

    def finish(state):
        memory.remember(state["customer"], f"{state['task']} -> {state['action']['final']}")
        return {"status": "done", "result": state["action"]["final"]}

    graph = StateGraph(State)
    for name, node in [("plan", plan), ("act", act), ("reflect", reflect), ("finish", finish)]:
        graph.add_node(name, node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", lambda s: "finish" if "final" in s["action"] else "act")
    graph.add_edge("act", "reflect")
    graph.add_conditional_edges("reflect", lambda s: END if s.get("status") == "stopped" else "plan")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
