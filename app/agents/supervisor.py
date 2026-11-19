from typing import Any

from app.agents.state import AgentState, Route

MAX_REPAIRS = 1


def route(state: AgentState) -> Route:
    """Pick the next node. Check these rules in order; the first match wins.

    Rules (tests/unit/test_supervisor.py checks each one):
    1. outcome is already set (a node failed)                 -> "finish"
    2. step >= max_steps                                       -> "finish"
    3. retrieval_done is not True                              -> "retrieve"
    4. allow_tools is True, tools_done is not True, and
       len(tool_calls) < max_tool_calls                        -> "tools"
    5. draft is None                                           -> "synthesize"
    6. verification is None                                    -> "verify"
    7. verification failed and repairs < MAX_REPAIRS           -> "synthesize"
    8. otherwise                                               -> "finish"

    Missing keys use these defaults: step 0, max_steps 8, allow_tools False,
    max_tool_calls 0, tool_calls [], repairs 0, draft/verification/outcome None.
    """
    if state.get("outcome") is not None:
        return "finish"
    if state.get("step", 0) >= state.get("max_steps", 8):
        return "finish"
    if state.get("retrieval_done") is not True:
        return "retrieve"

    allow_tools = state.get("allow_tools", False)
    tools_done = state.get("tools_done", False)
    num_calls = len(state.get("tool_calls", []))
    max_tools = state.get("max_tool_calls", 0)
    if allow_tools and not tools_done and num_calls < max_tools:
        return "tools"
    if state.get("draft") is None:
        return "synthesize"
    verification = state.get("verification")
    if verification is None:
        return "verify"
    if not verification["passed"] and state.get("repairs", 0) < MAX_REPAIRS:
        return "synthesize"
    return "finish"


def supervisor_node(state: AgentState) -> dict[str, Any]:
    """The graph node. Return {"route": route(state), "step": <step + 1>}.

    Compute the route from the state as it is now (before counting this visit).
    """
    return {"route": route(state), "step": state.get("step", 0) + 1}
