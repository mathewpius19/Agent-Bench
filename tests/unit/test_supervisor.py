"""AI-provided test cases; learner owns route and supervisor_node."""

from typing import Any

import pytest

from app.agents.state import AgentState
from app.agents.supervisor import route, supervisor_node

DRAFT = {"answer": "x", "cited_chunk_ids": ["c1"], "insufficient_evidence": False}
PASSED = {"passed": True, "reasons": []}
FAILED = {"passed": False, "reasons": ["untraceable amounts: ['35.00']"]}
CALL = {
    "tool": "t",
    "status": "ok",
    "arguments": {},
    "output": {},
    "error": None,
    "duration_ms": 1.0,
}


def state(**overrides: Any) -> AgentState:
    base: dict[str, Any] = {
        "question": "q",
        "corpus": "c",
        "allow_tools": False,
        "max_steps": 8,
        "max_tool_calls": 4,
        "step": 1,
        "retrieval_done": True,
        "tool_calls": [],
        "tools_done": False,
        "draft": None,
        "verification": None,
        "repairs": 0,
        "outcome": None,
    }
    base.update(overrides)
    return base  # type: ignore[return-value]


@pytest.mark.parametrize(
    "overrides,expected",
    [
        # 1. a failed node ends the run, even mid-way
        ({"outcome": "failed", "retrieval_done": False}, "finish"),
        # 2. step limit beats everything below it
        ({"step": 8, "retrieval_done": False}, "finish"),
        ({"step": 9}, "finish"),
        # 3. retrieve first
        ({"retrieval_done": False}, "retrieve"),
        ({"retrieval_done": False, "step": 0}, "retrieve"),
        # 4. tools while allowed, not done, and under budget
        ({"allow_tools": True}, "tools"),
        ({"allow_tools": True, "tools_done": True}, "synthesize"),
        ({"allow_tools": True, "tool_calls": [CALL] * 4}, "synthesize"),
        ({"allow_tools": False}, "synthesize"),
        # 5-6. draft, then verify
        ({"draft": DRAFT}, "verify"),
        # 7. one repair after a failed verification
        ({"draft": DRAFT, "verification": FAILED, "repairs": 0}, "synthesize"),
        ({"draft": DRAFT, "verification": FAILED, "repairs": 1}, "finish"),
        # 8. verified
        ({"draft": DRAFT, "verification": PASSED}, "finish"),
    ],
)
def test_route(overrides: dict[str, Any], expected: str) -> None:
    assert route(state(**overrides)) == expected


def test_missing_keys_use_defaults() -> None:
    assert route({"question": "q"}) == "retrieve"  # type: ignore[typeddict-item]
    assert route({"question": "q", "retrieval_done": True}) == "synthesize"  # type: ignore[typeddict-item]


def test_supervisor_node_counts_the_visit_after_routing() -> None:
    assert supervisor_node(state(step=7, retrieval_done=False)) == {"route": "retrieve", "step": 8}
    assert supervisor_node(state(step=8, retrieval_done=False)) == {"route": "finish", "step": 9}
    assert supervisor_node({"question": "q"}) == {"route": "retrieve", "step": 1}  # type: ignore[typeddict-item]
