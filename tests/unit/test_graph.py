"""AI-provided test cases; learner owns build_graph.

Fake nodes record the order they ran in, so each test reads as a path through the graph.
These need merge_evidence, route and supervisor_node implemented first.
"""

from typing import Any

from app.agents.graph import GraphNodes, build_graph, recursion_limit
from app.agents.state import AgentState

DRAFT = {"answer": "x", "cited_chunk_ids": ["c1"], "insufficient_evidence": False}
CALL = {
    "tool": "t",
    "status": "ok",
    "arguments": {},
    "output": {},
    "error": None,
    "duration_ms": 1.0,
}


def fake_nodes(
    path: list[str],
    *,
    hits: int = 1,
    tool_rounds: int = 0,
    verify_results: list[bool] | None = None,
    retrieve_fails: bool = False,
) -> GraphNodes:
    verdicts = list(verify_results or [True])

    async def retrieve(s: AgentState) -> dict[str, Any]:
        path.append("retrieve")
        if retrieve_fails:
            return {"retrieval_done": True, "outcome": "failed", "error": "index offline"}
        evidence = [
            {"chunk_id": f"c{i}", "document_id": "d", "source": "s.md", "text": "t", "score": 0.5}
            for i in range(hits)
        ]
        return {"retrieval_done": True, "evidence": evidence}

    async def tools(s: AgentState) -> dict[str, Any]:
        path.append("tools")
        done = len(s.get("tool_calls", [])) + 1 >= tool_rounds
        return {"tool_calls": [CALL], "tools_done": done}

    async def synthesize(s: AgentState) -> dict[str, Any]:
        path.append("synthesize")
        repairs = s.get("repairs", 0) + (1 if s.get("verification") else 0)
        return {"draft": DRAFT, "verification": None, "repairs": repairs}

    async def verify(s: AgentState) -> dict[str, Any]:
        path.append("verify")
        ok = verdicts.pop(0) if verdicts else False
        return {"verification": {"passed": ok, "reasons": [] if ok else ["bad"]}}

    async def finish(s: AgentState) -> dict[str, Any]:
        path.append("finish")
        return {}

    return GraphNodes(retrieve, tools, synthesize, verify, finish)


async def run(nodes: GraphNodes, **inputs: Any) -> dict[str, Any]:
    start: dict[str, Any] = {"question": "q", "corpus": "c", "max_steps": 8, **inputs}
    result: dict[str, Any] = await build_graph(nodes).ainvoke(
        start, {"recursion_limit": recursion_limit(start["max_steps"])}
    )
    return result


async def test_happy_path() -> None:
    path: list[str] = []
    final = await run(fake_nodes(path))
    assert path == ["retrieve", "synthesize", "verify", "finish"]
    assert final["verification"]["passed"] is True
    assert final["step"] == 4


async def test_tool_loop_runs_until_the_tool_agent_stops() -> None:
    path: list[str] = []
    final = await run(fake_nodes(path, tool_rounds=2), allow_tools=True, max_tool_calls=4)
    assert path == ["retrieve", "tools", "tools", "synthesize", "verify", "finish"]
    assert len(final["tool_calls"]) == 2


async def test_tool_budget_stops_the_loop() -> None:
    path: list[str] = []
    final = await run(fake_nodes(path, tool_rounds=99), allow_tools=True, max_tool_calls=3)
    assert path.count("tools") == 3
    assert path[-3:] == ["synthesize", "verify", "finish"]
    assert len(final["tool_calls"]) == 3


async def test_one_repair_after_failed_verification() -> None:
    path: list[str] = []
    final = await run(fake_nodes(path, verify_results=[False, True]))
    assert path == ["retrieve", "synthesize", "verify", "synthesize", "verify", "finish"]
    assert final["repairs"] == 1
    assert final["verification"]["passed"] is True


async def test_only_one_repair() -> None:
    path: list[str] = []
    final = await run(fake_nodes(path, verify_results=[False, False, False]))
    assert path.count("synthesize") == 2
    assert path[-1] == "finish"
    assert final["verification"]["passed"] is False


async def test_step_limit_forces_finish() -> None:
    path: list[str] = []
    final = await run(
        fake_nodes(path, tool_rounds=99), allow_tools=True, max_tool_calls=99, max_steps=5
    )
    assert path == ["retrieve", "tools", "tools", "tools", "tools", "finish"]
    assert final["step"] == 6


async def test_no_hits_does_not_loop_on_retrieve() -> None:
    path: list[str] = []
    await run(fake_nodes(path, hits=0))
    assert path.count("retrieve") == 1


async def test_failed_node_goes_straight_to_finish() -> None:
    path: list[str] = []
    final = await run(fake_nodes(path, retrieve_fails=True))
    assert path == ["retrieve", "finish"]
    assert final["outcome"] == "failed"


async def test_evidence_is_merged_not_replaced() -> None:
    path: list[str] = []
    final = await run(fake_nodes(path, hits=2))
    assert [e["chunk_id"] for e in final["evidence"]] == ["c0", "c1"]


def test_graph_has_every_node() -> None:
    drawing = build_graph(fake_nodes([])).get_graph().draw_mermaid()
    for name in ("supervisor", "retrieve", "tools", "synthesize", "verify", "finish"):
        assert name in drawing
