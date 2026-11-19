"""AI-written tests for the orchestrator: final state -> TaskResponse, tracing, limits.

Fake node builders stand in for the learner's nodes, so these run before Part 2 is done.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents import orchestrator
from app.agents.deps import NodeDeps
from app.agents.graph import GraphNodes
from app.agents.orchestrator import run_graph_task
from app.agents.state import AgentState
from app.api.dependencies import get_llm_client, get_retriever_factory, get_settings
from app.core.config import Settings
from app.llm.client import LLMResponse
from app.main import app
from app.telemetry.persistence import TraceStore

EVIDENCE = [
    {
        "chunk_id": "c-pay",
        "document_id": "d-pay",
        "source": "payments.md",
        "text": "Two attempts.",
        "score": 0.5,
    },
]
GOOD = {"answer": "Two attempts.", "cited_chunk_ids": ["c-pay"], "insufficient_evidence": False}


class FakeLLM:
    model = "fake-model"


def builder(
    *,
    verdicts: list[bool] | None = None,
    synth_outcome: str | None = None,
    retrieve_fails: bool = False,
    slow: float = 0,
    tool_rounds: int = 0,
) -> Any:
    script = list(verdicts or [True])

    def build(deps: NodeDeps) -> GraphNodes:
        async def retrieve(s: AgentState) -> dict[str, Any]:
            if retrieve_fails:
                return {"retrieval_done": True, "outcome": "failed", "error": "retrieval failed: X"}
            with deps.tracer.span("retrieval_started", "retrieval_finished", top_k=5) as f:
                f["chunk_ids"], f["sources"] = ["c-pay"], ["payments.md"]
            return {"retrieval_done": True, "evidence": EVIDENCE}

        async def tools(s: AgentState) -> dict[str, Any]:
            call = {
                "tool": "query_ledger",
                "status": "ok",
                "arguments": {},
                "output": {},
                "error": None,
                "duration_ms": 1.0,
            }
            return {
                "tool_calls": [call],
                "tools_done": len(s.get("tool_calls", [])) + 1 >= tool_rounds,
            }

        async def synthesize(s: AgentState) -> dict[str, Any]:
            await asyncio.sleep(slow)
            deps.usage.add(LLMResponse("{}", "fake-model", 400, 20, 800.0, "stop", 0.0001))
            if synth_outcome:
                return {
                    "outcome": synth_outcome,
                    "error": "bad reply",
                    "verification": {"passed": False, "reasons": ["bad reply"]},
                }
            repairs = s.get("repairs", 0) + (1 if s.get("verification") else 0)
            return {"draft": GOOD, "verification": None, "repairs": repairs}

        async def verify(s: AgentState) -> dict[str, Any]:
            ok = script.pop(0) if script else False
            return {"verification": {"passed": ok, "reasons": [] if ok else ["cites superseded"]}}

        async def finish(s: AgentState) -> dict[str, Any]:
            return {}

        return GraphNodes(retrieve, tools, synthesize, verify, finish)

    return build


async def run(tmp_path: Path | None = None, **options: Any) -> Any:
    store = TraceStore(tmp_path) if tmp_path else None
    kwargs: dict[str, Any] = {
        "retriever": object(),
        "llm": FakeLLM(),
        "top_k": 5,
        "timeout_seconds": 2,
        "docs_dir": "/docs",
        "allow_tools": False,
        "trace_store": store,
    }
    kwargs.update({k: v for k, v in options.items() if k != "nodes"})
    return await run_graph_task("How many attempts?", node_builder=options["nodes"], **kwargs)


async def test_verified_draft_is_released_with_citations_and_usage() -> None:
    task = await run(nodes=builder())
    assert task.status == "completed"
    assert task.answer == "Two attempts."
    assert [c.model_dump() for c in task.citations] == [
        {"document_id": "d-pay", "chunk_id": "c-pay", "source": "payments.md"}
    ]
    assert task.verification.passed is True
    assert (task.agent, task.steps, task.repairs, task.model_calls) == ("graph", 4, 0, 1)
    assert (task.usage.model, task.usage.input_tokens, task.usage.estimated_cost_usd) == (
        "fake-model",
        400,
        0.0001,
    )


async def test_repair_that_succeeds_is_completed() -> None:
    task = await run(nodes=builder(verdicts=[False, True]))
    assert task.status == "completed"
    assert (task.repairs, task.model_calls) == (1, 2)
    assert task.usage.input_tokens == 800


async def test_draft_that_fails_after_repair_is_withheld() -> None:
    task = await run(nodes=builder(verdicts=[False, False]))
    assert task.status == "needs_review"
    assert task.answer is None and task.citations == []
    assert task.verification.reasons == ["cites superseded"]
    assert task.repairs == 1


@pytest.mark.parametrize(
    "options,status",
    [
        ({"retrieve_fails": True}, "failed"),
        ({"synth_outcome": "needs_review"}, "needs_review"),
        ({"synth_outcome": "failed"}, "failed"),
    ],
)
async def test_node_outcomes_map_to_task_status(options: dict[str, Any], status: str) -> None:
    task = await run(nodes=builder(**options))
    assert task.status == status
    assert task.answer is None
    assert task.error


async def test_deadline_times_the_task_out() -> None:
    task = await run(nodes=builder(slow=5), timeout_seconds=0.05)
    assert task.status == "timed_out"
    assert task.answer is None


async def test_step_limit_stops_a_runaway_tool_loop() -> None:
    task = await run(
        nodes=builder(tool_rounds=99), allow_tools=True, max_tool_calls=99, max_steps=4
    )
    assert task.status == "needs_review"
    assert task.verification.reasons == ["step limit reached before the answer was verified"]
    assert task.tools_used == ["query_ledger"]
    assert task.steps == 5


async def test_trace_records_every_node_with_route_and_step(tmp_path: Path) -> None:
    task = await run(tmp_path, nodes=builder(verdicts=[False, True]))
    events = TraceStore(tmp_path).load(task.trace_id)

    nodes = [e.attributes["node"] for e in events if e.event == "graph_node_started"]
    assert nodes == ["retrieve", "synthesize", "verify", "synthesize", "verify", "finish"]
    retrieval = next(e for e in events if e.event == "retrieval_finished")
    retrieve_node = next(e for e in events if e.event == "graph_node_started")
    assert retrieval.parent_span_id == retrieve_node.span_id  # nested under its node
    assert events[-1].event == "task_completed"
    assert events[-1].attributes["outcome"] == "completed"
    assert events[-1].attributes["step"] == 6


def test_api_serves_the_graph_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "engineering-docs" / "docs").mkdir(parents=True)
    settings = Settings(
        corpora_dir=str(tmp_path),
        traces_dir=str(tmp_path / "traces"),
        task_agent="graph",
        _env_file=None,
    )
    monkeypatch.setattr(orchestrator, "build_nodes", builder())
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_retriever_factory] = lambda: lambda corpus: object()
    app.dependency_overrides[get_llm_client] = lambda: FakeLLM()
    try:
        response = TestClient(app).post("/v1/tasks", json={"question": "How many attempts?"})
    finally:
        app.dependency_overrides.clear()
    body = response.json()
    assert response.status_code == 200, json.dumps(body)
    assert (body["agent"], body["status"], body["answer"]) == (
        "graph",
        "completed",
        "Two attempts.",
    )
