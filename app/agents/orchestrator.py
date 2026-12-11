"""Run one task through the LangGraph agent and turn the final state into a TaskResponse.

AI-written plumbing around the learner's graph and nodes. Responsibilities:
  - build NodeDeps and the nodes for this task
  - wrap every worker node in a graph_node trace span (node name, route, step)
  - enforce the task deadline and LangGraph's recursion backstop
  - decide the task status from the final state and release the answer only if verified
  - save the trace (fail closed, same as the baseline)

Status policy:
  completed     a draft exists and the verifier passed it
  needs_review  the verifier still failed after the repair, a node asked for review,
                or the step limit stopped the run first; the answer is withheld
  failed        a node reported a failure (retrieval or model call)
  timed_out     the task deadline passed
"""

import asyncio
import time
from collections.abc import Callable
from typing import Any

from langgraph.errors import GraphRecursionError

from app.agents.common import EvidenceSearcher
from app.agents.conversation import carried_evidence
from app.agents.deps import NodeDeps
from app.agents.graph import GraphNodes, NodeFn, build_graph, recursion_limit
from app.agents.state import AgentState
from app.api.schemas import (
    Citation,
    TaskResponse,
    TaskStatus,
    ToolCallRecord,
    Usage,
    Verification,
)
from app.core.ids import new_id
from app.llm.client import LLMClient
from app.llm.prompts import ANSWER_PROMPT_VERSION
from app.telemetry.events import EventName
from app.telemetry.persistence import TraceStore
from app.telemetry.tracing import EventListener, Tracer
from app.tools.registry import TOOL_SETS, ToolContext, ToolRegistry

NodeBuilder = Callable[[NodeDeps], GraphNodes]


async def _finish(state: AgentState) -> dict[str, Any]:
    """The run's outcome is computed from the final state after the graph ends."""
    return {}


def build_nodes(deps: NodeDeps) -> GraphNodes:
    """The real nodes. Imported here so the orchestrator loads even while they are stubs."""
    from app.agents.retrieval import make_retrieve_node
    from app.agents.synthesizer import make_synthesize_node
    from app.agents.tool_agent import make_tools_node
    from app.agents.verifier import make_verify_node

    return GraphNodes(
        retrieve=make_retrieve_node(deps),
        tools=make_tools_node(deps),
        synthesize=make_synthesize_node(deps),
        verify=make_verify_node(deps),
        finish=_finish,
    )


def _traced(name: str, fn: NodeFn, tracer: Tracer) -> NodeFn:
    async def node(state: AgentState) -> dict[str, Any]:
        with tracer.span(
            "graph_node_started",
            "graph_node_finished",
            node=name,
            route=state.get("route"),
            step=state.get("step"),
        ):
            return await fn(state)

    return node


def _wrap(nodes: GraphNodes, tracer: Tracer) -> GraphNodes:
    return GraphNodes(
        retrieve=_traced("retrieve", nodes.retrieve, tracer),
        tools=_traced("tools", nodes.tools, tracer),
        synthesize=_traced("synthesize", nodes.synthesize, tracer),
        verify=_traced("verify", nodes.verify, tracer),
        finish=_traced("finish", nodes.finish, tracer),
    )


def _status(final: dict[str, Any], max_steps: int) -> tuple[TaskStatus, list[str], str | None]:
    """(status, verification reasons, error) from the final graph state."""
    outcome = final.get("outcome")
    verification = final.get("verification") or {}
    reasons = list(verification.get("reasons", []))
    if outcome == "failed":
        return "failed", reasons or ["a node failed"], final.get("error")
    if outcome == "needs_review":
        return "needs_review", reasons or [str(final.get("error"))], final.get("error")
    if final.get("draft") is not None and verification.get("passed") is True:
        return "completed", [], None
    if final.get("step", 0) >= max_steps and not verification:
        return "needs_review", ["step limit reached before the answer was verified"], None
    return "needs_review", reasons or ["answer was not verified"], None


async def run_graph_task(
    question: str,
    *,
    retriever: EvidenceSearcher,
    llm: LLMClient,
    top_k: int,
    timeout_seconds: float,
    docs_dir: str,
    corpus: str = "engineering-docs",
    max_steps: int = 8,
    max_tool_calls: int = 4,
    allow_tools: bool = True,
    fixture: str = "baseline",
    ledger_path: str | None = None,
    trace_store: TraceStore | None = None,
    listener: EventListener | None = None,
    node_builder: NodeBuilder | None = None,
    conversation: list[dict[str, Any]] | None = None,
    carried: list[dict[str, Any]] | None = None,
) -> TaskResponse:
    """`conversation`: earlier turns as answer context. `carried`: earlier tool calls
    (with from_turn), added as evidence the answer may cite."""
    task_id, trace_id = new_id("task"), new_id("trace")
    tracer = Tracer(task_id, trace_id, listener=listener)
    tracer.record("task_started", question_chars=len(question), corpus=corpus)
    started = time.perf_counter()
    deps = NodeDeps(
        retriever=retriever,
        llm=llm,
        tracer=tracer,
        docs_dir=docs_dir,
        top_k=top_k,
        tools=ToolRegistry() if allow_tools and max_tool_calls > 0 else None,
        tool_context=ToolContext(fixture=fixture, retriever=retriever, ledger_path=ledger_path),
        allowed_tools=TOOL_SETS.get(corpus),
    )
    graph = build_graph(_wrap((node_builder or build_nodes)(deps), tracer))
    initial: AgentState = {
        "question": question,
        "corpus": corpus,
        "allow_tools": allow_tools,
        "max_steps": max_steps,
        "max_tool_calls": max_tool_calls,
        "conversation": conversation or [],
        "evidence": [carried_evidence(call) for call in carried or []],
    }

    final: dict[str, Any] = {}
    status: TaskStatus
    error: str | None
    try:
        async with asyncio.timeout(timeout_seconds):
            final = await graph.ainvoke(initial, {"recursion_limit": recursion_limit(max_steps)})
        status, reasons, error = _status(final, max_steps)
    except TimeoutError:
        status, reasons, error = "timed_out", ["timed out"], f"Task exceeded {timeout_seconds:g}s"
    except GraphRecursionError:
        status, reasons, error = "needs_review", ["graph recursion limit reached"], None

    draft = final.get("draft")
    evidence = {e["chunk_id"]: e for e in final.get("evidence", [])}
    # Only a verified draft is released. Anything else is withheld for review.
    released: dict[str, Any] | None = draft if status == "completed" and draft else None
    citations = [
        Citation(
            document_id=evidence[cid]["document_id"], chunk_id=cid, source=evidence[cid]["source"]
        )
        for cid in (released["cited_chunk_ids"] if released else [])
        if cid in evidence
    ]
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    final_event: EventName = (
        "task_timeout"
        if status == "timed_out"
        else "task_failed"
        if status == "failed"
        else "task_completed"
    )
    tracer.record(
        final_event,
        duration_ms=latency_ms,
        status="error" if status in ("failed", "timed_out") else "ok",
        outcome=status,
        error=error,
        step=final.get("step"),
    )
    if trace_store is not None:
        await asyncio.to_thread(trace_store.save, tracer.events)

    usage = deps.usage
    tools_used = list(dict.fromkeys(call["tool"] for call in final.get("tool_calls", [])))
    return TaskResponse(
        task_id=task_id,
        trace_id=trace_id,
        status=status,
        answer=released["answer"] if released else None,
        insufficient_evidence=released["insufficient_evidence"] if released else None,
        citations=citations,
        withheld_answer=draft["answer"] if draft and not released else None,
        tools_used=tools_used,
        # A carried call this question ran again (same tool and arguments) is listed
        # once, as this question's call.
        tool_calls=[
            ToolCallRecord(**call)
            for call in [
                *(
                    c
                    for c in carried or []
                    if not any(
                        (c["tool"], c.get("arguments")) == (n.get("tool"), n.get("arguments"))
                        for n in final.get("tool_calls", [])
                    )
                ),
                *final.get("tool_calls", []),
            ]
        ],
        verification=Verification(passed=status == "completed", reasons=reasons),
        usage=Usage(
            model=llm.model if usage.calls else None,
            input_tokens=usage.input_tokens if usage.calls else None,
            output_tokens=usage.output_tokens if usage.calls else None,
            estimated_cost_usd=usage.cost_usd if usage.calls else None,
            latency_ms=latency_ms,
        ),
        prompt_version=ANSWER_PROMPT_VERSION,
        corpus=corpus,
        error=error,
        agent="graph",
        steps=final.get("step"),
        repairs=final.get("repairs", 0),
        model_calls=usage.calls,
    )
