"""Build the EvalSubject a rule inspects from one task response and its trace.

AI-written plumbing. Where each field comes from:
  status, answer, insufficient_evidence, latency_ms, cost_usd  <- TaskResponse
  cited_sources                                               <- TaskResponse.citations[].source
  retrieved_sources (rank order)                              <- trace retrieval_finished.sources
  evidence_texts                                              <- trace retrieval_finished.chunk_ids,
                                                                 looked up in the corpus index
  tools_called                                                <- TaskResponse.tools_used + trace
                                                                 tool_call_finished.tool
  tool_outputs                                                <- TaskResponse.tool_calls (status ok)
  question                                                    <- the eval case
"""

from collections.abc import Mapping
from typing import Any

from app.api.schemas import TaskResponse
from app.evaluation.rules import EvalSubject
from app.telemetry.events import TraceEvent


def build_subject(
    task: TaskResponse,
    events: list[TraceEvent],
    chunk_texts: Mapping[str, str],
    evidence: str = "retrieved",
    question: str | None = None,
) -> EvalSubject:
    """`evidence="cited"` limits evidence_texts to cited chunks (stricter traceability)."""
    retrieved_sources: list[str] = []
    retrieved_ids: list[str] = []
    tools: list[str] = list(task.tools_used)
    for event in events:
        if event.event == "retrieval_finished" and event.status == "ok":
            retrieved_sources.extend(event.attributes.get("sources", []))
            retrieved_ids.extend(event.attributes.get("chunk_ids", []))
        elif event.event == "tool_call_finished" and "tool" in event.attributes:
            tools.append(str(event.attributes["tool"]))
    if evidence == "cited":
        cited = {c.chunk_id for c in task.citations}
        retrieved_ids = [cid for cid in retrieved_ids if cid in cited]
    elif evidence != "retrieved":
        raise ValueError("evidence must be 'retrieved' or 'cited'")
    return EvalSubject(
        status=task.status,
        answer=task.answer,
        insufficient_evidence=task.insufficient_evidence,
        cited_sources=tuple(c.source for c in task.citations),
        retrieved_sources=tuple(retrieved_sources),
        # A chunk missing from the index (document changed since the run) is left
        # out, so its numbers become untraceable: the check fails closed.
        evidence_texts=tuple(chunk_texts[cid] for cid in retrieved_ids if cid in chunk_texts),
        tools_called=tuple(dict.fromkeys(tools)),
        tool_outputs=tuple(c.output for c in task.tool_calls if c.status == "ok" and c.output),
        latency_ms=task.usage.latency_ms,
        cost_usd=task.usage.estimated_cost_usd,
        question=question,
    )


def describe(subject: EvalSubject) -> dict[str, Any]:
    """Compact fields stored with each result (no document text)."""
    return {
        "status": subject.status,
        "answer": subject.answer,
        "insufficient_evidence": subject.insufficient_evidence,
        "cited_sources": list(subject.cited_sources),
        "retrieved_sources": list(subject.retrieved_sources),
        "tools_called": list(subject.tools_called),
    }
