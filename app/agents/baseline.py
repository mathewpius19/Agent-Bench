"""Single-agent RAG baseline: retrieve, prompt, generate, validate.

AI-written plumbing at the learner's request. The LangGraph nodes can reuse
these steps later; the validation step calls the learner's synthesizer.
"""

import asyncio
import time
from pathlib import Path
from typing import Any, Protocol

from app.agents.synthesizer import AnswerValidationError, parse_grounded_answer
from app.api.schemas import Citation, TaskResponse, TaskStatus, Usage, Verification
from app.core.ids import new_id
from app.llm.client import LLMClient, LLMError, LLMResponse
from app.llm.prompts import ANSWER_PROMPT_VERSION, ANSWER_SCHEMA, build_answer_messages
from app.telemetry.events import EventName
from app.telemetry.persistence import TraceStore
from app.telemetry.tracing import Tracer

NO_EVIDENCE_ANSWER = "The indexed documents contain no passages relevant to this question."


class EvidenceSearcher(Protocol):
    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]: ...


def display_source(source: str, docs_dir: str) -> str:
    """Path relative to the corpus root; never expose absolute host paths."""
    try:
        return Path(source).resolve().relative_to(Path(docs_dir).resolve()).as_posix()
    except ValueError:
        return Path(source).name


def alias_evidence(hits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Short IDs for the prompt. Real chunk IDs are ~150 characters, which small
    models copy unreliably; aliases map back to the retrieved chunk."""
    return {f"chunk-{i}": hit for i, hit in enumerate(hits, 1)}


async def run_baseline_task(
    question: str,
    *,
    retriever: EvidenceSearcher,
    llm: LLMClient,
    top_k: int,
    timeout_seconds: float,
    docs_dir: str,
    corpus: str = "engineering-docs",
    trace_store: TraceStore | None = None,
) -> TaskResponse:
    """Run one task. Every step is traced; the trace is saved if a store is given."""
    task_id, trace_id = new_id("task"), new_id("trace")
    tracer = Tracer(task_id, trace_id)
    tracer.record("task_started", question_chars=len(question), corpus=corpus)
    started = time.perf_counter()
    llm_response: LLMResponse | None = None
    status: TaskStatus = "completed"
    answer: str | None = None
    insufficient: bool | None = None
    citations: list[Citation] = []
    verification = Verification(passed=True)
    error: str | None = None

    try:
        async with asyncio.timeout(timeout_seconds):
            with tracer.span("retrieval_started", "retrieval_finished", top_k=top_k) as found:
                hits = await asyncio.to_thread(retriever.search, question, top_k)
                found["chunk_ids"] = [str(hit["chunk_id"]) for hit in hits]
                found["scores"] = [round(float(hit["score"]), 4) for hit in hits]
                found["sources"] = [display_source(str(h["source"]), docs_dir) for h in hits]
            if not hits:
                answer, insufficient = NO_EVIDENCE_ANSWER, True
            else:
                aliases = alias_evidence(hits)
                evidence: list[dict[str, str | int | float]] = [
                    {
                        "chunk_id": alias,
                        "text": str(hit["text"]),
                        "source": display_source(str(hit["source"]), docs_dir),
                        "score": round(float(hit["score"]), 4),
                    }
                    for alias, hit in aliases.items()
                ]
                with tracer.span(
                    "model_call_started",
                    "model_call_finished",
                    model=llm.model,
                    prompt_version=ANSWER_PROMPT_VERSION,
                ) as call:
                    llm_response = await llm.generate(
                        build_answer_messages(question, evidence), response_schema=ANSWER_SCHEMA
                    )
                    call["input_tokens"] = llm_response.input_tokens
                    call["output_tokens"] = llm_response.output_tokens
                    call["cost_usd"] = llm_response.cost_usd
                try:
                    grounded = parse_grounded_answer(llm_response.text, set(aliases))
                except AnswerValidationError as exc:
                    status = "needs_review"
                    verification = Verification(passed=False, reasons=[str(exc)])
                    tracer.record("verification_result", passed=False, reasons=[str(exc)])
                else:
                    tracer.record(
                        "verification_result",
                        passed=True,
                        insufficient_evidence=grounded.insufficient_evidence,
                        cited_chunk_ids=[
                            str(aliases[cid]["chunk_id"]) for cid in grounded.cited_chunk_ids
                        ],
                    )
                    answer = grounded.answer
                    insufficient = grounded.insufficient_evidence
                    citations = [
                        Citation(
                            document_id=str(aliases[cid]["document_id"]),
                            chunk_id=str(aliases[cid]["chunk_id"]),
                            source=display_source(str(aliases[cid]["source"]), docs_dir),
                        )
                        for cid in grounded.cited_chunk_ids
                    ]
    except TimeoutError:
        status, error = "timed_out", f"Task exceeded {timeout_seconds:g}s"
        verification = Verification(passed=False, reasons=["timed out"])
    except LLMError as exc:
        status, error = "failed", str(exc)
        verification = Verification(passed=False, reasons=["model call failed"])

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
    )
    if trace_store is not None:
        # Fail closed: an answer without its saved evidence trail is not returned.
        await asyncio.to_thread(trace_store.save, tracer.events)

    return TaskResponse(
        task_id=task_id,
        trace_id=trace_id,
        status=status,
        answer=answer,
        insufficient_evidence=insufficient,
        citations=citations,
        verification=verification,
        usage=Usage(
            model=llm_response.model if llm_response else None,
            input_tokens=llm_response.input_tokens if llm_response else None,
            output_tokens=llm_response.output_tokens if llm_response else None,
            estimated_cost_usd=llm_response.cost_usd if llm_response else None,
            latency_ms=latency_ms,
        ),
        prompt_version=ANSWER_PROMPT_VERSION,
        corpus=corpus,
        error=error,
    )
