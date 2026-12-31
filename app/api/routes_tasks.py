"""Task endpoints. Synchronous MVP, plus a streaming variant for the UI.

POST /v1/tasks waits for the result. POST /v1/tasks/stream runs the same task and
sends its trace events as server-sent events while it runs, then the result.
With judge=true the answer goes through the judge gate (app/evaluation/review.py)
before it is returned: the same loop the eval runs use.
With a session_id, a follow-up is first rewritten into a standalone question using
the conversation's earlier turns; the task then runs on that question unchanged.
No authentication on /v1/tasks: bind to loopback locally and use Cloud Run IAM
when hosted. The stream exposes trace events, so it is admin-only like traces.
"""

import asyncio
import json
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from app.agents import conversation as conv
from app.agents.baseline import run_baseline_task
from app.agents.common import EvidenceSearcher
from app.agents.conversation import ConversationStore, Turn, split_reset
from app.agents.orchestrator import run_graph_task
from app.api.dependencies import (
    JudgeFactory,
    RetrieverFactory,
    get_judge_factory,
    get_llm_client,
    get_retriever_factory,
    get_settings,
    resolve_corpus,
)
from app.api.results import ResultStore, get_result_store
from app.api.routes_traces import get_trace_store
from app.api.schemas import Review, ReviewAttempt, SessionTurn, TaskRequest, TaskResponse
from app.api.security import require_admin
from app.core.config import Settings
from app.evaluation.judges import Judge
from app.evaluation.review import AgentRun, Attempt, answer_with_review, final_status
from app.evaluation.subject import build_subject
from app.llm.client import LLMClient
from app.telemetry.persistence import TraceStore
from app.telemetry.tracing import EventListener

router = APIRouter()

HTTP_STATUS = {"completed": 200, "needs_review": 200, "failed": 502, "timed_out": 504}


class TaskStore:
    """Bounded in-memory results; lost on restart and not shared across instances."""

    def __init__(self, limit: int = 1000) -> None:
        self._items: OrderedDict[str, TaskResponse] = OrderedDict()
        self._limit = limit

    def put(self, task: TaskResponse) -> None:
        self._items[task.task_id] = task
        while len(self._items) > self._limit:
            self._items.popitem(last=False)

    def get(self, task_id: str) -> TaskResponse | None:
        return self._items.get(task_id)


TASKS = TaskStore()


def get_conversation_store(settings: Settings = Depends(get_settings)) -> ConversationStore:
    return ConversationStore(Path(settings.traces_dir).parent / "sessions")


@dataclass
class Conversation:
    """One request's place in its conversation."""

    turns: list[Turn]  # earlier turns, after any reset
    message: str  # the question as typed, without a leading reset phrase
    cleared: bool  # the message started with a reset phrase


def _open_conversation(
    payload: TaskRequest, settings: Settings, store: ConversationStore
) -> Conversation | None:
    """Load the conversation, clearing it first on a reset phrase. 409 once it has
    its maximum questions (a reset is always allowed)."""
    if payload.session_id is None:
        return None
    cleared, message = split_reset(payload.question)
    if cleared:
        store.clear(payload.corpus, payload.session_id)
    turns = store.load(payload.corpus, payload.session_id)
    if len(turns) >= settings.session_max_questions:
        raise HTTPException(
            status_code=409,
            detail=f"This conversation has reached its {settings.session_max_questions} "
            'questions. Start a new conversation, or begin your message with "start over".',
        )
    return Conversation(turns, message, cleared)


CLEARED = "Conversation cleared. Ask your next question."


class RecordingSearcher:
    """Passes searches through and keeps the text of every passage returned, so the
    judge checks the answer against exactly the evidence the agent saw."""

    def __init__(self, inner: EvidenceSearcher) -> None:
        self._inner = inner
        self.mode = getattr(inner, "mode", "vector")  # both recorded in the trace
        self.reranker = getattr(inner, "reranker", None)
        self.texts: dict[str, str] = {}

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        hits = self._inner.search(query, top_k)
        for hit in hits:
            self.texts[str(hit["chunk_id"])] = str(hit.get("text", ""))
        return hits


async def _run_agent(
    question: str,
    payload: TaskRequest,
    retriever: EvidenceSearcher,
    llm: LLMClient,
    settings: Settings,
    traces: TraceStore,
    listener: EventListener | None,
    turns: list[Turn] | None = None,
) -> TaskResponse:
    docs_dir = str(resolve_corpus(settings, payload.corpus).docs)
    context = conv.context(turns) if turns else None
    if (payload.agent or settings.task_agent) == "graph":
        return await run_graph_task(
            question,
            retriever=retriever,
            llm=llm,
            top_k=settings.retrieval_top_k,
            timeout_seconds=settings.task_timeout_seconds,
            docs_dir=docs_dir,
            corpus=payload.corpus,
            # The request may lower the limits, never raise them past the server caps.
            max_steps=min(payload.max_steps, settings.max_graph_steps),
            max_tool_calls=settings.max_tool_calls if payload.allow_tools else 0,
            allow_tools=payload.allow_tools,
            fixture=payload.fixture,
            ledger_path=settings.ledger_db,
            trace_store=traces,
            listener=listener,
            conversation=context,
            carried=conv.carried_calls(turns) if turns else None,
        )
    return await run_baseline_task(
        question,
        retriever=retriever,
        llm=llm,
        top_k=settings.retrieval_top_k,
        timeout_seconds=settings.task_timeout_seconds,
        docs_dir=docs_dir,
        corpus=payload.corpus,
        trace_store=traces,
        listener=listener,
        conversation=context,
    )


async def _execute(
    payload: TaskRequest,
    retriever: EvidenceSearcher,
    llm: LLMClient,
    settings: Settings,
    traces: TraceStore,
    listener: EventListener | None = None,
    judge: Judge | None = None,
    results: ResultStore | None = None,
    on_review: Callable[[ReviewAttempt], None] | None = None,
    chat: Conversation | None = None,
    store: ConversationStore | None = None,
    on_session: Callable[[SessionTurn], None] | None = None,
) -> TaskResponse:
    question, session, turns = payload.question, None, []
    if chat is not None and payload.session_id is not None:
        turns = chat.turns
        standalone, cost = await conv.rewrite(chat.message, turns, llm)
        question = standalone or chat.message
        session = SessionTurn(
            session_id=payload.session_id,
            turn=len(turns) + 1,
            max_turns=settings.session_max_questions,
            standalone_question=standalone,
            rewrite_cost_usd=cost,
            cleared=chat.cleared,
        )
        if on_session:
            on_session(session)

    def keep(task: TaskResponse) -> Coroutine[Any, Any, TaskResponse]:
        typed = chat.message if chat is not None else payload.question
        return _keep(task, payload, session, typed, question, turns, store, results)

    if judge is None:
        task = await _run_agent(
            question, payload, retriever, llm, settings, traces, listener, turns
        )
        return await keep(task)

    seen = RecordingSearcher(retriever)

    async def run_agent(question: str) -> AgentRun:
        task = await _run_agent(question, payload, seen, llm, settings, traces, listener, turns)
        try:
            events = await asyncio.to_thread(traces.load, task.trace_id)
        except (FileNotFoundError, ValueError):
            events = []
        return AgentRun(task, events)

    attempts = await answer_with_review(
        question,
        run_agent,
        lambda run: build_subject(run.task, run.events, seen.texts, "retrieved", question),
        judge,
        payload.corpus,
        traces=traces,
        listener=listener,
        on_judged=(lambda a: on_review(_review_attempt(a))) if on_review else None,
    )
    task = _with_review(attempts, judge, payload.corpus)
    return await keep(task)


async def _keep(
    task: TaskResponse,
    payload: TaskRequest,
    session: SessionTurn | None,
    typed: str,
    asked: str,
    turns: list[Turn],
    store: ConversationStore | None,
    results: ResultStore | None,
) -> TaskResponse:
    """In memory for GET /v1/tasks/{id}; on disk so the Traces page can show it; and
    as the conversation's next turn, accepted or held."""
    task = task.model_copy(update={"question": payload.question, "session": session})
    TASKS.put(task)
    if results is not None:
        await asyncio.to_thread(results.save, task)
    if session is not None and store is not None:
        turn = conv.record(typed, asked, task)
        await asyncio.to_thread(store.save, payload.corpus, session.session_id, [*turns, turn])
    return task


def _sum(values: list[float | None]) -> float | None:
    """Total, or None when any part is unknown: never understate cost."""
    return None if not values or any(v is None for v in values) else sum(v for v in values if v)


def _review_attempt(attempt: Attempt) -> ReviewAttempt:
    judgment = attempt.judgment
    return ReviewAttempt(
        attempt=attempt.number,
        task_id=attempt.run.task.task_id,
        trace_id=attempt.run.task.trace_id,
        question=attempt.question,
        status=attempt.run.task.status,
        # A draft the verifier rejected is shown for review too; status says it was withheld.
        answer=attempt.run.task.answer or attempt.run.task.withheld_answer,
        citations=attempt.run.task.citations,
        passed=judgment.passed if judgment else None,
        checks=judgment.checks() if judgment else [],
        feedback=judgment.feedback() if judgment and attempt.rejected else "",
        judgment=judgment.as_record() if judgment else None,
        agent_cost_usd=attempt.run.task.usage.estimated_cost_usd,
    )


def _with_review(attempts: list[Attempt], judge: Judge, team: str) -> TaskResponse:
    """The final attempt's response, with the gate's status and the full review."""
    final = attempts[-1]
    rows = [_review_attempt(attempt) for attempt in attempts]
    judge_cost = _sum([r.judgment.get("cost_usd") if r.judgment else None for r in rows])
    agent_cost = _sum([r.agent_cost_usd for r in rows])
    status = final_status(attempts)
    review = Review(
        judge_model=judge.llm.model,
        prompt_version=judge.description["prompt_version"],
        guide=judge.guide_ref(team),
        guide_path=judge.guides[team].path,
        passed=final.judgment.passed if final.judgment else None,
        held_for_review=status == "needs_review" and final.run.task.status == "completed",
        attempts=rows,
        judge_cost_usd=judge_cost,
        total_cost_usd=_sum([agent_cost, judge_cost]),
    )
    return final.run.task.model_copy(update={"status": status, "review": review})


@router.post("/v1/tasks", response_model=TaskResponse)
async def create_task(
    payload: TaskRequest,
    retrievers: RetrieverFactory = Depends(get_retriever_factory),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
    traces: TraceStore = Depends(get_trace_store),
    judges: JudgeFactory = Depends(get_judge_factory),
    results: ResultStore = Depends(get_result_store),
    store: ConversationStore = Depends(get_conversation_store),
) -> JSONResponse:
    judge = judges(payload.corpus) if payload.judge else None
    chat = _open_conversation(payload, settings, store)
    if chat is not None and chat.cleared and not chat.message:
        return JSONResponse({"cleared": True, "session_id": payload.session_id, "detail": CLEARED})
    task = await _execute(
        payload,
        retrievers(payload.corpus),
        llm,
        settings,
        traces,
        judge=judge,
        results=results,
        chat=chat,
        store=store,
    )
    return JSONResponse(status_code=HTTP_STATUS[task.status], content=task.model_dump())


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/v1/tasks/stream", dependencies=[Depends(require_admin)])
async def stream_task(
    payload: TaskRequest,
    retrievers: RetrieverFactory = Depends(get_retriever_factory),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
    traces: TraceStore = Depends(get_trace_store),
    judges: JudgeFactory = Depends(get_judge_factory),
    results: ResultStore = Depends(get_result_store),
    store: ConversationStore = Depends(get_conversation_store),
) -> StreamingResponse:
    """Server-sent events: `session` (a conversation's rewritten question), `trace` per
    trace event, `review` per judged attempt (with the judge's reasons, as soon as it
    decides), then one `result` (or `error`)."""
    # Unknown corpus, missing judge guide or a full conversation -> normal HTTP error,
    # before streaming.
    retriever = retrievers(payload.corpus)
    judge = judges(payload.corpus) if payload.judge else None
    chat = _open_conversation(payload, settings, store)
    if chat is not None and chat.cleared and not chat.message:
        cleared = _sse("cleared", {"session_id": payload.session_id, "detail": CLEARED})
        return StreamingResponse(iter([cleared]), media_type="text/event-stream")
    queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()

    async def work() -> TaskResponse:
        try:
            return await _execute(
                payload,
                retriever,
                llm,
                settings,
                traces,
                lambda event: queue.put_nowait(("trace", event.model_dump())),
                judge,
                results,
                lambda attempt: queue.put_nowait(("review", attempt.model_dump())),
                chat,
                store,
                lambda session: queue.put_nowait(("session", session.model_dump())),
            )
        finally:
            queue.put_nowait(None)

    async def events() -> AsyncIterator[str]:
        job = asyncio.create_task(work())
        try:
            while (item := await queue.get()) is not None:
                yield _sse(*item)
            yield _sse("result", (await job).model_dump())
        except Exception as exc:  # noqa: BLE001 - reported to the client, not raised mid-stream
            yield _sse("error", {"detail": type(exc).__name__})
        finally:
            if not job.done():  # client disconnected: stop the task
                job.cancel()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/v1/tasks/{task_id}", response_model=TaskResponse)
async def get_task(task_id: str) -> TaskResponse:
    task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task
