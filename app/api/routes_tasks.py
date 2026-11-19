"""Task endpoints. Synchronous MVP, plus a streaming variant for the UI.

POST /v1/tasks waits for the result. POST /v1/tasks/stream runs the same task and
sends its trace events as server-sent events while it runs, then the result.
No authentication on /v1/tasks: bind to loopback locally and use Cloud Run IAM
when hosted. The stream exposes trace events, so it is admin-only like traces.
"""

import asyncio
import json
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from app.agents.baseline import run_baseline_task
from app.agents.common import EvidenceSearcher
from app.agents.orchestrator import run_graph_task
from app.api.dependencies import (
    RetrieverFactory,
    get_llm_client,
    get_retriever_factory,
    get_settings,
    resolve_corpus,
)
from app.api.routes_traces import get_trace_store
from app.api.schemas import TaskRequest, TaskResponse
from app.api.security import require_admin
from app.core.config import Settings
from app.llm.client import LLMClient
from app.telemetry.events import TraceEvent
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


async def _execute(
    payload: TaskRequest,
    retriever: EvidenceSearcher,
    llm: LLMClient,
    settings: Settings,
    traces: TraceStore,
    listener: EventListener | None = None,
) -> TaskResponse:
    docs_dir = str(resolve_corpus(settings, payload.corpus).docs)
    if (payload.agent or settings.task_agent) == "graph":
        task = await run_graph_task(
            payload.question,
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
        )
    else:
        task = await run_baseline_task(
            payload.question,
            retriever=retriever,
            llm=llm,
            top_k=settings.retrieval_top_k,
            timeout_seconds=settings.task_timeout_seconds,
            docs_dir=docs_dir,
            corpus=payload.corpus,
            trace_store=traces,
            listener=listener,
        )
    TASKS.put(task)
    return task


@router.post("/v1/tasks", response_model=TaskResponse)
async def create_task(
    payload: TaskRequest,
    retrievers: RetrieverFactory = Depends(get_retriever_factory),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
    traces: TraceStore = Depends(get_trace_store),
) -> JSONResponse:
    task = await _execute(payload, retrievers(payload.corpus), llm, settings, traces)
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
) -> StreamingResponse:
    """Server-sent events: `trace` per trace event, then one `result` (or `error`)."""
    retriever = retrievers(payload.corpus)  # unknown corpus -> normal HTTP error, before streaming
    queue: asyncio.Queue[TraceEvent | None] = asyncio.Queue()

    async def work() -> TaskResponse:
        try:
            return await _execute(payload, retriever, llm, settings, traces, queue.put_nowait)
        finally:
            queue.put_nowait(None)

    async def events() -> AsyncIterator[str]:
        job = asyncio.create_task(work())
        try:
            while (event := await queue.get()) is not None:
                yield _sse("trace", event.model_dump())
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
