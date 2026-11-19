"""Task endpoints. Synchronous MVP running the single-agent RAG baseline.

No authentication: bind to loopback locally and use Cloud Run IAM when hosted.
"""

from collections import OrderedDict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from app.agents.baseline import run_baseline_task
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
from app.core.config import Settings
from app.llm.client import LLMClient
from app.telemetry.persistence import TraceStore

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


@router.post("/v1/tasks", response_model=TaskResponse)
async def create_task(
    payload: TaskRequest,
    retrievers: RetrieverFactory = Depends(get_retriever_factory),
    llm: LLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
    traces: TraceStore = Depends(get_trace_store),
) -> JSONResponse:
    retriever = retrievers(payload.corpus)
    docs_dir = str(resolve_corpus(settings, payload.corpus).docs)
    if settings.task_agent == "graph":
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
            ledger_path=settings.ledger_db,
            trace_store=traces,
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
        )
    TASKS.put(task)
    return JSONResponse(status_code=HTTP_STATUS[task.status], content=task.model_dump())


@router.get("/v1/tasks/{task_id}", response_model=TaskResponse)
async def get_task(task_id: str) -> TaskResponse:
    task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task
