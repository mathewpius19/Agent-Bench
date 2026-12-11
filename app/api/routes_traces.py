"""Trace lookup. Traces hold sanitized IDs and numbers only, but are still admin-only."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies import get_settings
from app.api.results import ResultStore, get_result_store
from app.api.schemas import TaskResponse
from app.api.security import require_admin
from app.core.config import Settings
from app.telemetry.events import TraceEvent
from app.telemetry.persistence import TRACE_ID_PATTERN, TraceStore

router = APIRouter()


@lru_cache(maxsize=4)
def _store(directory: str) -> TraceStore:
    return TraceStore(Path(directory))


def get_trace_store(settings: Settings = Depends(get_settings)) -> TraceStore:
    return _store(settings.traces_dir)


def summarize(events: list[TraceEvent]) -> dict[str, Any]:
    """One row for the trace list: outcome, timing, calls, tokens and cost."""
    first = events[0]
    # The task's own end event: judge spans may follow it in the same trace.
    ends = [e for e in events if e.event in ("task_completed", "task_failed", "task_timeout")]
    last = ends[-1] if ends else events[-1]
    judged = [e for e in events if e.event == "judge_finished"]
    finished = [e for e in events if e.event == "model_call_finished"]

    def total(key: str) -> float | None:
        values = [e.attributes.get(key) for e in finished]
        return sum(v for v in values if v is not None) if finished else None

    return {
        "trace_id": first.trace_id,
        "task_id": first.task_id,
        "started_at": first.timestamp,
        "corpus": first.attributes.get("corpus"),
        "agent": "graph" if any(e.event == "graph_node_started" for e in events) else "baseline",
        "outcome": last.attributes.get("outcome"),
        "duration_ms": last.duration_ms,
        "model_calls": len(finished),
        "tool_calls": sum(e.event == "tool_call_finished" for e in events),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "cost_usd": total("cost_usd"),
        "events": len(events),
        # "accepted" / "rejected" / "skipped" when the judge reviewed this attempt.
        "judge": judged[-1].attributes.get("outcome") if judged else None,
    }


@router.get("/v1/traces", dependencies=[Depends(require_admin)])
async def list_traces(
    limit: int = Query(default=50, ge=1, le=200),
    store: TraceStore = Depends(get_trace_store),
    results: ResultStore = Depends(get_result_store),
) -> list[dict[str, Any]]:
    """Most recent traces first.

    A trace with a saved result also gets what groups it in the list: the question,
    the final attempt's trace (judge retries share it) and, in a conversation, the
    session and question number. Traces without one (evals, older runs) get none.
    """
    if not store.directory.is_dir():
        return []
    files = [f for f in store.directory.glob("trace_*.jsonl") if TRACE_ID_PATTERN.fullmatch(f.stem)]
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    rows = []
    for file in files[:limit]:
        try:
            events = store.load(file.stem)
        except (ValueError, OSError):  # a corrupt or vanished file must not break the list
            continue
        if not events:
            continue
        row = summarize(events)
        try:
            task: TaskResponse | None = results.load(file.stem)
        except (ValueError, OSError):  # none saved, or unreadable: list it on its own
            task = None
        if task is not None:
            attempts = task.review.attempts if task.review else []
            session = task.session
            row |= {
                "question": task.question,
                "task_trace_id": task.trace_id,
                "final_status": task.status,
                "attempt": next((a.attempt for a in attempts if a.trace_id == file.stem), None),
                "attempts": len(attempts) or 1,
                "session_id": session.session_id if session else None,
                "turn": session.turn if session else None,
                "cleared": bool(session and session.cleared),
            }
        rows.append(row)
    return rows


@router.get("/v1/traces/{trace_id}", dependencies=[Depends(require_admin)])
async def get_trace(trace_id: str, store: TraceStore = Depends(get_trace_store)) -> dict[str, Any]:
    try:
        events = store.load(trace_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="invalid trace_id") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="trace not found") from exc
    return {
        "trace_id": trace_id,
        "task_id": events[0].task_id,
        "events": [event.model_dump() for event in events],
    }


@router.get("/v1/traces/{trace_id}/result", dependencies=[Depends(require_admin)])
async def get_trace_result(
    trace_id: str, results: ResultStore = Depends(get_result_store)
) -> TaskResponse:
    """The task's answer and judge review (content), kept apart from the trace itself."""
    try:
        return results.load(trace_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="invalid trace_id") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="no saved result for this trace") from exc
