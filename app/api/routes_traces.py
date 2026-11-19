"""Trace lookup. Traces hold sanitized IDs and numbers only, but are still admin-only."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_settings
from app.api.security import require_admin
from app.core.config import Settings
from app.telemetry.persistence import TraceStore

router = APIRouter()


@lru_cache(maxsize=4)
def _store(directory: str) -> TraceStore:
    return TraceStore(Path(directory))


def get_trace_store(settings: Settings = Depends(get_settings)) -> TraceStore:
    return _store(settings.traces_dir)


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
