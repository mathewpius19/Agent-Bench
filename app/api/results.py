"""Saved task results: the answer and the judge's review, keyed by trace_id.

AI-written. Traces hold identifiers and numbers only, never content. A result holds
the content (answer, the judge's claims, expectations and remarks), so it is kept
in its own directory next to the traces and read only through admin routes.
With a retry, the final result is saved under every attempt's trace_id, so either
trace leads to the whole review.
"""

import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends

from app.api.dependencies import get_settings
from app.api.schemas import TaskResponse
from app.core.config import Settings
from app.telemetry.persistence import TRACE_ID_PATTERN


class ResultStore:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def save(self, task: TaskResponse) -> None:
        trace_ids = {task.trace_id}
        if task.review is not None:
            trace_ids |= {a.trace_id for a in task.review.attempts}
        self.directory.mkdir(parents=True, exist_ok=True)
        text = task.model_dump_json(indent=2)
        for trace_id in trace_ids:
            path = self._path(trace_id)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)

    def load(self, trace_id: str) -> TaskResponse:
        """ValueError for a malformed id, FileNotFoundError when nothing was saved."""
        return TaskResponse.model_validate_json(self._path(trace_id).read_text("utf-8"))

    def _path(self, trace_id: str) -> Path:
        if not TRACE_ID_PATTERN.fullmatch(trace_id):
            raise ValueError("invalid trace_id")
        return self.directory / f"{trace_id}.json"


@lru_cache(maxsize=4)
def _store(directory: str) -> ResultStore:
    return ResultStore(Path(directory))


def get_result_store(settings: Settings = Depends(get_settings)) -> ResultStore:
    """Next to the traces directory: ./reports/traces -> ./reports/results."""
    return _store(str(Path(settings.traces_dir).parent / "results"))
