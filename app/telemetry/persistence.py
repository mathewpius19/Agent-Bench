"""Trace storage: one JSONL file per trace.

Learner-owned. The signatures are an AI-written contract; the bodies are yours.
Local files suit a single-instance demo; hosted use needs shared storage.
"""

import os
import re
from pathlib import Path

from app.telemetry.events import TraceEvent

TRACE_ID_PATTERN = re.compile(r"trace_[0-9a-f]{32}")


class TraceStore:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def save(self, events: list[TraceEvent]) -> Path:
        """Write `events` to `<directory>/<trace_id>.jsonl`, one JSON object per line.

        Rules:
        1. Reject an empty list with ValueError.
        2. Every event must share one trace_id, and it must fullmatch
           TRACE_ID_PATTERN. Otherwise ValueError.
        3. Create the directory if needed.
        4. Write to a temporary file in the same directory, then os.replace() it
           into place, so a crash never leaves a half-written trace.
        5. Saving the same trace again replaces the old file. Return the path.
        """
        if not events:
            raise ValueError("cannot save an empty trace")
        trace_ids = {event.trace_id for event in events}
        if len(trace_ids) != 1:
            raise ValueError(f"events belong to {len(trace_ids)} traces; expected one")
        path = self._path(trace_ids.pop())
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for event in events:
                handle.write(event.model_dump_json() + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        return path

    def load(self, trace_id: str) -> list[TraceEvent]:
        """Read a saved trace back, in the order it was written.

        Rules:
        1. trace_id must fullmatch TRACE_ID_PATTERN before touching the disk,
           else ValueError. This blocks paths like "../../etc/passwd".
        2. A valid ID with no file raises FileNotFoundError.
        3. Parse each line with TraceEvent.model_validate_json.
        """
        text = self._path(trace_id).read_text(encoding="utf-8")
        return [TraceEvent.model_validate_json(line) for line in text.splitlines() if line]

    def _path(self, trace_id: str) -> Path:
        """Validate before building a path, so user input can never leave the directory."""
        if not isinstance(trace_id, str) or not TRACE_ID_PATTERN.fullmatch(trace_id):
            raise ValueError("invalid trace_id")
        return self.directory / f"{trace_id}.jsonl"
