"""Per-task tracer: spans with timings, linked by parent span IDs.

Learner-owned. The signatures are an AI-written contract; the bodies are yours.
One Tracer per task. It is not shared across concurrent tasks.
"""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Literal

from app.core.ids import new_id
from app.telemetry.events import EventName, TraceEvent, sanitize_attributes

SpanStatus = Literal["ok", "error"]
EventListener = Callable[[TraceEvent], None]
log = logging.getLogger(__name__)


class Tracer:
    def __init__(
        self,
        task_id: str,
        trace_id: str,
        clock: Callable[[], float] = time.perf_counter,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        listener: EventListener | None = None,
    ) -> None:
        """`clock` measures durations in seconds; `now` stamps events. Tests inject both.

        `listener` (AI-written) receives each event as it is recorded, e.g. to stream
        a live task to the UI. A failing listener is logged and never fails the task.
        """
        self.task_id = task_id
        self.trace_id = trace_id
        self.events: list[TraceEvent] = []
        self._clock = clock
        self._now = now
        self._open_spans: list[str] = []  # stack of span IDs; last is the current span
        self._listener = listener

    def record(
        self,
        event: EventName,
        *,
        duration_ms: float | None = None,
        status: SpanStatus | None = None,
        span_id: str | None = None,
        **attributes: Any,
    ) -> TraceEvent:
        """Append one event and return it.

        Rules:
        1. span_id: use the given one, else a new `new_id("span")` (app.core.ids).
        2. parent_span_id: the current open span, or None if no span is open.
           An event never lists its own span as its parent.
        3. timestamp: `self._now().isoformat()`.
        4. attributes pass through `sanitize_attributes`.
        """
        trace_event = TraceEvent(
            event=event,
            trace_id=self.trace_id,
            task_id=self.task_id,
            span_id=span_id or new_id("span"),
            parent_span_id=self._open_spans[-1] if self._open_spans else None,
            timestamp=self._now().isoformat(),
            duration_ms=duration_ms,
            status=status,
            attributes=sanitize_attributes(attributes),
        )
        self.events.append(trace_event)
        if self._listener is not None:
            try:
                self._listener(trace_event)
            except Exception:  # noqa: BLE001 - observers must not break the task
                log.exception("trace listener failed")
        return trace_event

    @contextmanager
    def span(
        self, started: EventName, finished: EventName, **attributes: Any
    ) -> Iterator[dict[str, Any]]:
        """Time a block of work as one span.

        Usage:
            with tracer.span("retrieval_started", "retrieval_finished", top_k=5) as result:
                hits = retriever.search(...)
                result["chunk_ids"] = [h["chunk_id"] for h in hits]

        Rules:
        1. Record `started` with `attributes`, then push its span ID as the current span.
        2. Yield a dict the caller fills with result attributes.
        3. On normal exit record `finished` with the same span ID, status "ok",
           duration_ms = (clock at end - clock at start) * 1000, and attributes =
           the start attributes merged with the yielded dict.
        4. On an exception record `finished` with status "error" and
           error_type = the exception class name (not its message: messages can
           contain secrets), then re-raise.
        5. Always pop the span, so the next event's parent is the outer span again.
        """
        start = self.record(started, **attributes)
        self._open_spans.append(start.span_id)
        began = self._clock()
        result: dict[str, Any] = {}
        try:
            yield result
        except BaseException as exc:  # includes CancelledError from task timeouts
            # Pop before recording, so `finished` is parented to the outer span, not itself.
            self._open_spans.pop()
            self.record(
                finished,
                span_id=start.span_id,
                status="error",
                duration_ms=(self._clock() - began) * 1000,
                **{**attributes, "error_type": type(exc).__name__},
            )
            raise
        self._open_spans.pop()
        self.record(
            finished,
            span_id=start.span_id,
            status="ok",
            duration_ms=(self._clock() - began) * 1000,
            **{**attributes, **result},
        )
