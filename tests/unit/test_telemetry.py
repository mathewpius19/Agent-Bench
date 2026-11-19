"""AI-provided test cases; learner owns sanitize_attributes, Tracer and TraceStore.

These fail with NotImplementedError until you implement them.
"""

import asyncio
import copy
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.telemetry.events import MAX_STRING_CHARS, REDACTED, TraceEvent, sanitize_attributes
from app.telemetry.persistence import TraceStore
from app.telemetry.tracing import Tracer

TRACE_ID = "trace_" + "a" * 32
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def tracer(ticks: Iterable[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)) -> Tracer:
    clock = iter(ticks)
    return Tracer("task_1", TRACE_ID, clock=lambda: next(clock), now=lambda: NOW)


# --- sanitize_attributes -----------------------------------------------------


def test_unknown_keys_are_dropped() -> None:
    assert sanitize_attributes({"model": "m", "question": "secret plan", "api_key": "x"}) == {
        "model": "m"
    }


@pytest.mark.parametrize(
    "value",
    [
        "sk-or-v1-0123456789abcdef",
        "auth failed: Bearer abc.def.ghi",
        "password=hunter2",
        "postgres://svc:FAKE-DEMO-PASSWORD@db.internal:5432/app",
    ],
)
def test_secrets_are_redacted(value: str) -> None:
    assert sanitize_attributes({"error": value}) == {"error": REDACTED}


def test_long_strings_are_truncated() -> None:
    result = sanitize_attributes({"error": "x" * 500})
    assert result["error"] == "x" * MAX_STRING_CHARS + "…"


def test_secret_past_the_cutoff_is_still_redacted() -> None:
    result = sanitize_attributes({"error": "x" * 300 + " sk-or-v1-0123456789abcdef"})
    assert result["error"] == REDACTED


def test_nested_lists_and_dicts_are_sanitized() -> None:
    result = sanitize_attributes(
        {
            "arguments": {"service": "payments", "token": "Bearer abc"},
            "reasons": ["ok", "y" * 300],
        }
    )
    assert result["arguments"] == {"service": "payments", "token": REDACTED}
    assert result["reasons"] == ["ok", "y" * MAX_STRING_CHARS + "…"]


def test_numbers_bools_and_none_pass_through() -> None:
    values = {"input_tokens": 525, "cost_usd": 9.9e-05, "passed": False, "error": None}
    assert sanitize_attributes(values) == values


def test_input_is_not_modified() -> None:
    original = {"arguments": {"token": "Bearer abc"}, "question": "q"}
    snapshot = copy.deepcopy(original)
    sanitize_attributes(original)
    assert original == snapshot


# --- Tracer -------------------------------------------------------------------


def test_record_outside_a_span() -> None:
    t = tracer()
    event = t.record("task_started", question_chars=42)
    assert t.events == [event]
    assert event.event == "task_started"
    assert (event.trace_id, event.task_id) == (TRACE_ID, "task_1")
    assert event.span_id.startswith("span_")
    assert event.parent_span_id is None
    assert event.timestamp == "2026-01-01T00:00:00+00:00"
    assert event.attributes == {"question_chars": 42}


def test_record_sanitizes_attributes() -> None:
    event = tracer().record("model_call_finished", model="m", api_key="sk-or-v1-0123456789")
    assert event.attributes == {"model": "m"}


def test_span_records_start_and_finish_with_duration() -> None:
    t = tracer(ticks=(1.0, 1.25))
    with t.span("retrieval_started", "retrieval_finished", top_k=5) as result:
        result["chunk_ids"] = ["c1", "c2"]

    start, end = t.events
    assert (start.event, end.event) == ("retrieval_started", "retrieval_finished")
    assert start.span_id == end.span_id
    assert start.duration_ms is None and start.status is None
    assert end.duration_ms == 250.0
    assert end.status == "ok"
    assert start.attributes == {"top_k": 5}
    assert end.attributes == {"top_k": 5, "chunk_ids": ["c1", "c2"]}


def test_failing_span_records_error_type_and_reraises() -> None:
    t = tracer()
    with pytest.raises(RuntimeError):
        with t.span("model_call_started", "model_call_finished", model="m"):
            raise RuntimeError("Bearer leaked-token")

    end = t.events[-1]
    assert end.event == "model_call_finished"
    assert end.status == "error"
    assert end.attributes["error_type"] == "RuntimeError"
    assert "leaked-token" not in json.dumps(end.attributes)


def test_nested_spans_link_to_their_parent() -> None:
    t = tracer()
    with t.span("graph_node_started", "graph_node_finished", node="synthesize"):
        with t.span("model_call_started", "model_call_finished"):
            pass
        route = t.record("route_selected", route="verify")
    after = t.record("task_completed")

    outer_start, inner_start, inner_end, _, outer_end, _ = t.events
    assert outer_start.parent_span_id is None
    assert inner_start.parent_span_id == outer_start.span_id
    assert inner_end.span_id == inner_start.span_id
    assert route.parent_span_id == outer_start.span_id
    assert outer_end.span_id == outer_start.span_id
    assert after.parent_span_id is None


def test_span_is_closed_even_after_an_error() -> None:
    t = tracer()
    with pytest.raises(ValueError):
        with t.span("tool_call_started", "tool_call_finished"):
            raise ValueError
    assert t.record("task_failed").parent_span_id is None


def test_cancellation_still_closes_the_span() -> None:
    t = tracer()
    with pytest.raises(asyncio.CancelledError):
        with t.span("model_call_started", "model_call_finished"):
            raise asyncio.CancelledError
    assert t.events[-1].attributes["error_type"] == "CancelledError"
    assert t.record("task_timeout").parent_span_id is None


# --- TraceStore ---------------------------------------------------------------


def events(trace_id: str = TRACE_ID) -> list[TraceEvent]:
    t = Tracer("task_1", trace_id, now=lambda: NOW)
    with t.span("retrieval_started", "retrieval_finished", top_k=3) as result:
        result["chunk_ids"] = ["c1"]
    t.record("task_completed")
    return t.events


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    store = TraceStore(tmp_path / "traces")
    original = events()

    path = store.save(original)

    assert path == tmp_path / "traces" / f"{TRACE_ID}.jsonl"
    assert len(path.read_text().splitlines()) == 3
    assert store.load(TRACE_ID) == original


def test_saving_again_replaces_the_trace(tmp_path: Path) -> None:
    store = TraceStore(tmp_path)
    store.save(events())
    store.save(events()[:1])
    assert len(store.load(TRACE_ID)) == 1
    assert [p.name for p in tmp_path.iterdir()] == [f"{TRACE_ID}.jsonl"]


def test_empty_trace_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        TraceStore(tmp_path).save([])


def test_mixed_trace_ids_are_rejected(tmp_path: Path) -> None:
    mixed = events() + events("trace_" + "b" * 32)
    with pytest.raises(ValueError):
        TraceStore(tmp_path).save(mixed)


@pytest.mark.parametrize("bad_id", ["../../etc/passwd", "trace_XYZ", "trace_" + "a" * 31, ""])
def test_invalid_trace_ids_are_rejected(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(ValueError):
        TraceStore(tmp_path).load(bad_id)


def test_invalid_trace_id_is_rejected_on_save(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        TraceStore(tmp_path).save(events("../escape"))


def test_missing_trace_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TraceStore(tmp_path).load("trace_" + "c" * 32)
