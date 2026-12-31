import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

EventName = Literal[
    "task_started",
    "task_completed",
    "task_failed",
    "task_timeout",
    "graph_node_started",
    "graph_node_finished",
    "route_selected",
    "retrieval_started",
    "retrieval_finished",
    "model_call_started",
    "model_call_finished",
    "tool_call_started",
    "tool_call_finished",
    "verification_result",
    # The LLM judge reviewing an answer (app/evaluation/review.py).
    "judge_started",
    "judge_finished",
]

# Only these attribute keys may be stored. Question text and document bodies are
# deliberately absent: traces record identifiers and numbers, not content.
ALLOWED_ATTRIBUTES = frozenset(
    {
        "model",
        "prompt_version",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "top_k",
        "retrieval_mode",
        "rerank",
        "chunk_ids",
        "scores",
        "tool",
        "arguments",
        "tool_status",
        "node",
        "route",
        "step",
        "status",
        "error",
        "error_type",
        "passed",
        "reasons",
        "insufficient_evidence",
        "question_chars",
        "corpus",
        "sources",
        "outcome",
        "cited_chunk_ids",
        # Judge verdicts as numbers and rule names; remarks and claims stay out of traces.
        "attempt",
        "guide",
        "groundedness",
        "claims_total",
        "claims_supported",
        "expectations_total",
        "expectations_unmet",
        "failed_checks",
        # Which upstream provider served a model call, and OpenRouter's ID for it.
        "provider",
        "generation_id",
    }
)
MAX_STRING_CHARS = 200
REDACTED = "[REDACTED]"
SECRET_PATTERN = re.compile(
    r"sk-[A-Za-z0-9_-]{8,}|Bearer\s+\S+|password\s*[=:]\s*\S+|://[^/\s:@]+:[^/\s@]+@",
    re.IGNORECASE,
)


class TraceEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event: EventName
    trace_id: str
    task_id: str
    span_id: str
    parent_span_id: str | None = None
    timestamp: str  # ISO-8601 UTC, e.g. "2026-01-01T00:00:00+00:00"
    duration_ms: float | None = None
    status: Literal["ok", "error"] | None = None
    attributes: dict[str, Any] = {}


def sanitize_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    """Return a safe copy of `attributes`. Never modify the input.

    1. Drop top-level keys not in ALLOWED_ATTRIBUTES.
    2. Any string matching SECRET_PATTERN becomes REDACTED (the whole string).
    3. Strings longer than MAX_STRING_CHARS become value[:MAX_STRING_CHARS] + "…".
       Redact before truncating, so a secret past the cut-off is still caught.
    4. Apply rules 2-3 inside nested lists and dicts. Only top-level keys are allowlisted.
    5. Numbers, bools and None pass through unchanged.
    """
    return {key: _clean(value) for key, value in attributes.items() if key in ALLOWED_ATTRIBUTES}


def _clean(value: Any) -> Any:
    """Sanitize one value, recursing into lists and dicts. Always returns new objects."""
    if isinstance(value, str):
        if SECRET_PATTERN.search(value):  # redact first...
            return REDACTED
        if len(value) > MAX_STRING_CHARS:  # ...then truncate
            return value[:MAX_STRING_CHARS] + "…"
        return value
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    return value
