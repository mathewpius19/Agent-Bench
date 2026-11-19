"""Regression tests for client."""

import dataclasses
from typing import Any

import pytest

from app.llm.client import LLMResponse, parse_ollama_response

CONTENT = (
    '{"answer": "The inventory service permits three total attempts.", '
    '"cited_chunk_ids": ["chunk-001"], "insufficient_evidence": false}'
)


def ollama_reply(**overrides: Any) -> dict[str, Any]:
    """A real qwen3:4b /api/chat reply (trimmed), with optional changes."""
    data: dict[str, Any] = {
        "model": "qwen3:4b",
        "message": {"role": "assistant", "content": CONTENT},
        "done": True,
        "done_reason": "stop",
        "total_duration": 1110417167,
        "prompt_eval_count": 388,
        "eval_count": 34,
    }
    data.update(overrides)
    return data


def without(key: str) -> dict[str, Any]:
    data = ollama_reply()
    del data[key]
    return data


def test_parses_full_reply() -> None:
    response = parse_ollama_response(ollama_reply())

    assert response == LLMResponse(
        text=CONTENT,
        model="qwen3:4b",
        input_tokens=388,
        output_tokens=34,
        duration_ms=pytest.approx(1110.417167),
        finish_reason="stop",
    )


def test_duration_is_converted_from_nanoseconds_to_milliseconds() -> None:
    response = parse_ollama_response(ollama_reply(total_duration=2_000_000))

    assert response.duration_ms == 2.0


def test_response_is_frozen() -> None:
    response = parse_ollama_response(ollama_reply())

    with pytest.raises(dataclasses.FrozenInstanceError):
        response.text = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "key,field",
    [
        ("prompt_eval_count", "input_tokens"),
        ("eval_count", "output_tokens"),
        ("total_duration", "duration_ms"),
        ("done_reason", "finish_reason"),
    ],
)
def test_missing_optional_field_becomes_none(key: str, field: str) -> None:
    response = parse_ollama_response(without(key))

    assert getattr(response, field) is None


@pytest.mark.parametrize(
    "key,field",
    [
        ("prompt_eval_count", "input_tokens"),
        ("eval_count", "output_tokens"),
        ("total_duration", "duration_ms"),
        ("done_reason", "finish_reason"),
    ],
)
def test_null_optional_field_becomes_none(key: str, field: str) -> None:
    response = parse_ollama_response(ollama_reply(**{key: None}))

    assert getattr(response, field) is None


def test_zero_token_count_stays_zero() -> None:
    response = parse_ollama_response(ollama_reply(eval_count=0))

    assert response.output_tokens == 0


@pytest.mark.parametrize(
    "data,field",
    [
        (without("model"), "model"),
        (without("message"), "message"),
        (ollama_reply(message={"role": "assistant"}), "content"),
        (ollama_reply(message={"role": "assistant", "content": ""}), "content"),
    ],
)
def test_missing_required_field_raises_value_error_naming_it(
    data: dict[str, Any], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        parse_ollama_response(data)
