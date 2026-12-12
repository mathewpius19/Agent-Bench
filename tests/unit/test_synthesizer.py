"""AI-provided test cases; learner owns parse_grounded_answer.

These fail with NotImplementedError until you implement it.
"""

import json
from typing import Any

import pytest

from app.agents.synthesizer import AnswerValidationError, GroundedAnswer, parse_grounded_answer

IDS = {"chunk-1", "chunk-2"}


def reply(**overrides: Any) -> str:
    data: dict[str, Any] = {
        "answer": "The inventory service permits three total attempts.",
        "cited_chunk_ids": ["chunk-1"],
        "insufficient_evidence": False,
    }
    data.update(overrides)
    return json.dumps(data)


def test_valid_answer_is_parsed() -> None:
    assert parse_grounded_answer(reply(), IDS) == GroundedAnswer(
        answer="The inventory service permits three total attempts.",
        cited_chunk_ids=("chunk-1",),
        insufficient_evidence=False,
    )


def test_abstention_without_citations_is_valid() -> None:
    result = parse_grounded_answer(
        reply(answer="Not established.", cited_chunk_ids=[], insufficient_evidence=True), IDS
    )
    assert result.insufficient_evidence is True
    assert result.cited_chunk_ids == ()


def test_partial_answer_may_cite_and_flag_insufficient() -> None:
    result = parse_grounded_answer(reply(insufficient_evidence=True), IDS)
    assert result.cited_chunk_ids == ("chunk-1",)


def test_duplicate_ids_are_dropped_keeping_order() -> None:
    result = parse_grounded_answer(reply(cited_chunk_ids=["chunk-2", "chunk-1", "chunk-2"]), IDS)
    assert result.cited_chunk_ids == ("chunk-2", "chunk-1")


def test_unknown_cited_id_is_rejected_and_named() -> None:
    with pytest.raises(AnswerValidationError, match="chunk-999"):
        parse_grounded_answer(reply(cited_chunk_ids=["chunk-1", "chunk-999"]), IDS)


def test_supported_answer_must_cite_something() -> None:
    with pytest.raises(AnswerValidationError):
        parse_grounded_answer(reply(cited_chunk_ids=[]), IDS)


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "",
        "[1, 2]",
        '"just a string"',
        '```json\n{"answer": "x"}\n```',
    ],
)
def test_non_object_json_is_rejected(raw: str) -> None:
    with pytest.raises(AnswerValidationError):
        parse_grounded_answer(raw, IDS)


@pytest.mark.parametrize("missing", ["answer", "cited_chunk_ids", "insufficient_evidence"])
def test_missing_key_is_rejected(missing: str) -> None:
    data = json.loads(reply())
    del data[missing]
    with pytest.raises(AnswerValidationError, match=missing):
        parse_grounded_answer(json.dumps(data), IDS)


def test_extra_key_is_rejected() -> None:
    with pytest.raises(AnswerValidationError):
        parse_grounded_answer(reply(confidence=0.9), IDS)


@pytest.mark.parametrize(
    "overrides",
    [
        {"answer": ""},
        {"answer": "   "},
        {"answer": 3},
        {"cited_chunk_ids": "chunk-1"},
        {"cited_chunk_ids": [1]},
        {"insufficient_evidence": 0},
        {"insufficient_evidence": "false"},
    ],
)
def test_wrong_types_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(AnswerValidationError):
        parse_grounded_answer(reply(**overrides), IDS)


def test_validation_error_is_a_value_error() -> None:
    assert issubclass(AnswerValidationError, ValueError)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Thresholds are 10% and $5,000 (chunk-1).", "Thresholds are 10% and $5,000.00."),
        ("Driven by DataCo [chunk-1, chunk-2]. Done.", "Driven by DataCo. Done."),
        ("It is reconciled (see chunk-2) today.", "It is reconciled today."),
        ("Per policy (source: chunk-1 and chunk-2).", "Per policy."),
        ("No markers here (account 1010).", "No markers here (account 1010)."),
    ],
)
def test_evidence_ids_are_removed_from_the_answer_text(text: str, expected: str) -> None:
    reply = json.dumps(
        {"answer": text, "cited_chunk_ids": ["chunk-1"], "insufficient_evidence": False}
    )
    assert parse_grounded_answer(reply, {"chunk-1", "chunk-2"}).answer == expected


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("A deposit of $12,400 from Orbit.", "A deposit of $12,400.00 from Orbit."),
        ("More than $5,000, and 10%.", "More than $5,000.00, and 10%."),
        ("Over $500.", "Over $500.00."),
        ("($310)", "($310.00)"),
        ("$1,200,917.18 and $750", "$1,200,917.18 and $750.00"),
        ("$5 million, $1.2 billion, $5k", "$5 million, $1.2 billion, $5k"),
        ("12,400 dollars", "12,400 dollars"),
    ],
)
def test_whole_dollar_amounts_are_written_to_the_cent(written: str, expected: str) -> None:
    raw = json.dumps({"answer": written, "cited_chunk_ids": ["c1"], "insufficient_evidence": False})
    assert parse_grounded_answer(raw, {"c1"}).answer == expected
