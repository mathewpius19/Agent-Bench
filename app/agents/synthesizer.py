"""Validate the model's answer against the evidence it was given.

Learner-owned. The types and the function signature are an AI-written contract
so the API can be wired up; the body of `parse_grounded_answer` is yours.
"""

import json
from dataclasses import dataclass

REQUIRED_KEYS = {"answer", "cited_chunk_ids", "insufficient_evidence"}


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    cited_chunk_ids: tuple[str, ...]
    insufficient_evidence: bool


class AnswerValidationError(ValueError):
    """The model's reply breaks the answer contract. The task goes to needs_review."""


def parse_grounded_answer(raw_text: str, evidence_ids: set[str]) -> GroundedAnswer:
    """Turn the model's raw reply into a GroundedAnswer, or raise AnswerValidationError.

    Rules (tests/unit/test_synthesizer.py checks each one):
    1. raw_text must parse as a JSON object.
    2. It must have exactly the keys answer, cited_chunk_ids, insufficient_evidence.
    3. answer is a non-blank str; cited_chunk_ids is a list of str;
       insufficient_evidence is a real bool (reject 0, 1, "false").
    4. Every cited ID must be in evidence_ids. Name the unknown ID in the error.
    5. If insufficient_evidence is False, at least one ID must be cited.
    6. Drop duplicate IDs, keeping first-seen order.
    """

    if not isinstance(raw_text, str):
        raise AnswerValidationError("Expected a JSON string")
    try:
        value = json.loads(raw_text)
    except json.JSONDecodeError as exception:
        raise AnswerValidationError("Model reply is not valid JSON") from exception
    if not isinstance(value, dict):
        raise AnswerValidationError(f"Expected a JSON object, got {type(value).__name__}")

    missing = REQUIRED_KEYS - set(value)
    if missing:
        raise AnswerValidationError(f"Missing keys: {sorted(missing)}")
    extra = set(value) - REQUIRED_KEYS
    if extra:
        raise AnswerValidationError(f"Unexpected keys: {sorted(extra)}")

    answer = value["answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise AnswerValidationError("'answer' must be a non-blank string")
    cited = value["cited_chunk_ids"]
    if not isinstance(cited, list) or not all(isinstance(cid, str) for cid in cited):
        raise AnswerValidationError("'cited_chunk_ids' must be a list of strings")
    insufficient = value["insufficient_evidence"]
    if not isinstance(insufficient, bool):
        raise AnswerValidationError("'insufficient_evidence' must be true or false")

    unknown = [cid for cid in cited if cid not in evidence_ids]
    if unknown:
        raise AnswerValidationError(f"Cited chunk IDs not in the evidence: {unknown}")
    if not insufficient and not cited:
        raise AnswerValidationError("A supported answer must cite at least one chunk")

    return GroundedAnswer(
        answer=answer,
        cited_chunk_ids=tuple(dict.fromkeys(cited)),
        insufficient_evidence=insufficient,
    )
