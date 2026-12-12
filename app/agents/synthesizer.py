"""Validate the model's answer against the evidence it was given.

Learner-owned. The types and the function signature are an AI-written contract
so the API can be wired up; the body of `parse_grounded_answer` is yours.
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from app.agents.common import NO_EVIDENCE_ANSWER, alias_evidence, is_superseded
from app.agents.deps import NodeDeps
from app.agents.graph import NodeFn
from app.agents.state import AgentState
from app.llm.client import LLMError
from app.llm.prompts import (
    ANSWER_PROMPT_VERSION,
    ANSWER_SCHEMA,
    add_repair_feedback,
    build_answer_messages,
)
from app.llm.usage import call_attributes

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
    7. Remove evidence IDs written into the answer text, e.g. "(chunk-6)" or
       "[chunk-6, chunk-7]". Citations belong in cited_chunk_ids.
    8. Write whole-dollar amounts to the cent: "$12,400" -> "$12,400.00". Team guides
       ask for amounts to the cent, and the model drops ".00" at random. Only amounts
       written with "$"; "$5 million", "$5k" and amounts with cents are left as they are.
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
    if isinstance(answer, str):
        answer = re.sub(
            r"\s*[(\[]\s*(?:(?:see|sources?|from)\s*:?\s*)?chunk-\d+(?:\s*(?:,|;|and)\s*chunk-\d+)*\s*[)\]]",
            "",
            answer,
            flags=re.IGNORECASE,
        ).strip()
        answer = re.sub(
            r"\$(\d{1,3}(?:,\d{3})+|\d+)"
            r"(?!\d|,\d|\.\d|[A-Za-z]|\s+(?i:thousand|million|billion|trillion)\b)",
            r"$\1.00",
            answer,
        )
    if not isinstance(answer, str) or not answer:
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


# --- Graph node -----------------------------------------------------------------


def make_synthesize_node(deps: NodeDeps) -> NodeFn:
    async def synthesize(state: AgentState) -> dict[str, Any]:
        """Draft an answer from state["evidence"], or repair the last draft.

        Rules (tests/unit/test_graph_nodes.py checks each one):
        1. No evidence -> no model call. Return {"draft": {"answer": NO_EVIDENCE_ANSWER,
           "cited_chunk_ids": [], "insufficient_evidence": True}, "verification": None}.
        2. aliases = alias_evidence(evidence). Prompt evidence uses the alias as
           chunk_id, plus text, source and score. Real IDs never reach the model.
        3. messages = build_answer_messages(question, prompt_evidence).
        4. Repair: if state has a draft AND a failed verification, append feedback with
           add_repair_feedback(messages, <previous draft as JSON>, <verification reasons>)
           and count it: repairs = state repairs + 1. Otherwise repairs is unchanged.
           The previous draft JSON must use aliases again (map real IDs back), so the
           model sees the IDs it was given.
        5. Call deps.llm.generate(messages, response_schema=ANSWER_SCHEMA) inside
           deps.tracer.span("model_call_started", "model_call_finished",
           model=deps.llm.model, prompt_version=ANSWER_PROMPT_VERSION), and put
           input_tokens, output_tokens and cost_usd in the yielded dict.
           Then deps.usage.add(response).
        6. parse_grounded_answer(response.text, set(aliases)). Map cited aliases back
           to real chunk IDs for the draft.
        7. Return {"draft": {...}, "verification": None, "repairs": repairs}.
           Clearing verification makes the supervisor route to verify again.
        8. AnswerValidationError -> {"outcome": "needs_review", "error": str(exc),
           "verification": {"passed": False, "reasons": [str(exc)]}}.
           LLMError -> {"outcome": "failed", "error": str(exc)}.
        """

        evidence = state.get("evidence", [])
        if not evidence:
            return {
                "draft": {
                    "answer": NO_EVIDENCE_ANSWER,
                    "cited_chunk_ids": [],
                    "insufficient_evidence": True,
                },
                "verification": None,
            }
        repairs = state.get("repairs", 0)
        previous, verification = state.get("draft"), state.get("verification")
        repairing = bool(previous and verification and not verification["passed"])
        if repairing:
            # Feedback alone did not stop the model citing a superseded chunk it could
            # still see (eval eng-015, 3 of 3 runs). On the repair pass, remove those
            # chunks from what the model is shown, so it cannot cite them again.
            # Added by AI at the learner's request.
            evidence = [e for e in evidence if not is_superseded(e["text"])]
            if not evidence:
                return {
                    "draft": {
                        "answer": NO_EVIDENCE_ANSWER,
                        "cited_chunk_ids": [],
                        "insufficient_evidence": True,
                    },
                    "verification": None,
                    "repairs": repairs + 1,
                }

        aliases = alias_evidence(evidence)
        real_to_alias = {e["chunk_id"]: a for a, e in aliases.items()}

        prompt_evidence = [
            {"chunk_id": a, "text": e["text"], "source": e["source"], "score": e["score"]}
            for a, e in aliases.items()
        ]
        messages = build_answer_messages(
            state["question"], prompt_evidence, state.get("conversation")
        )

        if repairing and previous and verification:
            cited_aliases = [
                real_to_alias[c] for c in previous["cited_chunk_ids"] if c in real_to_alias
            ]
            previous_json = json.dumps({**previous, "cited_chunk_ids": cited_aliases})
            messages = add_repair_feedback(messages, previous_json, verification["reasons"])
            repairs += 1
        try:
            with deps.tracer.span(
                "model_call_started",
                "model_call_finished",
                model=deps.llm.model,
                prompt_version=ANSWER_PROMPT_VERSION,
            ) as call:
                response = await deps.llm.generate(messages, response_schema=ANSWER_SCHEMA)
                call.update(call_attributes(response))
        except LLMError as exc:
            return {"outcome": "failed", "error": str(exc)}
        deps.usage.add(response)

        try:
            grounded = parse_grounded_answer(response.text, set(aliases))
        except AnswerValidationError as exc:
            return {
                "outcome": "needs_review",
                "error": str(exc),
                "verification": {"passed": False, "reasons": [str(exc)]},
            }
        return {
            "draft": {
                "answer": grounded.answer,
                "cited_chunk_ids": [aliases[c]["chunk_id"] for c in grounded.cited_chunk_ids],
                "insufficient_evidence": grounded.insufficient_evidence,
            },
            "verification": None,
            "repairs": repairs,
        }

    return synthesize


__all__ = [
    "ANSWER_PROMPT_VERSION",
    "ANSWER_SCHEMA",
    "NO_EVIDENCE_ANSWER",
    "AgentState",
    "AnswerValidationError",
    "GroundedAnswer",
    "LLMError",
    "add_repair_feedback",
    "alias_evidence",
    "build_answer_messages",
    "make_synthesize_node",
    "parse_grounded_answer",
]
