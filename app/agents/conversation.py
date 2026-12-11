"""Conversations: earlier turns carried into the next question. AI-written.

Used by the task API and the eval runner, so evals test what users get.

Each turn keeps the question as typed, the question it ran on, its final status,
its answer (accepted or held, labelled with the status) and its successful tool
calls. The next question uses them three ways:

  rewrite    a follow-up becomes a standalone question ("What about December?" ->
             "Is account 1010 reconciled for December 2026?"). Search, tools,
             verifier and judge all work on that question.
  context    the answer model sees the earlier turns, so it can relate the answer
             to earlier results. Context is not evidence: facts still need evidence.
  carried    earlier tool outputs are real ledger/service data, so they come
             forward as evidence the answer may cite and the checks can trace.

A message that starts with a reset phrase ("start over", "forget that", ...)
clears the conversation first.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, TypedDict

from app.agents.state import Evidence
from app.evaluation.rules import extract_amounts
from app.llm.client import LLMClient, LLMError
from app.llm.prompts import REWRITE_SCHEMA, build_rewrite_messages


class Turn(TypedDict):
    question: str  # as typed
    asked: str  # the question the task ran on (the rewrite, or as typed)
    status: str  # final status: completed, needs_review, failed, timed_out
    answer: str | None  # the final answer, accepted or held
    tool_calls: list[dict[str, Any]]  # this turn's successful calls: tool, arguments, output


RESET_PATTERN = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:start\s+over|reset|new\s+topic"
    r"|forget\s+(?:that|this|everything|the\s+(?:previous|last|earlier)\s+(?:answers?|results?|questions?))"
    r"|ignore\s+(?:the\s+|my\s+)?(?:previous|last|earlier)\s+(?:answers?|results?|questions?))"
    r"\b[\s,.;:!-]*",
    re.IGNORECASE,
)

# Tool outputs carried into a question: the most recent distinct calls.
MAX_CARRIED = 6
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def split_reset(message: str) -> tuple[bool, str]:
    """(True, the rest of the message) when it starts with a reset phrase."""
    match = RESET_PATTERN.match(message)
    if match is None:
        return False, message
    return True, message[match.end() :].strip()


def context(turns: list[Turn]) -> list[dict[str, Any]]:
    """The earlier turns as the answer and rewrite prompts see them."""
    return [
        {
            "question_number": number,
            "question": turn["asked"],
            "status": turn["status"],
            "answer": (turn["answer"] or "")[:1500] or None,
        }
        for number, turn in enumerate(turns, 1)
    ]


def carried_calls(turns: list[Turn]) -> list[dict[str, Any]]:
    """Earlier successful tool calls, newest first per (tool, arguments), oldest first
    in the result, at most MAX_CARRIED. Each is a full tool-call record (it did not
    run in this question: 0 ms) marked with its question number."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for number in range(len(turns), 0, -1):
        for call in reversed(turns[number - 1]["tool_calls"]):
            key = json.dumps([call["tool"], call.get("arguments")], sort_keys=True)
            if key in seen or len(out) >= MAX_CARRIED:
                continue
            seen.add(key)
            out.append(
                {**call, "status": "ok", "error": None, "duration_ms": 0.0, "from_turn": number}
            )
    return out[::-1]


def carried_evidence(call: dict[str, Any]) -> Evidence:
    """An earlier question's tool call as an evidence item (cf. tool_result_evidence)."""
    name, turn = str(call["tool"]), call["from_turn"]
    record = {"tool": name, "arguments": call.get("arguments"), "output": call.get("output")}
    return {
        "chunk_id": f"question-{turn}:{name}:{json.dumps(call.get('arguments'), sort_keys=True)}",
        "document_id": f"tool:{name}",
        "source": f"tool:{name}",
        "text": f"Tool result from earlier question {turn}: "
        + json.dumps(record, sort_keys=True, ensure_ascii=False),
        "score": 1.0,
    }


async def rewrite(
    question: str, turns: list[Turn], llm: LLMClient
) -> tuple[str | None, float | None]:
    """The follow-up as a standalone question, and the rewrite's cost.

    None when there is nothing to resolve, or the rewrite cannot be trusted: the
    model failed, or it added a figure that is not in the user's questions, an
    accepted answer or an earlier tool output (a held answer's figures may be
    wrong). The task then runs on the question as typed.
    """
    if not turns:
        return None, None
    try:
        response = await llm.generate(
            build_rewrite_messages(question, context(turns)), response_schema=REWRITE_SCHEMA
        )
        rewritten = json.loads(response.text)["question"].strip()
    except (LLMError, ValueError, KeyError, TypeError, AttributeError):
        return None, None
    stated = [question]
    for turn in turns:
        stated += [turn["question"], turn["asked"]]
        if turn["status"] == "completed" and turn["answer"]:
            stated.append(turn["answer"])
        stated += [json.dumps(call.get("output")) for call in turn["tool_calls"]]
    known = {abs(a) for text in stated for a in extract_amounts(text)}
    if (
        not rewritten
        or len(rewritten) > 2000
        or any(abs(a) not in known for a in extract_amounts(rewritten))
    ):
        return None, response.cost_usd
    return (None if rewritten == question else rewritten), response.cost_usd


def record(question: str, asked: str, task: Any) -> Turn:
    """The turn to keep for a finished task (a TaskResponse)."""
    return {
        "question": question,
        "asked": asked,
        "status": task.status,
        "answer": task.answer or task.withheld_answer,
        "tool_calls": [
            {"tool": c.tool, "arguments": c.arguments, "output": c.output}
            for c in task.tool_calls
            if c.status == "ok" and c.output and c.from_turn is None
        ],
    }


class ConversationStore:
    """<directory>/<corpus>/<session_id>.json: survives a restart; one machine only."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def _path(self, corpus: str, session_id: str) -> Path:
        if not SESSION_ID.fullmatch(session_id) or not SESSION_ID.fullmatch(corpus):
            raise ValueError("invalid session or corpus id")
        return self.directory / corpus / f"{session_id}.json"

    def load(self, corpus: str, session_id: str) -> list[Turn]:
        path = self._path(corpus, session_id)
        if not path.exists():
            return []
        turns: list[Turn] = json.loads(path.read_text("utf-8"))
        return turns

    def save(self, corpus: str, session_id: str, turns: list[Turn]) -> None:
        path = self._path(corpus, session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def clear(self, corpus: str, session_id: str) -> None:
        self._path(corpus, session_id).unlink(missing_ok=True)
