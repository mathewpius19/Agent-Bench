import operator
from typing import Annotated, Any, Literal, TypedDict

Route = Literal["retrieve", "tools", "synthesize", "verify", "finish"]
Outcome = Literal["completed", "needs_review", "failed", "step_limit"]


class Evidence(TypedDict):
    chunk_id: str
    document_id: str
    source: str  # corpus-relative, e.g. "payments.md"
    text: str
    score: float


class ToolCall(TypedDict):
    """One executed tool call: a ToolResult.model_dump() from app.tools.registry."""

    tool: str
    status: str  # "ok", "invalid_arguments", "timeout", ...
    arguments: dict[str, Any]
    output: dict[str, Any] | None
    error: str | None
    duration_ms: float


class Draft(TypedDict):
    answer: str
    cited_chunk_ids: list[str]  # real chunk IDs, not prompt aliases
    insufficient_evidence: bool


class VerificationResult(TypedDict):
    passed: bool
    reasons: list[str]


def merge_evidence(existing: list[Evidence] | None, new: list[Evidence] | None) -> list[Evidence]:
    """Reducer for `evidence`: keep existing items, append new ones not already present.

    Rules (tests/unit/test_agent_state.py checks each one):
    1. Identity is `chunk_id`. A new item whose chunk_id already exists is dropped.
    2. Order: existing items first, in their order, then new items in theirs.
    3. Duplicates inside `new` itself are also dropped (first one wins).
    4. Either argument may be None (LangGraph passes None before the first update).
    5. Return a new list. Never modify `existing` or `new`.
    """

    result = list(existing or [])
    existing_ids = {id["chunk_id"] for id in result}

    for chunks in new or []:
        id = chunks["chunk_id"]
        if not id or id not in existing_ids:
            result.append(chunks)
            existing_ids.add(id)
    return result


class AgentState(TypedDict, total=False):
    # Inputs, set once when the graph starts.
    question: str
    corpus: str
    allow_tools: bool
    max_steps: int  # supervisor visits allowed before a forced finish
    max_tool_calls: int
    # Earlier turns of a conversation (app/agents/conversation.py context()); context
    # for the answer, never evidence.
    conversation: list[dict[str, Any]]

    # Progress, updated by nodes.
    step: int  # supervisor visits so far
    route: Route  # the supervisor's latest decision
    retrieval_done: bool
    evidence: Annotated[list[Evidence], merge_evidence]
    tool_calls: Annotated[list[ToolCall], operator.add]
    tools_done: bool  # the tool agent chose to stop, or hit its budget
    draft: Draft | None
    verification: VerificationResult | None
    repairs: int

    # Result, set by a node that fails (outcome/error) or by the finish node.
    outcome: Outcome | None
    error: str | None
