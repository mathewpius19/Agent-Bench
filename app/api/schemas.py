"""Request and response contracts for the HTTP API."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TaskStatus = Literal["completed", "needs_review", "failed", "timed_out"]


class TaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    # A conversation: follow-ups are rewritten into standalone questions using its
    # earlier turns. Up to `session_max_questions` per conversation.
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    corpus: str = Field(default="engineering-docs", pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    max_steps: int = Field(default=8, ge=1, le=20)
    allow_tools: bool = True
    model_profile: Literal["default"] = "default"
    agent: Literal["baseline", "graph"] | None = None  # None: the server's TASK_AGENT
    fixture: str = "baseline"  # mock world state for the engineering tools
    # Review the answer with the LLM judge against the corpus team's guide before
    # returning it: one retry with the judge's remarks, then needs_review.
    judge: bool = False

    @field_validator("fixture")
    @classmethod
    def known_fixture(cls, value: str) -> str:
        from app.tools.mock_metrics import FIXTURES

        if value not in FIXTURES:
            raise ValueError(f"unknown fixture; expected one of {sorted(FIXTURES)}")
        return value

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class Citation(BaseModel):
    document_id: str
    chunk_id: str
    source: str


class Verification(BaseModel):
    passed: bool
    reasons: list[str] = []


class Usage(BaseModel):
    """Values come from recorded calls only. None means the provider did not report it."""

    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    latency_ms: float


class ToolCallRecord(BaseModel):
    """One executed tool call, as the agent saw it. Outputs are mock/sanitized data."""

    tool: str
    status: str
    arguments: dict[str, Any] = {}
    output: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: float
    # Set when the call was made for an earlier question in the conversation and
    # carried into this one as evidence.
    from_turn: int | None = None


class ReviewAttempt(BaseModel):
    """One agent answer and the judge's review of it."""

    attempt: int
    task_id: str
    trace_id: str
    question: str  # what the agent was asked; attempt 2 includes the judge's remarks
    status: TaskStatus  # the agent's own status for this attempt
    answer: str | None
    citations: list[Citation] = []  # this attempt's sources, so a rejected one can be reviewed
    passed: bool | None  # None: not judged (no answer, or the judge failed)
    checks: list[dict[str, Any]] = []  # judge_grounded / judge_relevant / judge_guide
    feedback: str = ""  # what was sent to the next attempt
    judgment: dict[str, Any] | None = None  # claims, expectations, remarks, usage
    agent_cost_usd: float | None = None


class Review(BaseModel):
    """The judge gate's record for a live task."""

    judge_model: str
    prompt_version: str
    guide: str  # "<team>@<sha256 prefix>": which approved guide version graded it
    guide_path: str
    passed: bool | None
    held_for_review: bool  # the judge rejected the final answer: status is needs_review
    attempts: list[ReviewAttempt]
    judge_cost_usd: float | None = None
    total_cost_usd: float | None = None  # every agent attempt + every judge review


class SessionTurn(BaseModel):
    session_id: str
    turn: int  # this question's number in the conversation, from 1
    max_turns: int
    # The follow-up rewritten with the conversation's context, which the task ran
    # on. None: it ran on the question as typed.
    standalone_question: str | None = None
    rewrite_cost_usd: float | None = None
    # The message began with a reset phrase: earlier turns were cleared first.
    cleared: bool = False


class TaskResponse(BaseModel):
    task_id: str
    trace_id: str
    status: TaskStatus
    answer: str | None
    insufficient_evidence: bool | None
    citations: list[Citation]
    # The last draft when the verifier rejected it: shown for review, never as correct.
    withheld_answer: str | None = None
    tools_used: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    verification: Verification
    usage: Usage
    prompt_version: str
    corpus: str = "engineering-docs"
    error: str | None = None
    agent: Literal["baseline", "graph"] = "baseline"
    steps: int | None = None  # supervisor visits (graph only)
    repairs: int | None = None  # verifier-driven redrafts (graph only)
    model_calls: int | None = None
    review: Review | None = None  # set when the request asked for judge=true
    question: str | None = None  # what the user asked (set by the task routes)
    session: SessionTurn | None = None


class UploadedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.(md|txt)$")
    text: str = Field(min_length=1, max_length=5 * 1024 * 1024)


class IngestRequest(BaseModel):
    """Upload documents into a named corpus, then rebuild its index.

    Documents are sent as text, never as server paths.
    """

    model_config = ConfigDict(extra="forbid")

    corpus: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    documents: list[UploadedDocument] = Field(min_length=1, max_length=500)
    replace: bool = False


class EvaluationRequest(BaseModel):
    # TODO: design dataset and profile allowlists.
    pass
