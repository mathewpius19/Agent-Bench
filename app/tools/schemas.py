"""Validated tool inputs and outputs. AI-written at the learner's request.

Every input model forbids extra fields, so a model-proposed argument that is
not in the schema is rejected rather than ignored.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Service = Literal["inventory", "payments", "orders", "shipping", "notifications", "auth"]


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MetricsInput(StrictInput):
    service: Service
    window_minutes: int = Field(default=15, ge=1, le=1440)


class MetricsOutput(BaseModel):
    service: Service
    window_minutes: int
    request_rate_per_s: float
    error_rate_pct: float
    p95_latency_ms: float
    fixture: str


class ConfigInput(StrictInput):
    service: Service


class ServiceConfigOutput(BaseModel):
    service: Service
    timeout_ms: int
    max_attempts: int
    requires_idempotency_key: bool
    circuit_breaker_failures: int | None


class RunbookInput(StrictInput):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)


class RunbookPassage(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    text: str
    score: float


class RunbookOutput(BaseModel):
    passages: list[RunbookPassage]


class CalculateInput(StrictInput):
    operation: Literal["add", "subtract", "multiply", "divide", "percent_change"]
    a: float = Field(allow_inf_nan=False)
    b: float = Field(allow_inf_nan=False)


class CalculateOutput(BaseModel):
    operation: str
    result: float


# --- Ledger tools (app/tools/ledger.py). Amounts are exact decimal strings. -------


def _account() -> Any:
    return Field(
        pattern=r"^\d{4}$",
        description="4-digit GL account number from the question or chart of accounts; never guess",
    )


def _period() -> Any:
    return Field(
        pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
        description="Fiscal period YYYY-MM from the question; never guess",
    )


class ReconcileInput(StrictInput):
    account: str = _account()
    period: str = _period()


class ReconItem(BaseModel):
    type: Literal["outstanding_check", "deposit_in_transit", "bank_only"]
    ref: str
    date: str
    description: str
    amount: str  # positive; bank_only keeps its sign
    age_days: int
    gl_entry_id: str | None = None


class ReconException(BaseModel):
    type: Literal["unexplained_difference", "stale_item", "possible_duplicate", "statement_missing"]
    detail: str
    ref: str | None = None
    amount: str | None = None


class ReconcileOutput(BaseModel):
    account: str
    account_name: str
    period: str
    as_of: str
    status: Literal["reconciled", "reconciled_with_exceptions", "unreconciled", "statement_missing"]
    statement_available: bool
    gl_balance: str
    bank_balance: str | None = None
    bank_minus_gl_before_items: str | None = None  # bank - GL, before reconciling items
    deposits_in_transit_total: str | None = None
    outstanding_checks_total: str | None = None
    bank_only_total: str | None = None
    adjusted_bank_balance: str | None = None
    adjusted_book_balance: str | None = None
    unexplained_difference: str | None = None
    matched_count: int = 0
    reconciling_items: list[ReconItem] = []
    exceptions: list[ReconException] = []


class FluxInput(StrictInput):
    account: str = _account()
    period: str = _period()


class FluxDriver(BaseModel):
    description: str
    change_amount: str
    prior_amount: str
    current_amount: str


class FluxOutput(BaseModel):
    account: str
    account_name: str
    period: str
    prior_period: str
    current_amount: str
    prior_amount: str
    change_amount: str
    change_pct: str
    threshold: str
    requires_explanation: bool
    drivers: list[FluxDriver]


class GLEntriesInput(StrictInput):
    account: str = _account()
    period: str = _period()
    limit: int = Field(default=25, ge=1, le=50)


class GLEntry(BaseModel):
    entry_id: str
    journal_id: str
    posted_on: str
    description: str
    amount: str
    ref: str


class GLEntriesOutput(BaseModel):
    account: str
    period: str
    total_entries: int
    returned: int
    # Net of every entry in the period, including any beyond the returned rows.
    period_activity: str
    # The GL (book) balance at period end, for an account with an opening balance (the
    # cash accounts); the same figure as reconcile_cash_account's gl_balance. None for
    # revenue and expense accounts, which have activity but no carried balance.
    period_end_balance: str | None = None
    entries: list[GLEntry]
