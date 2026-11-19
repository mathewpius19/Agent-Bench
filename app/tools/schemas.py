"""Validated tool inputs and outputs. AI-written at the learner's request.

Every input model forbids extra fields, so a model-proposed argument that is
not in the schema is rejected rather than ignored.
"""

from typing import Literal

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
