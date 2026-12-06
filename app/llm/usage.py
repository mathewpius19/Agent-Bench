"""Per-task usage totals from recorded model calls. AI-written at the learner's request.

A total is None if any call did not report that value: summing only the known
calls would understate real usage and cost.
"""

from dataclasses import dataclass
from typing import Any

from app.llm.client import LLMResponse


def call_attributes(response: LLMResponse) -> dict[str, Any]:
    """What a model_call span records about a reply: usage, cost and where it ran."""
    return {
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "cost_usd": response.cost_usd,
        "provider": response.provider,
        "generation_id": response.generation_id,
    }


def _add(total: float | None, value: float | None) -> float | None:
    return None if total is None or value is None else total + value


@dataclass
class UsageTotals:
    calls: int = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    cost_usd: float | None = 0.0
    model_ms: float | None = 0.0

    def add(self, response: LLMResponse) -> None:
        self.calls += 1
        tokens_in = _add(self.input_tokens, response.input_tokens)
        tokens_out = _add(self.output_tokens, response.output_tokens)
        self.input_tokens = int(tokens_in) if tokens_in is not None else None
        self.output_tokens = int(tokens_out) if tokens_out is not None else None
        self.cost_usd = _add(self.cost_usd, response.cost_usd)
        self.model_ms = _add(self.model_ms, response.duration_ms)
