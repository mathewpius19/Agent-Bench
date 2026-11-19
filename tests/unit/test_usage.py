"""AI-written tests for per-task usage totals."""

from app.llm.client import LLMResponse
from app.llm.usage import UsageTotals


def response(tokens_in: int | None = 100, cost: float | None = 0.001) -> LLMResponse:
    return LLMResponse("{}", "m", tokens_in, 10, 50.0, "stop", cost)


def test_totals_sum_reported_values() -> None:
    totals = UsageTotals()
    totals.add(response())
    totals.add(response(tokens_in=200, cost=0.002))
    assert (totals.calls, totals.input_tokens, totals.output_tokens) == (2, 300, 20)
    assert totals.cost_usd is not None and abs(totals.cost_usd - 0.003) < 1e-12
    assert totals.model_ms == 100.0


def test_any_unreported_value_makes_the_total_unknown() -> None:
    totals = UsageTotals()
    totals.add(response(cost=None))
    totals.add(response())
    assert totals.cost_usd is None
    assert totals.input_tokens == 200


def test_no_calls_means_zero_usage() -> None:
    assert UsageTotals().input_tokens == 0
