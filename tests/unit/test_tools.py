"""Tests for the tool registry and the four starter tools."""

import json
import time
from typing import Any

import pytest

from app.tools.registry import DEFAULT_TOOLS, ToolContext, ToolRegistry, ToolSpec
from app.tools.schemas import CalculateInput, CalculateOutput

CTX = ToolContext()


class FakeRetriever:
    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        hit = {
            "chunk_id": "doc:sha:chars-v1:600:100:0",
            "document_id": "doc",
            "source": "/abs/path/orders-triage-runbook.md",
            "content_sha256": "sha",
            "chunk_index": 0,
            "text": "Check the payments service first.",
            "score": 0.712345,
        }
        return [hit][:top_k]


async def run(name: str, args: Any, ctx: ToolContext = CTX, **kw: Any) -> Any:
    return await ToolRegistry().execute(name, args, ctx, **kw)


def test_registry_exposes_only_read_only_tools() -> None:
    names = ToolRegistry().names
    assert names == [
        "mock_service_metrics",
        "get_service_config",
        "lookup_runbook",
        "calculate",
        "reconcile_cash_account",
        "flux_analysis",
        "get_gl_entries",
    ]
    assert not {"shell", "bash", "http_request", "exec"} & set(names)


def test_describe_gives_schemas_and_filters_by_allowlist() -> None:
    cards = ToolRegistry().describe(allowed={"calculate"})
    assert [card["name"] for card in cards] == ["calculate"]
    assert cards[0]["input_schema"]["additionalProperties"] is False


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([DEFAULT_TOOLS[0], DEFAULT_TOOLS[0]])


async def test_metrics_follow_the_selected_fixture() -> None:
    healthy = await run("mock_service_metrics", {"service": "payments"})
    degraded = await run(
        "mock_service_metrics", {"service": "payments"}, ToolContext(fixture="payments-degraded")
    )
    assert healthy.status == degraded.status == "ok"
    assert healthy.output["p95_latency_ms"] == 240.0
    assert degraded.output["p95_latency_ms"] == 1450.0
    assert degraded.output["error_rate_pct"] == 8.2


async def test_unknown_fixture_is_a_structured_error() -> None:
    result = await run("mock_service_metrics", {"service": "orders"}, ToolContext(fixture="nope"))
    assert result.status == "error"
    assert "unknown fixture" in result.error


async def test_config_never_returns_credentials() -> None:
    result = await run("get_service_config", {"service": "payments"})
    assert result.status == "ok"
    assert result.output["max_attempts"] == 2
    assert "database_url" not in result.output
    assert "PASSWORD" not in json.dumps(result.output)


async def test_runbook_lookup_returns_passages_without_host_paths() -> None:
    result = await run(
        "lookup_runbook", {"query": "orders errors"}, ToolContext(retriever=FakeRetriever())
    )
    assert result.status == "ok"
    passage = result.output["passages"][0]
    assert passage["source"] == "orders-triage-runbook.md"
    assert "score" not in passage  # the model reads this output


async def test_runbook_lookup_without_index_is_a_structured_error() -> None:
    result = await run("lookup_runbook", {"query": "x"})
    assert result.status == "error"
    assert "not available" in result.error


@pytest.mark.parametrize(
    "args,expected",
    [
        ({"operation": "add", "a": 2, "b": 3}, 5),
        ({"operation": "divide", "a": 9, "b": 3}, 3),
        ({"operation": "percent_change", "a": 240, "b": 1450}, 504.166667),
    ],
)
async def test_calculate(args: dict[str, Any], expected: float) -> None:
    result = await run("calculate", args)
    assert result.status == "ok"
    assert result.output["result"] == expected


async def test_division_by_zero_is_a_structured_error() -> None:
    result = await run("calculate", {"operation": "divide", "a": 1, "b": 0})
    assert result.status == "error"
    assert "division by zero" in result.error


@pytest.mark.parametrize(
    "name,args",
    [
        ("mock_service_metrics", {"service": "billing"}),
        ("mock_service_metrics", {"service": "orders", "window_minutes": 0}),
        ("mock_service_metrics", {"service": "orders", "command": "rm -rf /"}),
        ("mock_service_metrics", {}),
        ("mock_service_metrics", "orders"),
        ("lookup_runbook", {"query": ""}),
        ("calculate", {"operation": "pow", "a": 2, "b": 8}),
    ],
)
async def test_invalid_arguments_are_rejected_before_running(name: str, args: Any) -> None:
    result = await run(name, args)
    assert result.status == "invalid_arguments"
    assert result.output is None
    assert result.error


async def test_unknown_tool() -> None:
    result = await run("shell", {"cmd": "ls"})
    assert result.status == "unknown_tool"


async def test_tool_outside_task_allowlist_is_not_run() -> None:
    result = await run(
        "calculate", {"operation": "add", "a": 1, "b": 1}, allowed={"lookup_runbook"}
    )
    assert result.status == "not_allowed"
    assert result.output is None


def _slow(args: CalculateInput, ctx: ToolContext) -> CalculateOutput:
    time.sleep(0.3)
    return CalculateOutput(operation="add", result=0)


def _huge(args: CalculateInput, ctx: ToolContext) -> CalculateOutput:
    return CalculateOutput(operation="x" * 500, result=0)


async def test_slow_tool_times_out() -> None:
    spec = ToolSpec("slow", "slow", CalculateInput, CalculateOutput, _slow, timeout_seconds=0.05)
    result = await ToolRegistry([spec]).execute("slow", {"operation": "add", "a": 1, "b": 1}, CTX)
    assert result.status == "timeout"


async def test_oversized_result_is_rejected() -> None:
    spec = ToolSpec("huge", "huge", CalculateInput, CalculateOutput, _huge, max_result_chars=100)
    result = await ToolRegistry([spec]).execute("huge", {"operation": "add", "a": 1, "b": 1}, CTX)
    assert result.status == "too_large"
    assert result.output is None


async def test_results_record_arguments_and_duration() -> None:
    result = await run("get_service_config", {"service": "orders"})
    assert result.arguments == {"service": "orders"}
    assert result.duration_ms >= 0
    assert result.output["circuit_breaker_failures"] == 5
