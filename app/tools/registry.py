"""Allowlisted tool registry. AI-written at the learner's request.

`execute()` never raises. Every outcome, including bad arguments and crashes,
comes back as a ToolResult the ReAct loop can show the model. Call budgets
(max tool calls per task) belong to the loop, not the registry.
"""

import asyncio
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from app.tools import docs_lookup, ledger, mock_metrics
from app.tools.schemas import (
    CalculateInput,
    CalculateOutput,
    ConfigInput,
    FluxInput,
    FluxOutput,
    GLEntriesInput,
    GLEntriesOutput,
    MetricsInput,
    MetricsOutput,
    ReconcileInput,
    ReconcileOutput,
    RunbookInput,
    RunbookOutput,
    ServiceConfigOutput,
)

ToolStatus = Literal[
    "ok", "unknown_tool", "not_allowed", "invalid_arguments", "timeout", "error", "too_large"
]


@dataclass(frozen=True)
class ToolContext:
    """Per-task inputs a tool may need. `fixture` selects the mock world state."""

    fixture: str = "baseline"
    retriever: docs_lookup.EvidenceSearcher | None = None
    ledger_path: str | None = None  # read-only SQLite ledger for the accounting tools


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[Any, ToolContext], BaseModel]
    timeout_seconds: float = 2.0
    max_result_chars: int = 8000


class ToolResult(BaseModel):
    tool: str
    status: ToolStatus
    arguments: dict[str, Any]
    output: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: float


def _runbook(args: RunbookInput, ctx: ToolContext) -> RunbookOutput:
    if ctx.retriever is None:
        raise RuntimeError("runbook index is not available")
    return docs_lookup.lookup_runbook(args, ctx.retriever)


DEFAULT_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "mock_service_metrics",
        "Current request rate, error rate (%) and p95 latency (ms) for one service.",
        MetricsInput,
        MetricsOutput,
        lambda args, ctx: mock_metrics.service_metrics(args, ctx.fixture),
    ),
    ToolSpec(
        "get_service_config",
        "Sanitized timeout, retry and circuit-breaker settings for one service.",
        ConfigInput,
        ServiceConfigOutput,
        lambda args, ctx: mock_metrics.service_config(args),
    ),
    ToolSpec(
        "lookup_runbook",
        "Search the indexed engineering documents and return matching passages.",
        RunbookInput,
        RunbookOutput,
        _runbook,
        timeout_seconds=10.0,
        max_result_chars=12000,
    ),
    ToolSpec(
        "calculate",
        "Exact arithmetic on two numbers: add, subtract, multiply, divide, percent_change.",
        CalculateInput,
        CalculateOutput,
        lambda args, ctx: mock_metrics.calculate(args),
    ),
    ToolSpec(
        "reconcile_cash_account",
        "Bank reconciliation for one cash account and period: the period-end GL (book) "
        "balance and bank statement balance, outstanding checks, deposits in transit, "
        "unexplained difference, stale items and possible duplicate entries. Cash "
        "accounts: 1010 Cash - Operating, 1020 Cash - Payroll. Computed from the ledger; "
        "read-only.",
        ReconcileInput,
        ReconcileOutput,
        lambda args, ctx: ledger.reconcile_cash(args, ctx.ledger_path),
        max_result_chars=12000,
    ),
    ToolSpec(
        "flux_analysis",
        "Period-over-period change for one revenue or expense account, whether it exceeds "
        "the flux policy thresholds, and the GL lines that drove it. Read-only.",
        FluxInput,
        FluxOutput,
        lambda args, ctx: ledger.flux(args, ctx.ledger_path),
    ),
    ToolSpec(
        "get_gl_entries",
        "General-ledger entries posted to one account in one period (up to 50 rows), the "
        "period's net activity, and for a cash account its period-end GL balance. For a "
        "bank reconciliation, use reconcile_cash_account. Read-only.",
        GLEntriesInput,
        GLEntriesOutput,
        lambda args, ctx: ledger.gl_entries(args, ctx.ledger_path),
        max_result_chars=12000,
    ),
)

# Which tools each corpus's agent may use. A corpus not listed gets every tool.
TOOL_SETS: dict[str, set[str]] = {
    "engineering-docs": {
        "mock_service_metrics",
        "get_service_config",
        "lookup_runbook",
        "calculate",
    },
    "accounting-close": {"reconcile_cash_account", "flux_analysis", "get_gl_entries", "calculate"},
}


class ToolRegistry:
    def __init__(self, specs: Iterable[ToolSpec] = DEFAULT_TOOLS) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"duplicate tool name {spec.name!r}")
            self._specs[spec.name] = spec

    @property
    def names(self) -> list[str]:
        return list(self._specs)

    def specs(self, allowed: set[str] | None = None) -> list[ToolSpec]:
        """The registered tools, optionally limited to an allowlist."""
        return [s for s in self._specs.values() if allowed is None or s.name in allowed]

    def describe(self, allowed: set[str] | None = None) -> list[dict[str, Any]]:
        """Tool cards for the model prompt: name, purpose and JSON input schema."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.input_model.model_json_schema(),
            }
            for spec in self._specs.values()
            if allowed is None or spec.name in allowed
        ]

    async def execute(
        self,
        name: str,
        arguments: Any,
        context: ToolContext,
        allowed: set[str] | None = None,
    ) -> ToolResult:
        started = time.perf_counter()
        args_dict = arguments if isinstance(arguments, dict) else {}

        def result(status: ToolStatus, **fields: Any) -> ToolResult:
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            return ToolResult(
                tool=name, status=status, arguments=args_dict, duration_ms=elapsed, **fields
            )

        spec = self._specs.get(name)
        if spec is None:
            return result("unknown_tool", error=f"no tool named {name!r}")
        if allowed is not None and name not in allowed:
            return result("not_allowed", error=f"tool {name!r} is not allowed for this task")
        try:
            parsed = spec.input_model.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                for err in exc.errors()
            )
            return result("invalid_arguments", error=problems)
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(spec.handler, parsed, context), spec.timeout_seconds
            )
            output = spec.output_model.model_validate(raw.model_dump()).model_dump()
        except TimeoutError:
            # The worker thread cannot be killed; handlers must be short and side-effect free.
            return result("timeout", error=f"exceeded {spec.timeout_seconds:g}s")
        except Exception as exc:  # noqa: BLE001 - surfaced as a structured result
            return result("error", error=f"{type(exc).__name__}: {exc}"[:300])
        if len(json.dumps(output)) > spec.max_result_chars:
            return result("too_large", error=f"result exceeds {spec.max_result_chars} chars")
        return result("ok", output=output)
