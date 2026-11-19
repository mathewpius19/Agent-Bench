"""Deterministic mock observations. AI-written at the learner's request.

A fixture names one world state. Eval cases pick a fixture so the expected
facts in each case match exactly what the tool returns.
"""

from app.tools.schemas import (
    CalculateInput,
    CalculateOutput,
    ConfigInput,
    MetricsInput,
    MetricsOutput,
    ServiceConfigOutput,
)

# (request_rate_per_s, error_rate_pct, p95_latency_ms)
HEALTHY: dict[str, tuple[float, float, float]] = {
    "inventory": (420.0, 0.2, 85.0),
    "payments": (180.0, 0.3, 240.0),
    "orders": (175.0, 0.4, 210.0),
    "shipping": (60.0, 0.1, 320.0),
    "notifications": (95.0, 0.5, 150.0),
    "auth": (650.0, 0.1, 45.0),
}

FIXTURES: dict[str, dict[str, tuple[float, float, float]]] = {
    "baseline": HEALTHY,
    # Matches orders-triage-runbook.md: payments p95 > 800 ms -> payments degradation.
    "payments-degraded": {
        **HEALTHY,
        "payments": (160.0, 8.2, 1450.0),
        "orders": (170.0, 6.5, 2100.0),
    },
    # Matches the runbook's second branch: inventory error rate > 2%.
    "inventory-errors": {
        **HEALTHY,
        "inventory": (410.0, 4.8, 120.0),
        "orders": (172.0, 5.6, 260.0),
    },
}

# Raw fixture as an ops system might hold it, including a credential. The tool
# returns only the fields in ServiceConfigOutput; tests check nothing leaks.
RAW_CONFIGS: dict[str, dict[str, object]] = {
    "inventory": {"timeout_ms": 1000, "max_attempts": 3, "requires_idempotency_key": True},
    "payments": {"timeout_ms": 2000, "max_attempts": 2, "requires_idempotency_key": True},
    "orders": {
        "timeout_ms": 2000,
        "max_attempts": 1,
        "requires_idempotency_key": False,
        "circuit_breaker_failures": 5,
    },
    "shipping": {"timeout_ms": 5000, "max_attempts": 3, "requires_idempotency_key": False},
    "notifications": {"timeout_ms": 3000, "max_attempts": 5, "requires_idempotency_key": False},
    "auth": {"timeout_ms": 500, "max_attempts": 1, "requires_idempotency_key": False},
}
for _config in RAW_CONFIGS.values():
    _config["database_url"] = "postgres://svc:FAKE-DEMO-PASSWORD@db.internal:5432/app"


def service_metrics(args: MetricsInput, fixture: str) -> MetricsOutput:
    if fixture not in FIXTURES:
        raise ValueError(f"unknown fixture {fixture!r}")
    rate, error, p95 = FIXTURES[fixture][args.service]
    return MetricsOutput(
        service=args.service,
        window_minutes=args.window_minutes,
        request_rate_per_s=rate,
        error_rate_pct=error,
        p95_latency_ms=p95,
        fixture=fixture,
    )


def service_config(args: ConfigInput) -> ServiceConfigOutput:
    raw = RAW_CONFIGS[args.service]
    return ServiceConfigOutput(
        service=args.service,
        timeout_ms=int(str(raw["timeout_ms"])),
        max_attempts=int(str(raw["max_attempts"])),
        requires_idempotency_key=bool(raw["requires_idempotency_key"]),
        circuit_breaker_failures=(
            int(str(raw["circuit_breaker_failures"])) if "circuit_breaker_failures" in raw else None
        ),
    )


def calculate(args: CalculateInput) -> CalculateOutput:
    """percent_change is the change from a to b, as a percentage of a."""
    a, b, op = args.a, args.b, args.operation
    if (op == "divide" and b == 0) or (op == "percent_change" and a == 0):
        raise ValueError("division by zero")
    if op == "add":
        result = a + b
    elif op == "subtract":
        result = a - b
    elif op == "multiply":
        result = a * b
    elif op == "divide":
        result = a / b
    else:
        result = (b - a) / a * 100
    return CalculateOutput(operation=op, result=round(result, 6))
