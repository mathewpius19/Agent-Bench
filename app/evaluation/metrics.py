"""Aggregate eval results into the numbers the report shows. AI-written at the learner's request.

Pass policy: a run passes when no critical or major check failed. Minor checks
(latency, cost budgets) are reported but never fail a run. A runner error fails.

Definitions (n = number of runs, a run = one case x one repeat):
  pass_rate            passed runs / n
  pass_at_1            mean over cases of (passed repeats / repeats)
  pass_all_k           cases that passed every repeat / cases   (pass^k: reliability)
  critical_rate        runs with >= 1 failed critical check / n
  confidently_wrong    runs that claimed a supported answer (completed, not abstaining)
                       and still failed a critical check / n     (the "false clean" rate)
  abstain_recall       should-abstain runs that abstained / should-abstain runs
  over_abstain_rate    should-answer runs that abstained / should-answer runs
  needs_review_rate    runs the validator withheld / n
"""

import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

BLOCKING = ("critical", "major")


def run_passed(record: dict[str, Any]) -> bool:
    if record["status"] == "runner_error":
        return False
    return not any(c["severity"] in BLOCKING and not c["passed"] for c in record["checks"])


def _failed(record: dict[str, Any], severity: str) -> bool:
    return any(c["severity"] == severity and not c["passed"] for c in record["checks"])


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil(q * len(ordered)) - 1)
    return round(ordered[rank], 1)


@dataclass
class Metrics:
    runs: int
    cases: int
    repeats: int
    pass_rate: float | None
    pass_at_1: float | None
    pass_all_k: float | None
    critical_rate: float | None
    confidently_wrong: float | None
    abstain_recall: float | None
    over_abstain_rate: float | None
    needs_review_rate: float | None
    runner_errors: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    total_cost_usd: float | None
    cost_per_run_usd: float | None
    input_tokens: int | None
    output_tokens: int | None
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    failures_by_rule: dict[str, dict[str, int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute(records: list[dict[str, Any]]) -> Metrics:
    n = len(records)
    by_case: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_case[r["case_id"]].append(run_passed(r))
    cases = len(by_case)
    repeats = max((len(v) for v in by_case.values()), default=0)

    should_abstain = should_answer = abstained_right = over_abstained = 0
    for r in records:
        for c in r["checks"]:
            if c["rule"] != "abstains":
                continue
            expected = c.get("params", {}).get("expected") is True
            if expected:
                should_abstain += 1
                abstained_right += c["passed"]
            else:
                should_answer += 1
                over_abstained += r.get("insufficient_evidence") is True

    confidently_wrong = sum(
        1
        for r in records
        if r["status"] == "completed"
        and r.get("insufficient_evidence") is False
        and _failed(r, "critical")
    )

    latencies = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    costs = [r.get("cost_usd") for r in records]
    total_cost = None if any(c is None for c in costs) or not costs else sum(costs)  # type: ignore[arg-type]

    def token_sum(key: str) -> int | None:
        values = [r.get(key) for r in records]
        return None if any(v is None for v in values) or not values else int(sum(values))  # type: ignore[arg-type]

    by_category: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[r.get("category") or "uncategorized"].append(r)
    for name, rows in sorted(groups.items()):
        passed = sum(run_passed(r) for r in rows)
        by_category[name] = {
            "runs": len(rows),
            "passed": passed,
            "pass_rate": _ratio(passed, len(rows)),
            "critical_failures": sum(_failed(r, "critical") for r in rows),
        }

    failures: dict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        for c in r["checks"]:
            if not c["passed"]:
                failures[c["rule"]][c["severity"]] += 1

    return Metrics(
        runs=n,
        cases=cases,
        repeats=repeats,
        pass_rate=_ratio(sum(run_passed(r) for r in records), n),
        pass_at_1=round(sum(sum(v) / len(v) for v in by_case.values()) / cases, 4)
        if cases
        else None,
        pass_all_k=_ratio(sum(all(v) for v in by_case.values()), cases),
        critical_rate=_ratio(sum(_failed(r, "critical") for r in records), n),
        confidently_wrong=_ratio(confidently_wrong, n),
        abstain_recall=_ratio(abstained_right, should_abstain),
        over_abstain_rate=_ratio(over_abstained, should_answer),
        needs_review_rate=_ratio(sum(r["status"] == "needs_review" for r in records), n),
        runner_errors=sum(r["status"] == "runner_error" for r in records),
        latency_p50_ms=_percentile(latencies, 0.5),
        latency_p95_ms=_percentile(latencies, 0.95),
        total_cost_usd=round(total_cost, 6) if total_cost is not None else None,
        cost_per_run_usd=round(total_cost / n, 6) if total_cost is not None and n else None,
        input_tokens=token_sum("input_tokens"),
        output_tokens=token_sum("output_tokens"),
        by_category=by_category,
        failures_by_rule={rule: dict(sev) for rule, sev in sorted(failures.items())},
    )


def failed_runs(records: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    """Failed runs, critical first, with the checks that failed them."""
    rows = []
    for r in records:
        if run_passed(r):
            continue
        bad = [c for c in r["checks"] if not c["passed"] and c["severity"] in BLOCKING]
        rows.append({**r, "failed_checks": bad})
    rows.sort(key=lambda r: (not _failed(r, "critical"), r["case_index"], r["repeat"]))
    return rows[:limit]
