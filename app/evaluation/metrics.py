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

LLM judge (only runs that have judge checks; see app/evaluation/judges.py):
  groundedness         mean over judged runs of supported claims / claims
  guide_pass_rate      judged runs that met every applicable team-guide expectation
  held_back            runs the agent completed but the judge rejected after any
                       retry (status needs_review) / n: wrong answers stopped
  retried              runs whose first answer the judge rejected / judged runs
  fixed_on_retry       retried runs whose second answer the judge accepted / retried
  judge_overturned     runs the rules passed but the judge failed / judged runs
  judge_rescued        runs the rules failed but the judge passed / judged runs
                       Both disagreement lists are what a human reviews to calibrate
                       the judge: neither side is assumed right.
  judge_consistency    cases (with 2+ repeats) where the judge gave the same verdict
                       on the first answer in every repeat / those cases. The judge
                       model is sampled, so this measures how stable its verdicts
                       are; each inconsistent case is a candidate guide lesson.
"""

import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

BLOCKING = ("critical", "major")
JUDGE_PREFIX = "judge_"


def is_judge_check(check: dict[str, Any]) -> bool:
    return str(check["rule"]).startswith(JUDGE_PREFIX)


def rules_passed(record: dict[str, Any]) -> bool:
    """Passed on the deterministic checks alone."""
    if record["status"] == "runner_error":
        return False
    return not any(
        c["severity"] in BLOCKING and not c["passed"] and not is_judge_check(c)
        for c in record["checks"]
    )


def judge_passed(record: dict[str, Any]) -> bool | None:
    """None when the run has no judge checks."""
    checks = [c for c in record["checks"] if is_judge_check(c)]
    return all(c["passed"] for c in checks) if checks else None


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
    judged_runs: int = 0
    groundedness: float | None = None
    guide_pass_rate: float | None = None
    held_back: float | None = None
    retried: float | None = None
    fixed_on_retry: float | None = None
    judge_overturned: float | None = None
    judge_rescued: float | None = None
    judge_errors: int = 0
    judge_cost_usd: float | None = None
    judge_consistency: float | None = None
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

    judged = [r for r in records if judge_passed(r) is not None]
    scores = [
        r["judge"]["groundedness"] for r in judged if r["judge"].get("groundedness") is not None
    ]
    guide_checks = [c for r in judged for c in r["checks"] if c["rule"] == "judge_guide"]
    retried = [r for r in judged if len(r.get("attempts", [])) > 1]
    judge_costs = [
        a.get("judge_cost_usd")
        for r in records
        for a in r.get("attempts", [])
        if a.get("judge_passed") is not None
    ]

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
        judged_runs=len(judged),
        groundedness=round(sum(scores) / len(scores), 4) if scores else None,
        guide_pass_rate=_ratio(sum(c["passed"] for c in guide_checks), len(guide_checks)),
        held_back=_ratio(
            sum(
                r["status"] == "needs_review" and r.get("agent_status") == "completed"
                for r in judged
            ),
            n,
        )
        if judged
        else None,
        retried=_ratio(len(retried), len(judged)),
        fixed_on_retry=_ratio(
            sum(r["attempts"][-1]["judge_passed"] is True for r in retried), len(retried)
        ),
        judge_overturned=_ratio(
            sum(rules_passed(r) and not judge_passed(r) for r in judged), len(judged)
        ),
        judge_rescued=_ratio(
            sum(not rules_passed(r) and bool(judge_passed(r)) for r in judged), len(judged)
        ),
        judge_errors=sum(bool(r.get("judge", {}).get("errors")) for r in records),
        judge_cost_usd=None
        if not judge_costs or any(c is None for c in judge_costs)
        else round(sum(judge_costs), 6),
        judge_consistency=_ratio(
            sum(len(set(v)) == 1 for v in first_verdicts(records).values()),
            len(first_verdicts(records)),
        ),
        by_category=by_category,
        failures_by_rule={rule: dict(sev) for rule, sev in sorted(failures.items())},
    )


def first_verdicts(records: list[dict[str, Any]]) -> dict[str, list[bool]]:
    """Per case with 2+ judged repeats: the judge's verdict on the first answer, by repeat.

    The first answer, because a retry gets the judge's remarks and is a different input.
    """
    out: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    for r in records:
        attempts = r.get("attempts") or []
        if attempts and attempts[0].get("judge_passed") is not None:
            out[r["case_id"]].append((r["repeat"], bool(attempts[0]["judge_passed"])))
    return {
        case: [verdict for _, verdict in sorted(rows)]
        for case, rows in out.items()
        if len(rows) > 1
    }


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
