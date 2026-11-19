"""Render a run (or a comparison of two runs) as Markdown. AI-written at the learner's request."""

from typing import Any

from app.evaluation.metrics import Metrics, compute, failed_runs, run_passed

HEADLINE = [
    ("pass_rate", "Pass rate (runs)", "higher"),
    ("pass_all_k", "pass^k (every repeat passed)", "higher"),
    ("critical_rate", "Critical failure rate", "lower"),
    ("confidently_wrong", "Confidently wrong (false clean)", "lower"),
    ("abstain_recall", "Abstained when it should", "higher"),
    ("over_abstain_rate", "Abstained when it should not", "lower"),
    ("needs_review_rate", "Withheld by validator", "lower"),
]


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | int | None, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:,}{unit}"


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.6f}"


def render_run(manifest: dict[str, Any], records: list[dict[str, Any]]) -> str:
    m = compute(records)
    agent = manifest.get("agent", {})
    lines = [
        f"# Eval report: {manifest['run_id']}",
        "",
        "| | |",
        "|---|---|",
        f"| Agent | {agent.get('name')} · {agent.get('model')} · "
        f"prompt {agent.get('prompt_version')} |",
        f"| Rule pack | `{manifest.get('rulepack')}` |",
        f"| Dataset | `{manifest['dataset']['path']}` · {m.cases} cases · "
        f"sha256 `{manifest['dataset']['sha256'][:12]}` |",
        f"| Corpus | {manifest['corpus']['name']} · "
        f"generation `{manifest['corpus']['generation'][:12]}` |",
        f"| Repeats | {m.repeats} ({m.runs} runs) |",
        f"| Code | `{(manifest.get('git') or {}).get('commit') or 'unknown'}`"
        f"{' (uncommitted changes)' if (manifest.get('git') or {}).get('dirty') else ''} |",
        f"| Started | {manifest.get('started_at')} |",
        "",
        "A run passes when no critical or major check fails. Minor checks are reported only.",
        "",
        "## Headline",
        "",
        "| Metric | Value | Better |",
        "|---|---|---|",
    ]
    for key, label, better in HEADLINE:
        lines.append(f"| {label} | {_pct(getattr(m, key))} | {better} |")
    lines += [
        "",
        "## Cost and latency (recorded calls only)",
        "",
        "| p50 latency | p95 latency | Total cost | Cost per run | Tokens in / out |",
        "|---|---|---|---|---|",
        f"| {_num(m.latency_p50_ms, ' ms')} | {_num(m.latency_p95_ms, ' ms')} | "
        f"{_usd(m.total_cost_usd)} | {_usd(m.cost_per_run_usd)} | "
        f"{_num(m.input_tokens)} / {_num(m.output_tokens)} |",
        "",
        "## By category",
        "",
        "| Category | Runs | Passed | Pass rate | Critical failures |",
        "|---|---|---|---|---|",
    ]
    for name, row in m.by_category.items():
        lines.append(
            f"| {name} | {row['runs']} | {row['passed']} | {_pct(row['pass_rate'])} | "
            f"{row['critical_failures']} |"
        )
    lines += ["", "## Failed checks by rule", ""]
    if m.failures_by_rule:
        lines += ["| Rule | Critical | Major | Minor |", "|---|---|---|---|"]
        for rule, sev in m.failures_by_rule.items():
            lines.append(
                f"| {rule} | {sev.get('critical', 0)} | {sev.get('major', 0)} | "
                f"{sev.get('minor', 0)} |"
            )
    else:
        lines.append("No failed checks.")
    lines += ["", "## Failures", ""]
    failures = failed_runs(records)
    if not failures:
        lines.append("Every run passed.")
    for r in failures:
        lines += [
            f"### {r['case_id']} (repeat {r['repeat']}) · {r.get('category')} · {r['status']}",
            "",
            f"**Question:** {r['question']}",
            "",
            f"**Answer:** {r.get('answer') or r.get('error') or '(none)'}",
            "",
            f"**Trace:** `{r.get('trace_id', 'n/a')}`",
            "",
        ]
        for c in r["failed_checks"]:
            lines.append(f"- **{c['severity']}** `{c['rule']}`: {c['reason']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_comparison(
    left: tuple[dict[str, Any], list[dict[str, Any]]],
    right: tuple[dict[str, Any], list[dict[str, Any]]],
) -> str:
    (lm, lr), (rm, rr) = left, right
    a, b = compute(lr), compute(rr)

    def name(manifest: dict[str, Any]) -> str:
        agent = manifest.get("agent", {})
        return f"{agent.get('name')} · {agent.get('model')}"

    warnings = []
    if lm["dataset"]["sha256"] != rm["dataset"]["sha256"]:
        warnings.append("Datasets differ: the comparison is not like for like.")
    if lm.get("rulepack") != rm.get("rulepack"):
        warnings.append("Rule packs differ: the same answer may be judged differently.")
    if lm["corpus"] != rm["corpus"]:
        warnings.append("Corpus generations differ.")

    lines = [
        f"# Comparison: {lm['run_id']} vs {rm['run_id']}",
        "",
        f"- **A:** {name(lm)}",
        f"- **B:** {name(rm)}",
        "",
    ]
    lines += [f"> ⚠ {w}" for w in warnings] + ([""] if warnings else [])
    lines += ["| Metric | A | B | Change | Better |", "|---|---|---|---|---|"]
    for key, label, better in HEADLINE:
        va, vb = getattr(a, key), getattr(b, key)
        change = "n/a" if va is None or vb is None else f"{(vb - va) * 100:+.1f} pts"
        lines.append(f"| {label} | {_pct(va)} | {_pct(vb)} | {change} | {better} |")
    lines += [
        f"| p95 latency | {_num(a.latency_p95_ms, ' ms')} | "
        f"{_num(b.latency_p95_ms, ' ms')} | | lower |",
        f"| Cost per run | {_usd(a.cost_per_run_usd)} | {_usd(b.cost_per_run_usd)} | | lower |",
        "",
        "## Cases that changed",
        "",
    ]
    lines += _changed_cases(lr, rr) or ["No case changed outcome."]
    return "\n".join(lines).rstrip() + "\n"


def _changed_cases(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[str]:
    def rates(records: list[dict[str, Any]]) -> dict[str, float]:
        grouped: dict[str, list[bool]] = {}
        for r in records:
            grouped.setdefault(r["case_id"], []).append(run_passed(r))
        return {k: sum(v) / len(v) for k, v in grouped.items()}

    a, b = rates(left), rates(right)
    rows = []
    for case in sorted(set(a) | set(b)):
        if a.get(case) != b.get(case):
            rows.append(f"- `{case}`: {_pct(a.get(case))} → {_pct(b.get(case))}")
    return rows


__all__ = ["Metrics", "render_comparison", "render_run"]
