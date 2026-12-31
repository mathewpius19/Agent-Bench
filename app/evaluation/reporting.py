"""Render a run (or a comparison of two runs) as Markdown."""

from typing import Any

from app.evaluation.metrics import (
    Metrics,
    compute,
    failed_runs,
    first_verdicts,
    judge_passed,
    rules_passed,
    run_passed,
)

HEADLINE = [
    ("pass_rate", "Pass rate (runs)", "higher"),
    ("pass_all_k", "pass^k (every repeat passed)", "higher"),
    ("critical_rate", "Critical failure rate", "lower"),
    ("confidently_wrong", "Confidently wrong (false clean)", "lower"),
    ("abstain_recall", "Abstained when it should", "higher"),
    ("over_abstain_rate", "Abstained when it should not", "lower"),
    ("needs_review_rate", "Withheld by validator", "lower"),
    ("groundedness", "Groundedness (judge: claims supported)", "higher"),
    ("guide_pass_rate", "Meets the team guide (judge)", "higher"),
    ("held_back", "Held back by the judge (needs review)", "lower"),
    ("judge_consistency", "Judge gives the same verdict every repeat", "higher"),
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
        f"prompt {agent.get('prompt_version')} · "
        f"{agent.get('retrieval_mode', 'vector')} retrieval"
        f" · reranker {'on' if agent.get('rerank') else 'off'} |",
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
    lines += _judge_section(manifest, records, m)
    lines += _conversations(records)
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
        attempts = r.get("attempts") or []
        if len(attempts) > 1:
            lines += [
                f"**First answer (rejected):** {attempts[0].get('answer') or '(none)'}",
                "",
                f"**Judge remarks sent with the retry:** {attempts[0].get('remarks') or '(none)'}",
                "",
            ]
        for c in r["failed_checks"]:
            lines.append(f"- **{c['severity']}** `{c['rule']}`: {c['reason']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _judge_section(
    manifest: dict[str, Any], records: list[dict[str, Any]], m: Metrics
) -> list[str]:
    judge = manifest.get("judge")
    if not judge:
        return []
    guides = ", ".join(
        f"`{team}@{info['sha256'][:12]}`" for team, info in (judge.get("guides") or {}).items()
    )
    retry = (
        "A rejected answer is retried once with the judge's remarks; "
        if manifest.get("judge_retry")
        else "Retry was off for this run; "
    )
    lines = [
        "",
        "## LLM judge",
        "",
        f"Judge `{judge.get('model')}` · prompt `{judge.get('prompt_version')}` · "
        f"groundedness threshold {judge.get('min_groundedness')} · team guides {guides}.",
        "",
        f"{retry}an answer the judge still rejects is held as needs_review, never "
        "returned as correct. Judge checks (`judge_*`) count toward the pass rate.",
        "",
        "| Judged runs | Groundedness | Meets team guide | Retried | Fixed on retry | "
        "Held back | Judge errors | Judge cost |",
        "|---|---|---|---|---|---|---|---|",
        f"| {m.judged_runs} | {_pct(m.groundedness)} | {_pct(m.guide_pass_rate)} | "
        f"{_pct(m.retried)} | {_pct(m.fixed_on_retry)} | {_pct(m.held_back)} | "
        f"{m.judge_errors} | {_usd(m.judge_cost_usd)} |",
        "",
        "### Judge vs rules",
        "",
        f"Rules pass but judge fails: {_pct(m.judge_overturned)} · "
        f"rules fail but judge passes: {_pct(m.judge_rescued)}. "
        "Review each one by hand: a judge mistake becomes a lesson in the team guide, "
        "a rule mistake becomes a rule fix.",
        "",
    ]
    rows = []
    for r in records:
        verdict = judge_passed(r)
        if verdict is None or verdict == rules_passed(r):
            continue
        side = "rules pass, judge fails" if verdict is False else "rules fail, judge passes"
        rows.append(f"- `{r['case_id']}` (repeat {r['repeat']}): {side}")
    rows += [
        f"- `{r['case_id']}` (repeat {r['repeat']}): judge error: {r['judge']['errors'][0]}"
        for r in records
        if (r.get("judge") or {}).get("errors")
    ]
    return lines + (rows or ["None."]) + _consistency(records, m)


def _consistency(records: list[dict[str, Any]], m: Metrics) -> list[str]:
    """Cases where the judge's verdict on the first answer changed between repeats."""
    verdicts = first_verdicts(records)
    if not verdicts:
        return []
    lines = [
        "",
        "### Judge consistency across repeats",
        "",
        f"Same verdict on the first answer in every repeat: {_pct(m.judge_consistency)} "
        f"of {len(verdicts)} cases. The judge model is sampled, so a borderline "
        "expectation can flip. The unmet expectations below show which guide line to "
        "clarify with a lesson.",
        "",
    ]
    flaky = {case: v for case, v in verdicts.items() if len(set(v)) > 1}
    if not flaky:
        return [*lines, "Every case got the same verdict in every repeat."]
    lines += ["| Case | Verdict by repeat | Unmet when rejected |", "|---|---|---|"]
    for case, v in flaky.items():
        unmet = sorted(
            {
                e
                for r in records
                if r["case_id"] == case and r.get("attempts")
                for e in r["attempts"][0].get("unmet") or []
            }
        )
        marks = " ".join("pass" if ok else "FAIL" for ok in v)
        cell = "<br>".join(e.replace("|", "/") for e in unmet) or "(see remarks)"
        lines.append(f"| `{case}` | {marks} | {cell} |")
    return lines


def _conversations(records: list[dict[str, Any]]) -> list[str]:
    """Turns of each conversation, how each follow-up was understood, pass by repeat."""
    turns = [r for r in records if r.get("conversation")]
    if not turns:
        return []
    rewrites = [c["passed"] for r in turns for c in r["checks"] if c["rule"] == "understood_as"]
    # Grouped by case, in dataset order: after a reset, turn numbers start again at 1.
    chats: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for r in turns:
        chats.setdefault(r["conversation"], {}).setdefault(r["case_index"], []).append(r)
    whole = [
        all(run_passed(r) for runs in by_turn.values() for r in runs) for by_turn in chats.values()
    ]
    lines = [
        "",
        "## Conversations",
        "",
        "Each follow-up is rewritten with the earlier turns (accepted or held) and runs on",
        "that question. `understood_as` checks the rewrite; the other checks the answer.",
        "",
        "Follow-ups understood correctly: "
        f"{_pct(sum(rewrites) / len(rewrites) if rewrites else None)}"
        f" of {len(rewrites)} · conversations passing every turn in every repeat: "
        f"{sum(whole)} of {len(whole)}",
        "",
        "| Conversation | Turn | Asked | Understood as (repeat 1) | Pass by repeat |",
        "|---|---|---|---|---|",
    ]
    for name, by_turn in chats.items():
        for _, runs in sorted(by_turn.items()):
            runs = sorted(runs, key=lambda r: r["repeat"])
            first = runs[0]
            understood = first.get("standalone_question") or "(as asked)"
            if first.get("cleared"):
                understood = f"(cleared) {understood}"
            verdicts = " ".join("pass" if run_passed(r) else "FAIL" for r in runs)
            lines.append(
                f"| `{name}` | {first['turn']} | {first['question']} | {understood} | {verdicts} |"
            )
    return lines


def render_comparison(
    left: tuple[dict[str, Any], list[dict[str, Any]]],
    right: tuple[dict[str, Any], list[dict[str, Any]]],
) -> str:
    (lm, lr), (rm, rr) = left, right
    a, b = compute(lr), compute(rr)

    def name(manifest: dict[str, Any]) -> str:
        agent = manifest.get("agent", {})
        # Runs that did not record these settings were all vector with no reranker.
        mode = agent.get("retrieval_mode", "vector")
        rerank = "on" if agent.get("rerank") else "off"
        return f"{agent.get('name')} · {agent.get('model')} · {mode} retrieval · reranker {rerank}"

    warnings = []
    if lm["dataset"]["sha256"] != rm["dataset"]["sha256"]:
        warnings.append("Datasets differ: the comparison is not like for like.")
    if lm.get("rulepack") != rm.get("rulepack"):
        warnings.append("Rule packs differ: the same answer may be judged differently.")
    if lm["corpus"] != rm["corpus"]:
        warnings.append("Corpus generations differ.")
    if lm.get("judge") != rm.get("judge"):
        warnings.append("Judge settings differ: judge checks are not comparable.")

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
