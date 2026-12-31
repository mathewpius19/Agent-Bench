"""Tests for the eval pipeline: dataset -> plan -> subject -> run -> metrics -> report.

A fake agent stands in for the model, so these run offline in milliseconds.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.api.schemas import Citation, TaskResponse, Usage, Verification
from app.core.config import Settings
from app.evaluation.dataset import DatasetError, load_dataset, plan_cases
from app.evaluation.local_agent import BaselineAgent
from app.evaluation.metrics import compute, run_passed
from app.evaluation.packs import parse_pack
from app.evaluation.reporting import render_comparison, render_run
from app.evaluation.review import AgentRun
from app.evaluation.runner import RunConfig, load_results, run_suite
from app.evaluation.subject import build_subject
from app.telemetry.tracing import Tracer

PACK = parse_pack(
    json.dumps(
        {
            "pack_id": "test-pack",
            "version": 1,
            "description": "tests",
            "category_defaults": {
                "grounded-qa": [{"rule": "abstains", "expected": False}],
                "no-answer": [{"rule": "abstains", "expected": True}],
            },
            "scenarios": [
                {
                    "scenario_id": "payments-limit",
                    "example_questions": ["How many attempts?"],
                    "checks": [{"rule": "contains_fact", "any_of": ["two"]}],
                    "verified_by": "tester",
                    "verified_at": "2026-11-20",
                }
            ],
        }
    )
)
CHUNK_A = "doc-a:sha:chars-v1:600:100:0"
CHUNK_B = "doc-b:sha:chars-v1:600:100:0"
CHUNK_TEXTS = {
    CHUNK_A: "The payments service permits two total attempts. Limit is $5,000.00.",
    CHUNK_B: "Legacy runbook: four attempts.",
}


def write_cases(tmp_path: Path, *cases: dict[str, Any]) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return path


def task(
    answer: str | None = "Payments allows two attempts.",
    *,
    status: str = "completed",
    insufficient: bool | None = False,
    cited: tuple[str, ...] = (CHUNK_A,),
    cost: float | None = 0.0001,
    latency: float = 1000.0,
) -> TaskResponse:
    sources = {CHUNK_A: "payments.md", CHUNK_B: "payments-legacy-runbook.md"}
    return TaskResponse(
        task_id="task_1",
        trace_id="trace_" + "a" * 32,
        status=status,  # type: ignore[arg-type]
        answer=answer,
        insufficient_evidence=insufficient,
        citations=[Citation(document_id="d", chunk_id=c, source=sources[c]) for c in cited],
        verification=Verification(passed=status == "completed"),
        usage=Usage(
            model="fake",
            input_tokens=100,
            output_tokens=10,
            estimated_cost_usd=cost,
            latency_ms=latency,
        ),
        prompt_version="answer-v1",
    )


def trace(chunk_ids: list[str], sources: list[str]) -> list[Any]:
    tracer = Tracer("task_1", "trace_" + "a" * 32)
    with tracer.span("retrieval_started", "retrieval_finished", top_k=5) as found:
        found["chunk_ids"] = chunk_ids
        found["sources"] = sources
    return tracer.events


# --- dataset and planning ------------------------------------------------------


def test_load_and_plan_combines_defaults_scenario_and_case_checks(tmp_path: Path) -> None:
    path = write_cases(
        tmp_path,
        {
            "case_id": "c-1",
            "category": "grounded-qa",
            "question": "How many attempts?",
            "scenario": "payments-limit",
            "checks": [{"rule": "cites_source", "source": "payments.md"}],
        },
    )
    dataset = load_dataset(path)
    [planned] = plan_cases(dataset, PACK)
    assert [c["rule"] for c in planned.checks] == ["abstains", "contains_fact", "cites_source"]
    assert len(dataset.sha256) == 64


@pytest.mark.parametrize(
    "lines,message",
    [
        (['{"case_id": "a", "question": "q"', ""], "not valid JSON"),
        (['{"case_id": "a", "question": "q", "unknown": 1}'], "unknown"),
        (['{"case_id": "a", "question": "q", "checks": [{"rule": "nope"}]}'], "unknown rule"),
        (['{"case_id": "a", "question": "q"}', '{"case_id": "a", "question": "q"}'], "duplicate"),
        ([""], "no cases"),
    ],
)
def test_bad_datasets_fail_before_any_model_call(
    tmp_path: Path, lines: list[str], message: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(DatasetError, match=message):
        load_dataset(path)


def test_unknown_scenario_and_empty_check_list_are_rejected(tmp_path: Path) -> None:
    bad_scenario = write_cases(tmp_path, {"case_id": "a", "question": "q", "scenario": "nope"})
    with pytest.raises(DatasetError, match="unknown scenario"):
        plan_cases(load_dataset(bad_scenario), PACK)
    no_checks = write_cases(tmp_path, {"case_id": "a", "question": "q", "category": "other"})
    with pytest.raises(DatasetError, match="no checks"):
        plan_cases(load_dataset(no_checks), PACK)


# --- subject -------------------------------------------------------------------


def test_subject_takes_ranked_sources_and_evidence_text_from_the_trace() -> None:
    events = trace([CHUNK_A, CHUNK_B], ["payments.md", "payments-legacy-runbook.md"])
    subject = build_subject(task(), events, CHUNK_TEXTS)
    assert subject.retrieved_sources == ("payments.md", "payments-legacy-runbook.md")
    assert subject.cited_sources == ("payments.md",)
    assert subject.evidence_texts == (CHUNK_TEXTS[CHUNK_A], CHUNK_TEXTS[CHUNK_B])
    assert subject.latency_ms == 1000.0


def test_cited_evidence_mode_keeps_only_cited_chunks() -> None:
    events = trace([CHUNK_A, CHUNK_B], ["payments.md", "payments-legacy-runbook.md"])
    subject = build_subject(task(), events, CHUNK_TEXTS, evidence="cited")
    assert subject.evidence_texts == (CHUNK_TEXTS[CHUNK_A],)


def test_chunk_missing_from_the_index_is_left_out() -> None:
    subject = build_subject(task(), trace(["gone:0"], ["old.md"]), CHUNK_TEXTS)
    assert subject.evidence_texts == ()
    assert subject.retrieved_sources == ("old.md",)


# --- run_suite -----------------------------------------------------------------


class FakeAgent:
    """Answers from a script: question -> TaskResponse (or an exception to raise)."""

    description = {"name": "fake", "model": "fake", "prompt_version": "answer-v1"}

    def __init__(self, script: dict[str, Any]) -> None:
        self.script = script
        self.calls = 0

    async def run(self, question: str, corpus: str, fixture: str = "baseline") -> AgentRun:
        self.calls += 1
        response = self.script[question]
        if isinstance(response, Exception):
            raise response
        return AgentRun(response, trace([CHUNK_A], ["payments.md"]))


async def run_cases(
    tmp_path: Path, script: dict[str, Any], *cases: dict[str, Any], repeats: int = 1
):
    dataset = load_dataset(write_cases(tmp_path, *cases))
    config = RunConfig(
        corpus="c",
        corpus_generation="g" * 32,
        chunk_texts=CHUNK_TEXTS,
        pack_ref="test-pack@1#abc",
        repeats=repeats,
    )
    agent = FakeAgent(script)
    output = await run_suite(plan_cases(dataset, PACK), dataset, agent, config, tmp_path / "out")
    return output, agent, *load_results(output.directory)


async def test_run_writes_one_record_per_case_and_repeat(tmp_path: Path) -> None:
    output, agent, manifest, records = await run_cases(
        tmp_path,
        {"q1": task(), "q2": task("Not established.", insufficient=True, cited=())},
        {"case_id": "a", "category": "grounded-qa", "question": "q1"},
        {"case_id": "b", "category": "no-answer", "question": "q2"},
        repeats=3,
    )
    assert agent.calls == 6 and output.records == 6
    assert [(r["case_id"], r["repeat"]) for r in records] == [
        ("a", 1),
        ("a", 2),
        ("a", 3),
        ("b", 1),
        ("b", 2),
        ("b", 3),
    ]
    assert all(run_passed(r) for r in records)
    assert records[0]["checks"][0]["params"] == {"expected": False}
    assert manifest["rulepack"] == "test-pack@1#abc"
    assert manifest["dataset"]["cases"] == 2 and manifest["repeats"] == 3
    assert "commit" in manifest["git"]


async def test_one_crashing_case_does_not_stop_the_run(tmp_path: Path) -> None:
    output, _, _, records = await run_cases(
        tmp_path,
        {"q1": RuntimeError("provider down"), "q2": task()},
        {"case_id": "a", "category": "grounded-qa", "question": "q1"},
        {"case_id": "b", "category": "grounded-qa", "question": "q2"},
    )
    assert output.runner_errors == 1
    assert records[0]["status"] == "runner_error" and "provider down" in records[0]["error"]
    assert run_passed(records[1])


# --- metrics -------------------------------------------------------------------


def record(case: str, *checks: tuple[str, str, bool], **fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "case_id": case,
        "case_index": 0,
        "repeat": 1,
        "category": "grounded-qa",
        "status": "completed",
        "insufficient_evidence": False,
        "latency_ms": 1000.0,
        "cost_usd": 0.001,
        "input_tokens": 100,
        "output_tokens": 10,
        "question": "q",
        "checks": [
            {"rule": r, "severity": s, "passed": p, "reason": "", "params": {}}
            for r, s, p in checks
        ],
    }
    base.update(fields)
    return base


def test_pass_policy_ignores_minor_failures() -> None:
    assert run_passed(record("a", ("max_latency_ms", "minor", False)))
    assert not run_passed(record("a", ("cites_source", "major", False)))
    assert not run_passed(record("a", status="runner_error"))


def test_pass_at_1_versus_pass_all_k() -> None:
    records = [
        record("a", ("status", "critical", True), repeat=1),
        record("a", ("status", "critical", False), repeat=2),
        record("b", ("status", "critical", True), repeat=1),
        record("b", ("status", "critical", True), repeat=2),
    ]
    m = compute(records)
    assert m.pass_rate == 0.75
    assert m.pass_at_1 == 0.75
    assert m.pass_all_k == 0.5  # case "a" was right once and wrong once


def test_confidently_wrong_counts_supported_answers_with_critical_failures() -> None:
    records = [
        record("a", ("numbers_traceable", "critical", False)),  # claimed answer, invented number
        record("b", ("numbers_traceable", "critical", False), status="needs_review"),  # withheld
        record("c", ("numbers_traceable", "critical", False), insufficient_evidence=True),
        record("d", ("numbers_traceable", "critical", True)),
    ]
    m = compute(records)
    assert m.critical_rate == 0.75
    assert m.confidently_wrong == 0.25
    assert m.needs_review_rate == 0.25


def test_abstention_metrics_use_the_check_parameters() -> None:
    def abstain(case: str, expected: bool, flagged: bool) -> dict[str, Any]:
        r = record(case, insufficient_evidence=flagged)
        r["checks"] = [
            {
                "rule": "abstains",
                "severity": "critical",
                "passed": expected == flagged,
                "reason": "",
                "params": {"expected": expected},
            }
        ]
        return r

    m = compute(
        [
            abstain("a", True, True),
            abstain("b", True, False),  # should abstain: 1 of 2
            abstain("c", False, False),
            abstain("d", False, True),  # should answer: 1 of 2 over-abstained
        ]
    )
    assert m.abstain_recall == 0.5
    assert m.over_abstain_rate == 0.5


def test_unreported_cost_makes_the_total_unknown() -> None:
    m = compute([record("a"), record("b", cost_usd=None)])
    assert m.total_cost_usd is None
    assert compute([record("a"), record("b")]).total_cost_usd == 0.002


def test_failures_are_grouped_by_rule_and_category() -> None:
    m = compute(
        [
            record("a", ("cites_source", "major", False), category="conflict"),
            record("b", ("cites_source", "major", False), ("status", "critical", False)),
        ]
    )
    assert m.failures_by_rule == {"cites_source": {"major": 2}, "status": {"critical": 1}}
    assert m.by_category["conflict"]["pass_rate"] == 0.0


# --- reporting -----------------------------------------------------------------


async def test_report_and_comparison_render(tmp_path: Path) -> None:
    _, _, manifest, records = await run_cases(
        tmp_path,
        {"q1": task(), "q2": task("Payments allows four attempts.")},
        {"case_id": "a", "category": "grounded-qa", "question": "q1", "scenario": "payments-limit"},
        {"case_id": "b", "category": "grounded-qa", "question": "q2", "scenario": "payments-limit"},
    )
    report = render_run(manifest, records)
    assert "## Headline" in report and "test-pack@1#abc" in report
    assert "### b (repeat 1)" in report and "contains_fact" in report
    assert "### a (repeat 1)" not in report

    comparison = render_comparison((manifest, records), (manifest, records))
    assert "No case changed outcome." in comparison
    assert "Datasets differ" not in comparison


def test_reports_name_the_retrieval_mode_and_reranker(tmp_path: Path) -> None:
    def run(**settings: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        agent = BaselineAgent(Settings(llm_provider="ollama", llm_model="m", **settings))
        manifest = {
            "run_id": "eval_x",
            "agent": agent.description,
            "dataset": {"path": "d", "sha256": "0" * 64},
            "corpus": {"name": "c", "generation": "g"},
        }
        return manifest, [record("a", ("status", "critical", True))]

    a = run(retrieval_mode="vector", rerank=False, _env_file=None)
    b = run(retrieval_mode="hybrid", rerank=True, _env_file=None)
    assert "vector retrieval · reranker off |" in render_run(*a)
    assert "hybrid retrieval · reranker on |" in render_run(*b)
    comparison = render_comparison(a, b)
    assert "- **A:** baseline · m · vector retrieval · reranker off" in comparison
    assert "- **B:** baseline · m · hybrid retrieval · reranker on" in comparison
