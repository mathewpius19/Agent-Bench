"""AI-written tests for the LLM judge. A fake model returns canned verdicts, offline."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.dataset import load_dataset, plan_cases
from app.evaluation.judges import (
    GROUNDED_SYSTEM,
    REFERENCE_SYSTEM,
    Guide,
    GuideError,
    Judge,
    format_evidence,
    load_guide,
)
from app.evaluation.metrics import compute, judge_passed, rules_passed, run_passed
from app.evaluation.reporting import render_comparison, render_run
from app.evaluation.review import AgentRun, with_feedback
from app.evaluation.rules import EvalSubject
from app.evaluation.runner import RunConfig, load_results, run_suite
from app.llm.client import LLMError, LLMResponse
from tests.unit.test_eval_pipeline import CHUNK_A, CHUNK_TEXTS, PACK, task, trace, write_cases

ROOT = Path(__file__).parents[2]
GUIDE = Guide("team-a", "judge_guides/team-a/team.md", "# Guide\n- Name the limit.", "ab" * 32)


def claims(*verdicts: str) -> str:
    return json.dumps(
        {
            "claims": [
                {"claim": f"claim {i}", "verdict": v, "evidence": ""}
                for i, v in enumerate(verdicts)
            ]
        }
    )


def review(*results: str, answers: bool = True, remarks: str = "") -> str:
    return json.dumps(
        {
            "reasoning": "needs the limit",
            "answers_question": answers,
            "expectations": [
                {"expectation": f"expectation {i}", "result": r, "note": "quoted"}
                for i, r in enumerate(results)
            ],
            "remarks": remarks,
        }
    )


class FakeJudgeLLM:
    """Replies by prompt: the groundedness system prompt, or anything else (review).
    A list of review replies is consumed in order, one per review call."""

    def __init__(
        self,
        grounded: str | Exception,
        reviews: str | Exception | list[str],
        reference: str = '{"reasoning": "same points", "match": "matches"}',
    ) -> None:
        self.grounded = grounded
        self.reference = reference
        self.reviews = reviews if isinstance(reviews, list) else [reviews]
        self.calls: list[list[dict[str, str]]] = []

    @property
    def model(self) -> str:
        return "judge/fake"

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        assert response_schema is not None
        self.calls.append(messages)
        reply: str | Exception
        if messages[0]["content"] == GROUNDED_SYSTEM:
            reply = self.grounded
        elif messages[0]["content"] == REFERENCE_SYSTEM:
            reply = self.reference
        else:
            reply = self.reviews.pop(0) if len(self.reviews) > 1 else self.reviews[0]
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, "judge/fake", 50, 10, 5.0, "stop", cost_usd=0.0001)


SUBJECT = EvalSubject(
    status="completed",
    answer="Payments allows two attempts.",
    insufficient_evidence=False,
    cited_sources=("payments.md",),
    evidence_texts=("The payments service permits two total attempts.",),
    tool_outputs=({"status": "reconciled"},),
    question="How many attempts?",
)


async def judge_with(
    grounded: str | Exception,
    reviewed: str | Exception,
    reference: str | None = None,
    match: str = "matches",
) -> tuple[FakeJudgeLLM, Any]:
    llm = FakeJudgeLLM(grounded, reviewed, json.dumps({"reasoning": "points", "match": match}))
    return llm, await Judge(llm, {"team-a": GUIDE}).judge(SUBJECT, "team-a", reference)


def rules(judgment: Any) -> dict[str, bool]:
    return {c["rule"]: c["passed"] for c in judgment.checks()}


async def test_good_answer_passes_every_judge_check() -> None:
    _, judgment = await judge_with(claims("supported", "supported"), review("met", "met"))
    assert judgment.groundedness == 1.0
    assert rules(judgment) == {"judge_grounded": True, "judge_relevant": True, "judge_guide": True}
    assert judgment.passed is True
    assert judgment.guide == "team-a@" + "ab" * 6
    assert judgment.input_tokens == 100 and judgment.cost_usd == pytest.approx(0.0002)


async def test_team_guide_is_the_review_instructions_and_grounding_stays_generic() -> None:
    llm, _ = await judge_with(claims("supported"), review("met"), reference="SECRET-REF")
    by_prompt = {m[0]["content"]: m for m in llm.calls}
    grounded = by_prompt.pop(GROUNDED_SYSTEM)
    compared = by_prompt.pop(REFERENCE_SYSTEM)
    (reviewed,) = by_prompt.values()
    assert "<team_guide>\n# Guide\n- Name the limit.\n</team_guide>" in reviewed[0]["content"]
    assert "Name the limit" not in grounded[0]["content"] + grounded[1]["content"]
    # Only the reference call sees the reference: review remarks cannot leak it.
    assert "SECRET-REF" in compared[1]["content"]
    assert "SECRET-REF" not in reviewed[0]["content"] + reviewed[1]["content"]
    assert "SECRET-REF" not in grounded[1]["content"]
    assert "[E1] The payments service" in grounded[1]["content"]
    assert '[T1] {"status": "reconciled"}' in grounded[1]["content"]
    assert "<sources_cited>payments.md</sources_cited>" in reviewed[1]["content"]


async def test_one_contradicted_claim_fails_groundedness_even_above_threshold() -> None:
    _, judgment = await judge_with(claims(*["supported"] * 9, "contradicted"), review("met"))
    assert judgment.groundedness == 0.9
    assert rules(judgment)["judge_grounded"] is False
    assert "contradicted: claim 9" in judgment.checks()[0]["reason"]


async def test_too_many_unsupported_claims_fail_groundedness() -> None:
    _, judgment = await judge_with(claims("supported", "unsupported"), review("met"))
    assert judgment.groundedness == 0.5
    assert rules(judgment)["judge_grounded"] is False


async def test_statements_about_the_assistant_are_not_scored_against_the_evidence() -> None:
    _, judgment = await judge_with(
        claims("about_assistant", "supported", "about_assistant"), review("met")
    )
    assert judgment.groundedness == 1.0
    assert judgment.checks()[0]["reason"] == "1/1 claims supported"
    assert judgment.feedback() == ""
    _, intro_only = await judge_with(claims("about_assistant"), review("met"))
    assert intro_only.groundedness is None
    assert rules(intro_only)["judge_grounded"] is True


async def test_unmet_guide_expectation_fails_and_feeds_back() -> None:
    _, judgment = await judge_with(
        claims("supported", "unsupported"), review("met", "not_met", remarks="Cite the policy.")
    )
    assert rules(judgment)["judge_guide"] is False
    assert judgment.passed is False
    assert judgment.feedback() == "Cite the policy."


async def test_without_remarks_feedback_lists_the_problems_capped() -> None:
    _, judgment = await judge_with(claims("unsupported"), review("not_met"))
    feedback = judgment.feedback()
    assert "Not backed by the evidence (unsupported): claim 0" in feedback
    assert "Not met: expectation 0" in feedback
    _, long = await judge_with(claims("supported"), review("not_met", remarks="x" * 2000))
    assert len(long.feedback()) == 500


async def test_off_topic_answer_fails_relevance() -> None:
    _, judgment = await judge_with(claims("supported"), review("met", answers=False))
    assert rules(judgment)["judge_relevant"] is False
    assert "does not address the question" in judgment.feedback()


@pytest.mark.parametrize(("match", "passed"), [("matches", True), ("partial", False)])
async def test_reference_is_graded_only_when_the_case_has_one(match: str, passed: bool) -> None:
    _, judgment = await judge_with(claims("supported"), review("met"), "Two.", match)
    assert rules(judgment)["judge_reference"] is passed
    llm, without = await judge_with(claims("supported"), review("met"), None, match)
    assert "judge_reference" not in rules(without)
    assert len(llm.calls) == 2


async def test_judge_failure_adds_no_check_and_is_recorded() -> None:
    _, judgment = await judge_with(LLMError("OpenRouter returned HTTP 429"), "not json")
    assert judgment.checks() == [] and judgment.passed is None
    assert len(judgment.errors) == 2 and "HTTP 429" in judgment.errors[0]


async def test_fenced_json_reply_is_accepted() -> None:
    _, judgment = await judge_with("```json\n" + claims("supported") + "\n```", review("met"))
    assert judgment.groundedness == 1.0


async def test_no_answer_is_skipped_without_model_calls() -> None:
    llm = FakeJudgeLLM(claims(), review())
    empty = EvalSubject(status="failed", answer=None, insufficient_evidence=None)
    judgment = await Judge(llm, {"team-a": GUIDE}).judge(empty, "team-a")
    assert judgment.skipped and judgment.checks() == [] and llm.calls == []


async def test_unknown_team_is_an_error() -> None:
    with pytest.raises(GuideError):
        await Judge(FakeJudgeLLM("", ""), {"team-a": GUIDE}).judge(SUBJECT, "team-b")


def test_evidence_is_capped() -> None:
    text = format_evidence(("x" * 500,), (), limit=100)
    assert len(text) < 140 and text.endswith("[evidence truncated]")
    assert format_evidence((), (), 100) == "(no evidence)"


def test_judge_settings_are_validated() -> None:
    with pytest.raises(ValueError):
        Judge(FakeJudgeLLM("", ""), {"team-a": GUIDE}, min_groundedness=1.5)
    with pytest.raises(ValueError):
        Judge(FakeJudgeLLM("", ""), {})


def test_load_guide(tmp_path: Path) -> None:
    (tmp_path / "team-a").mkdir()
    (tmp_path / "team-a" / "team.md").write_text("# Guide\n", encoding="utf-8")
    guide = load_guide(tmp_path, "team-a")
    assert guide.text == "# Guide" and len(guide.sha256) == 64
    with pytest.raises(GuideError, match="create"):
        load_guide(tmp_path, "team-b")


@pytest.mark.parametrize("team", ["accounting-close", "engineering-docs"])
def test_every_corpus_has_a_team_guide(team: str) -> None:
    assert "## Lessons (approved)" in load_guide(ROOT / "judge_guides", team).text


class RecordingAgent:
    description = {"name": "fake", "model": "agent/fake", "prompt_version": "answer-v1"}

    def __init__(self) -> None:
        self.questions: list[str] = []

    async def run(self, question: str, corpus: str, fixture: str = "baseline") -> AgentRun:
        self.questions.append(question)
        return AgentRun(task(), trace([CHUNK_A], ["payments.md"]))


CONFIG = RunConfig(corpus="team-a", corpus_generation="g", chunk_texts=CHUNK_TEXTS, pack_ref="p@1")


async def run_one(
    tmp_path: Path, judge: Judge, retry: bool = True, repeats: int = 1
) -> tuple[Any, Any, Any]:
    dataset = load_dataset(
        write_cases(
            tmp_path,
            {
                "case_id": "c1",
                "category": "grounded-qa",
                "question": "How many attempts?",
                "checks": [{"rule": "contains_fact", "any_of": ["two"]}],
            },
        )
    )
    agent = RecordingAgent()
    config = RunConfig(**{**CONFIG.__dict__, "judge_retry": retry, "repeats": repeats})
    output = await run_suite(
        plan_cases(dataset, PACK), dataset, agent, config, tmp_path / "out", judge=judge
    )
    manifest, records = load_results(output.directory)
    return agent, manifest, records


async def test_rejected_answer_is_retried_with_remarks_then_held_for_review(tmp_path: Path) -> None:
    llm = FakeJudgeLLM(claims("supported"), review("not_met", remarks="Name the service."))
    agent, manifest, records = await run_one(tmp_path, Judge(llm, {"team-a": GUIDE}))
    record = records[0]

    assert len(agent.questions) == 2
    assert agent.questions[0] == "How many attempts?"
    assert agent.questions[1].startswith("How many attempts?\n\nA reviewer rejected")
    assert "Name the service." in agent.questions[1]

    assert record["agent_status"] == "completed"
    assert record["status"] == "needs_review"
    assert [a["judge_passed"] for a in record["attempts"]] == [False, False]
    assert record["cost_usd"] == pytest.approx(0.0002)  # both agent attempts
    assert rules_passed(record) and judge_passed(record) is False and not run_passed(record)
    assert manifest["judge"]["guides"]["team-a"]["sha256"] == "ab" * 32
    assert manifest["judge_retry"] is True

    metrics = compute(records)
    assert metrics.held_back == 1.0 and metrics.retried == 1.0 and metrics.fixed_on_retry == 0.0
    assert metrics.judge_overturned == 1.0 and metrics.guide_pass_rate == 0.0
    assert metrics.judge_cost_usd == pytest.approx(0.0004)  # two judgments, two calls each

    report = render_run(manifest, records)
    assert "## LLM judge" in report
    assert "`c1` (repeat 1): rules pass, judge fails" in report
    assert "**Judge remarks sent with the retry:** Name the service." in report
    plain = {**manifest, "judge": None}
    assert "Judge settings differ" in render_comparison((plain, records), (manifest, records))


async def test_answer_fixed_on_retry_is_returned(tmp_path: Path) -> None:
    llm = FakeJudgeLLM(claims("supported"), [review("not_met", remarks="Fix it."), review("met")])
    _, _, records = await run_one(tmp_path, Judge(llm, {"team-a": GUIDE}))
    record = records[0]
    assert record["status"] == "completed" and run_passed(record)
    assert compute(records).fixed_on_retry == 1.0


async def test_no_retry_when_disabled(tmp_path: Path) -> None:
    llm = FakeJudgeLLM(claims("supported"), review("not_met"))
    agent, _, records = await run_one(tmp_path, Judge(llm, {"team-a": GUIDE}), retry=False)
    assert len(agent.questions) == 1 and records[0]["status"] == "needs_review"


async def test_without_a_judge_nothing_changes(tmp_path: Path) -> None:
    dataset = load_dataset(
        write_cases(tmp_path, {"case_id": "c1", "category": "grounded-qa", "question": "Q?"})
    )
    output = await run_suite(
        plan_cases(dataset, PACK), dataset, RecordingAgent(), CONFIG, tmp_path / "out"
    )
    manifest, records = load_results(output.directory)
    assert manifest["judge"] is None and "judge" not in records[0]
    assert compute(records).judged_runs == 0
    assert "## LLM judge" not in render_run(manifest, records)


async def test_judge_consistency_flags_a_verdict_that_flips_between_repeats(
    tmp_path: Path,
) -> None:
    llm = FakeJudgeLLM(claims("supported"), [review("not_met"), review("met")])
    _, manifest, records = await run_one(
        tmp_path, Judge(llm, {"team-a": GUIDE}), retry=False, repeats=2
    )
    assert sorted(r["attempts"][0]["unmet"] for r in records) == [[], ["expectation 0"]]
    assert compute(records).judge_consistency == 0.0
    report = render_run(manifest, records)
    assert "### Judge consistency across repeats" in report
    assert "| `c1` |" in report and "expectation 0" in report


async def test_judge_consistency_is_full_when_verdicts_agree(tmp_path: Path) -> None:
    llm = FakeJudgeLLM(claims("supported"), review("met"))
    _, manifest, records = await run_one(tmp_path, Judge(llm, {"team-a": GUIDE}), repeats=3)
    assert compute(records).judge_consistency == 1.0
    assert "Every case got the same verdict in every repeat." in render_run(manifest, records)
    # One repeat measures nothing.
    (tmp_path / "one").mkdir()
    _, _, single = await run_one(tmp_path / "one", Judge(llm, {"team-a": GUIDE}))
    assert compute(single).judge_consistency is None


def test_retry_prompt_carries_the_rejected_answer_so_correct_figures_are_kept() -> None:
    prompt = with_feedback(
        "Is account 1010 reconciled for October 2026?",
        "Reconciled. The bank balance was $1,202,167.18.",
        "Add the GL balance as its own figure.",
    )
    assert prompt.startswith("Is account 1010 reconciled for October 2026?")
    assert "The bank balance was $1,202,167.18." in prompt
    assert "Add the GL balance as its own figure." in prompt
    assert "Keep every correct statement and figure" in prompt


def test_retry_prompt_without_an_answer_still_carries_the_remarks() -> None:
    prompt = with_feedback("When is the period locked?", None, "Cite the close calendar.")
    assert "The previous answer was" not in prompt
    assert "Cite the close calendar." in prompt
