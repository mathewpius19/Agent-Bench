"""The judge gate on live tasks (judge=true). AI-written. A fake judge model, offline."""

# The `client` and `ledger_db` fixtures are imported from test_ui_routes.
# ruff: noqa: F811

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.agents import baseline
from app.api.dependencies import get_judge_factory
from app.evaluation.judges import GROUNDED_SYSTEM, Judge
from app.main import app
from tests.api.test_tasks import HIT, FakeLLM, answer_citing, use
from tests.api.test_ui_routes import KEY, client, ledger_db, sse, stream  # noqa: F401
from tests.unit.test_judges import GUIDE, FakeJudgeLLM, claims, review

ACCEPT = review("met")
REJECT = review("not_met", remarks="Name the service the limit applies to.")


@pytest.fixture
def agent_answers(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    monkeypatch.setattr(baseline, "parse_grounded_answer", answer_citing("chunk-1"))
    return use([HIT], FakeLLM())


def use_judge(*reviews: str) -> FakeJudgeLLM:
    llm = FakeJudgeLLM(claims("supported"), list(reviews))

    def factory(team: str) -> Judge:
        return Judge(llm, {team: GUIDE})

    app.dependency_overrides[get_judge_factory] = lambda: factory
    return llm


def messages(client: TestClient, **body: Any) -> list[tuple[str, Any]]:
    out = sse(stream(client, judge=True, **body).text)
    assert out[-1][0] == "result", out[-1]
    return out


def run(client: TestClient, **body: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out = messages(client, **body)
    return [data for kind, data in out if kind == "trace"], out[-1][1]


def test_accepted_answer_is_returned_with_its_review(
    client: TestClient, agent_answers: FakeLLM
) -> None:
    judge_llm = use_judge(ACCEPT)
    events, result = run(client)

    assert result["status"] == "completed"
    review_ = result["review"]
    assert review_["passed"] is True and review_["held_for_review"] is False
    assert review_["guide"] == "engineering-docs@" + "ab" * 6
    assert review_["judge_model"] == "judge/fake"
    assert len(review_["attempts"]) == 1
    first = review_["attempts"][0]
    assert first["answer"] == "Three attempts." and first["feedback"] == ""
    assert {c["rule"] for c in first["checks"]} == {
        "judge_grounded",
        "judge_relevant",
        "judge_guide",
    }
    assert review_["judge_cost_usd"] == pytest.approx(0.0002)
    assert review_["total_cost_usd"] == pytest.approx(0.0003)

    # The judge checked the answer against exactly the passage the agent retrieved.
    grounded = next(m for m in judge_llm.calls if m[0]["content"] == GROUNDED_SYSTEM)
    assert "[E1] The inventory service permits three total attempts." in grounded[1]["content"]

    # The judge streams as part of the task, after the agent finishes.
    names = [e["event"] for e in events]
    assert (
        names.index("task_completed") < names.index("judge_started") < names.index("judge_finished")
    )
    judge_calls = [e for e in events if e["attributes"].get("node", "").startswith("judge:")]
    assert {e["attributes"]["node"] for e in judge_calls} == {"judge:grounded", "judge:review"}
    verdict = next(e for e in events if e["event"] == "judge_finished")
    assert verdict["attributes"]["outcome"] == "accepted"
    assert verdict["attributes"]["claims_supported"] == 1


def test_judge_span_is_saved_in_the_trace(client: TestClient, agent_answers: FakeLLM) -> None:
    use_judge(ACCEPT)
    _, result = run(client)
    saved = client.get(f"/v1/traces/{result['trace_id']}", headers=KEY).json()["events"]
    assert [e["event"] for e in saved][-1] == "judge_finished"
    row = next(
        r
        for r in client.get("/v1/traces", headers=KEY).json()
        if r["trace_id"] == result["trace_id"]
    )
    assert row["judge"] == "accepted"
    assert row["outcome"] == "completed"  # the task's own end event, not the judge span
    assert row["model_calls"] == 3  # agent answer + two judge calls


def test_rejected_answer_is_retried_with_remarks(
    client: TestClient, agent_answers: FakeLLM
) -> None:
    use_judge(REJECT, ACCEPT)
    events, result = run(client)

    assert result["status"] == "completed"
    attempts = result["review"]["attempts"]
    assert [a["passed"] for a in attempts] == [False, True]
    assert attempts[0]["feedback"] == "Name the service the limit applies to."
    assert attempts[1]["question"].startswith("How many retries?\n\nA reviewer rejected")
    assert "Name the service the limit applies to." in attempts[1]["question"]
    # Two agent runs, two traces, both streamed; the result is the second.
    traces = list(dict.fromkeys(e["trace_id"] for e in events))
    assert traces == [attempts[0]["trace_id"], attempts[1]["trace_id"]]
    assert result["trace_id"] == attempts[1]["trace_id"]
    assert agent_answers.calls and len(agent_answers.calls) == 2
    # Each attempt keeps its own sources, so a rejected one can be reviewed later.
    assert all(a["citations"] for a in attempts)
    assert attempts[1]["citations"] == result["citations"]


def test_each_review_streams_as_soon_as_the_judge_decides(
    client: TestClient, agent_answers: FakeLLM
) -> None:
    use_judge(REJECT, ACCEPT)
    out = messages(client)
    kinds = [k if k != "trace" else d["event"] for k, d in out]
    reviews = [d for k, d in out if k == "review"]
    assert [r["passed"] for r in reviews] == [False, True]
    assert reviews[0]["feedback"] == "Name the service the limit applies to."
    unmet = [e for e in reviews[0]["judgment"]["expectations"] if e["result"] == "not_met"]
    assert unmet, "the rejected review carries the unmet expectation"
    # Attempt 1's reasons arrive after its judge span and before attempt 2 starts.
    first_review = kinds.index("review")
    assert kinds.index("judge_finished") < first_review
    assert kinds.index("task_started", first_review) > first_review


def test_result_is_saved_under_every_attempt_trace(
    client: TestClient, agent_answers: FakeLLM
) -> None:
    use_judge(REJECT, ACCEPT)
    _, result = run(client)
    for attempt in result["review"]["attempts"]:
        saved = client.get(f"/v1/traces/{attempt['trace_id']}/result", headers=KEY)
        assert saved.status_code == 200
        body = saved.json()
        assert body["answer"] == result["answer"]
        assert [a["passed"] for a in body["review"]["attempts"]] == [False, True]
    # The trace itself still holds no content.
    events = client.get(f"/v1/traces/{result['trace_id']}", headers=KEY).json()["events"]
    assert "Name the service" not in str(events)
    assert client.get("/v1/traces/trace_" + "0" * 32 + "/result", headers=KEY).status_code == 404
    assert client.get("/v1/traces/../result", headers=KEY).status_code in (404, 422)


def test_answer_rejected_twice_is_held_for_review(
    client: TestClient, agent_answers: FakeLLM
) -> None:
    use_judge(REJECT)
    _, result = run(client)
    assert result["status"] == "needs_review"
    assert result["review"]["held_for_review"] is True
    assert [a["passed"] for a in result["review"]["attempts"]] == [False, False]


def test_blocking_endpoint_runs_the_same_gate(client: TestClient, agent_answers: FakeLLM) -> None:
    use_judge(REJECT)
    response = client.post("/v1/tasks", json={"question": "How many retries?", "judge": True})
    assert response.status_code == 200
    assert response.json()["status"] == "needs_review"


def test_without_judge_nothing_changes(client: TestClient, agent_answers: FakeLLM) -> None:
    judge_llm = use_judge(REJECT)
    messages = sse(stream(client).text)
    result = messages[-1][1]
    assert result["status"] == "completed" and result["review"] is None
    assert judge_llm.calls == []
    assert not any(d["event"].startswith("judge_") for k, d in messages if k == "trace")


def test_team_without_a_guide_gets_the_general_expectations(tmp_path: Path) -> None:
    from app.api.dependencies import build_judge, get_judge_factory
    from app.core.config import Settings
    from app.evaluation.judges import DEFAULT_GUIDE_TEXT, GuideError

    settings = Settings(
        judge_guides_dir=str(tmp_path / "no-guides"),
        llm_provider="openrouter",
        openrouter_api_key=SecretStr("x"),
        _env_file=None,
    )
    judge = get_judge_factory(settings)("new-team")
    assert judge.guides["new-team"].text == DEFAULT_GUIDE_TEXT
    assert judge.guides["new-team"].path.startswith("(no team guide")
    # Evals stay strict: a guide there is a deliberate, approved standard.
    with pytest.raises(GuideError):
        build_judge(settings, {"new-team"})
