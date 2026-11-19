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


def run(client: TestClient, **body: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    messages = sse(stream(client, judge=True, **body).text)
    kind, result = messages[-1]
    assert kind == "result", result
    return [data for kind, data in messages if kind == "trace"], result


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


def test_missing_team_guide_is_rejected_before_streaming(
    client: TestClient, agent_answers: FakeLLM, tmp_path: Path
) -> None:
    from app.api.dependencies import get_settings

    settings = app.dependency_overrides[get_settings]()
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(
        update={
            "judge_guides_dir": str(tmp_path / "no-guides"),
            "llm_provider": "openrouter",
            "openrouter_api_key": SecretStr("x"),
        }
    )
    response = stream(client, judge=True)
    assert response.status_code == 422
    assert "no judge guide" in response.json()["detail"]
