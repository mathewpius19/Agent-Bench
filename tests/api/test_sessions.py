"""Conversations through the task API: rewrite, context, reset and the cap.
AI-written. Offline: fake model, fake retriever, baseline agent."""

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents import baseline
from app.agents.synthesizer import AnswerValidationError
from app.api.dependencies import get_settings
from app.core.config import Settings
from app.llm.client import LLMResponse
from app.llm.prompts import ANSWER_SYSTEM_PROMPT, REWRITE_SYSTEM_PROMPT
from app.main import app
from tests.api.test_tasks import HIT, FakeLLM, answer_citing, use
from tests.api.test_ui_routes import sse

KEY = {"X-Admin-Key": "k"}


class RewritingLLM(FakeLLM):
    """Answers rewrite calls with `rewrite`; every other call as FakeLLM does."""

    def __init__(self, rewrite: str) -> None:
        super().__init__()
        self.rewrite = rewrite

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
        if messages[0]["content"] == REWRITE_SYSTEM_PROMPT:
            self.calls.append(messages)
            text = json.dumps({"question": self.rewrite})
            return LLMResponse(text, "fake-model", 100, 10, 50.0, "stop", 0.00002)
        return await super().generate(messages, **kwargs)

    def payloads(self, system: str) -> list[dict[str, Any]]:
        return [json.loads(m[1]["content"]) for m in self.calls if m[0]["content"] == system]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    (tmp_path / "engineering-docs" / "docs").mkdir(parents=True)
    settings = Settings(
        corpora_dir=str(tmp_path),
        traces_dir=str(tmp_path / "traces"),
        admin_api_key="k",
        task_timeout_seconds=1,
        task_agent="baseline",
        session_max_questions=2,
        _env_file=None,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(baseline, "parse_grounded_answer", answer_citing("chunk-1"))


def ask(client: TestClient, question: str, session: str) -> Any:
    return client.post("/v1/tasks", json={"question": question, "session_id": session})


def stream(client: TestClient, question: str, session: str) -> Any:
    body = {"question": question, "session_id": session, "agent": "baseline"}
    return client.post("/v1/tasks/stream", json=body, headers=KEY)


def new_session() -> str:
    return uuid.uuid4().hex


PAYMENTS = "How many retries does the payments service allow?"
INVENTORY = "How many retries does the inventory service allow?"


def test_follow_up_is_rewritten_and_answered_with_the_conversation(
    client: TestClient, accepted: None, tmp_path: Path
) -> None:
    llm = use([HIT], RewritingLLM(INVENTORY))
    session = new_session()

    first = ask(client, PAYMENTS, session).json()
    second = ask(client, "And inventory?", session).json()

    # The first question has nothing to resolve: no rewrite call, no context.
    assert first["session"]["turn"] == 1
    assert first["session"]["standalone_question"] is None
    assert second["session"]["turn"] == 2
    assert second["session"]["standalone_question"] == INVENTORY
    assert second["session"]["rewrite_cost_usd"] == pytest.approx(0.00002)
    assert second["question"] == "And inventory?"  # what the user typed

    [rewrite] = llm.payloads(REWRITE_SYSTEM_PROMPT)
    earlier = [
        {
            "question_number": 1,
            "question": PAYMENTS,
            "status": "completed",
            "answer": "Three attempts.",
        }
    ]
    assert rewrite == {"conversation": earlier, "follow_up": "And inventory?"}
    # The answer ran on the rewrite and saw the conversation as context.
    first_answer, second_answer = llm.payloads(ANSWER_SYSTEM_PROMPT)
    assert first_answer["question"] == PAYMENTS and "conversation" not in first_answer
    assert second_answer["question"] == INVENTORY
    assert second_answer["conversation"] == earlier
    # The conversation is on disk, so a restart does not lose it.
    path = tmp_path / "sessions" / "engineering-docs" / f"{session}.json"
    assert [t["asked"] for t in json.loads(path.read_text())] == [PAYMENTS, INVENTORY]


def test_a_held_answer_is_carried_forward_with_its_status(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(raw: str, evidence_ids: set[str]) -> Any:
        raise AnswerValidationError("bad reply")

    monkeypatch.setattr(baseline, "parse_grounded_answer", reject)
    llm = use([HIT], RewritingLLM(INVENTORY))
    session = new_session()

    assert ask(client, PAYMENTS, session).json()["status"] == "needs_review"
    ask(client, "And inventory?", session)

    [rewrite] = llm.payloads(REWRITE_SYSTEM_PROMPT)
    assert rewrite["conversation"][0]["status"] == "needs_review"


def test_a_rewrite_that_adds_a_figure_is_not_used(client: TestClient, accepted: None) -> None:
    # "310" is in neither question nor the accepted answer ("Three attempts.").
    llm = use([HIT], RewritingLLM("Why is there a $310 difference in the payments service?"))
    session = new_session()

    ask(client, PAYMENTS, session)
    second = ask(client, "Why is that?", session).json()

    assert second["session"]["standalone_question"] is None
    assert llm.payloads(ANSWER_SYSTEM_PROMPT)[-1]["question"] == "Why is that?"


def test_a_conversation_stops_at_its_maximum_questions(client: TestClient, accepted: None) -> None:
    use([HIT], RewritingLLM(PAYMENTS))
    session = new_session()

    assert ask(client, PAYMENTS, session).status_code == 200
    assert ask(client, "And timeouts?", session).status_code == 200
    full = ask(client, "And backoff?", session)
    assert full.status_code == 409
    assert "start over" in full.json()["detail"]
    # The stream refuses before it starts, with the same error.
    assert stream(client, "And backoff?", session).status_code == 409


def test_start_over_clears_the_conversation(client: TestClient, accepted: None) -> None:
    llm = use([HIT], RewritingLLM(INVENTORY))
    session = new_session()
    ask(client, PAYMENTS, session)
    ask(client, "And inventory?", session)  # the conversation is now full

    # A reset is allowed even when full. On its own, it only clears.
    cleared = ask(client, "Start over", session)
    assert cleared.status_code == 200
    assert cleared.json() == {
        "cleared": True,
        "session_id": session,
        "detail": "Conversation cleared. Ask your next question.",
    }
    # With a question after it, that question is the first of a new conversation.
    fresh = ask(client, "forget that, how many retries does auth allow?", session).json()
    assert fresh["session"]["turn"] == 1
    assert fresh["session"]["cleared"] is True
    assert fresh["session"]["standalone_question"] is None
    last = llm.payloads(ANSWER_SYSTEM_PROMPT)[-1]
    assert last["question"] == "how many retries does auth allow?"
    assert "conversation" not in last


def test_start_over_in_the_stream_sends_one_cleared_event(
    client: TestClient, accepted: None
) -> None:
    use([HIT], RewritingLLM(PAYMENTS))
    session = new_session()
    ask(client, PAYMENTS, session)

    detail = "Conversation cleared. Ask your next question."
    assert sse(stream(client, "reset", session).text) == [
        ("cleared", {"session_id": session, "detail": detail})
    ]


def test_the_stream_announces_the_rewrite_before_the_answer(
    client: TestClient, accepted: None
) -> None:
    use([HIT], RewritingLLM(INVENTORY))
    session = new_session()
    ask(client, PAYMENTS, session)

    events = sse(stream(client, "And inventory?", session).text)

    assert events[0] == ("session", events[-1][1]["session"])
    assert events[-1][0] == "result"


def test_without_a_session_nothing_is_rewritten(client: TestClient, accepted: None) -> None:
    llm = use([HIT], RewritingLLM("unused"))

    response = client.post("/v1/tasks", json={"question": "How many retries?"}).json()

    assert response["session"] is None
    assert llm.payloads(REWRITE_SYSTEM_PROMPT) == []


def test_session_id_must_be_a_plain_token(client: TestClient) -> None:
    use([HIT], FakeLLM())
    response = client.post(
        "/v1/tasks", json={"question": "How many retries?", "session_id": "../etc"}
    )
    assert response.status_code == 422


def test_the_trace_list_groups_a_conversation(client: TestClient, accepted: None) -> None:
    use([HIT], RewritingLLM(INVENTORY))
    session = new_session()
    ask(client, PAYMENTS, session)
    ask(client, "And inventory?", session)
    alone = client.post("/v1/tasks", json={"question": "How many retries?"}).json()

    rows = client.get("/v1/traces", headers=KEY).json()

    by_question = {r["question"]: r for r in rows}
    assert [
        (by_question[q]["session_id"], by_question[q]["turn"]) for q in (PAYMENTS, "And inventory?")
    ] == [
        (session, 1),
        (session, 2),
    ]
    single = by_question["How many retries?"]
    assert single["session_id"] is None
    assert single["task_trace_id"] == alone["trace_id"] == single["trace_id"]
    assert single["final_status"] == "completed" and single["attempts"] == 1
