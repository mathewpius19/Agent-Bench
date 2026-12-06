"""AI-written API tests with a fake retriever and model (no index, no network).

The synthesizer is replaced by small stubs so these tests check the wiring
independently of the learner's parse_grounded_answer.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents import baseline
from app.agents.synthesizer import AnswerValidationError, GroundedAnswer
from app.api.dependencies import get_llm_client, get_retriever_factory, get_settings
from app.core.config import Settings
from app.llm.client import LLMError, LLMResponse
from app.main import app

HIT = {
    "chunk_id": "doc-a:sha:chars-v1:600:100:0",
    "document_id": "doc-a",
    "source": "/elsewhere/inventory.md",
    "content_sha256": "sha",
    "chunk_index": 0,
    "text": "The inventory service permits three total attempts.",
    "score": 0.61,
}


class FakeRetriever:
    def __init__(self, hits: list[dict[str, Any]]) -> None:
        self.hits = hits

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self.hits[:top_k]


class FakeLLM:
    model = "fake-model"

    def __init__(self, error: Exception | None = None, delay: float = 0) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.error, self.delay = error, delay

    async def generate(self, messages: list[dict[str, str]], **_: Any) -> LLMResponse:
        self.calls.append(messages)
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return LLMResponse("{}", "fake-model", 300, 20, 900.0, "stop", 0.0001)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    (tmp_path / "engineering-docs" / "docs").mkdir(parents=True)
    settings = Settings(
        corpora_dir=str(tmp_path),
        traces_dir=str(tmp_path / "traces"),
        admin_api_key="k",
        task_timeout_seconds=1,
        task_agent="baseline",  # these tests exercise the baseline pipeline
        _env_file=None,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(hits: list[dict[str, Any]], llm: FakeLLM) -> FakeLLM:
    app.dependency_overrides[get_retriever_factory] = lambda: lambda corpus: FakeRetriever(hits)
    app.dependency_overrides[get_llm_client] = lambda: llm
    return llm


def answer_citing(*ids: str, insufficient: bool = False) -> Any:
    return lambda raw, evidence_ids: GroundedAnswer("Three attempts.", ids, insufficient)


def ask(client: TestClient, question: str = "How many retries?") -> Any:
    return client.post("/v1/tasks", json={"question": question})


def test_completed_task_maps_alias_citations_to_real_chunks(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(baseline, "parse_grounded_answer", answer_citing("chunk-1"))
    llm = use([HIT], FakeLLM())

    response = ask(client)

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "completed"
    assert body["answer"] == "Three attempts."
    assert body["citations"] == [
        {"document_id": "doc-a", "chunk_id": HIT["chunk_id"], "source": "inventory.md"}
    ]
    assert body["verification"] == {"passed": True, "reasons": []}
    assert body["usage"]["input_tokens"] == 300
    assert body["usage"]["estimated_cost_usd"] == 0.0001
    assert body["task_id"].startswith("task_") and body["trace_id"].startswith("trace_")
    sent = json.loads(llm.calls[0][1]["content"])
    assert sent["evidence"][0]["chunk_id"] == "chunk-1"
    assert sent["evidence"][0]["source"] == "inventory.md"
    assert "/elsewhere" not in llm.calls[0][1]["content"]


def test_invalid_answer_is_withheld_as_needs_review(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(raw: str, ids: set[str]) -> GroundedAnswer:
        raise AnswerValidationError("cited unknown chunk 'chunk-999'")

    monkeypatch.setattr(baseline, "parse_grounded_answer", reject)
    use([HIT], FakeLLM())

    body = ask(client).json()

    assert body["status"] == "needs_review"
    assert body["answer"] is None
    assert body["citations"] == []
    assert body["verification"] == {"passed": False, "reasons": ["cited unknown chunk 'chunk-999'"]}


def test_no_hits_abstains_without_calling_the_model(client: TestClient) -> None:
    llm = use([], FakeLLM())

    body = ask(client).json()

    assert body["status"] == "completed"
    assert body["insufficient_evidence"] is True
    assert body["citations"] == []
    assert llm.calls == []


def test_model_failure_returns_502_with_ids(client: TestClient) -> None:
    use([HIT], FakeLLM(error=LLMError("Could not reach Ollama")))

    response = ask(client)

    assert response.status_code == 502
    assert response.json()["status"] == "failed"
    assert response.json()["error"] == "Could not reach Ollama"
    assert response.json()["trace_id"].startswith("trace_")


def test_timeout_returns_504_and_no_answer(client: TestClient) -> None:
    use([HIT], FakeLLM(delay=5))

    response = ask(client)

    assert response.status_code == 504
    assert response.json()["status"] == "timed_out"
    assert response.json()["answer"] is None


def test_task_can_be_fetched_by_id(client: TestClient) -> None:
    use([], FakeLLM())
    created = ask(client).json()

    fetched = client.get(f"/v1/tasks/{created['task_id']}")

    assert fetched.status_code == 200
    assert fetched.json() == created


def trace_of(client: TestClient, body: dict[str, Any]) -> list[dict[str, Any]]:
    response = client.get(f"/v1/traces/{body['trace_id']}", headers={"X-Admin-Key": "k"})
    assert response.status_code == 200, response.json()
    events: list[dict[str, Any]] = response.json()["events"]
    return events


def test_completed_task_saves_a_linked_trace(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(baseline, "parse_grounded_answer", answer_citing("chunk-1"))
    use([HIT], FakeLLM())
    body = ask(client).json()

    events = trace_of(client, body)

    assert [e["event"] for e in events] == [
        "task_started",
        "retrieval_started",
        "retrieval_finished",
        "model_call_started",
        "model_call_finished",
        "verification_result",
        "task_completed",
    ]
    assert {e["task_id"] for e in events} == {body["task_id"]}
    retrieval = events[2]
    assert retrieval["attributes"]["chunk_ids"] == [HIT["chunk_id"]]
    assert retrieval["attributes"]["sources"] == ["inventory.md"]
    assert retrieval["status"] == "ok" and retrieval["duration_ms"] >= 0
    model = events[4]
    assert model["attributes"]["model"] == "fake-model"
    assert model["attributes"]["input_tokens"] == 300
    assert events[5]["attributes"]["cited_chunk_ids"] == [HIT["chunk_id"]]
    assert events[6]["attributes"]["outcome"] == "completed"
    assert "three total attempts" not in json.dumps(events)  # no document text in traces


def test_failed_model_call_is_traced_as_an_error(client: TestClient) -> None:
    use([HIT], FakeLLM(error=LLMError("Could not reach Ollama")))
    events = trace_of(client, ask(client).json())

    model = next(e for e in events if e["event"] == "model_call_finished")
    assert model["status"] == "error"
    assert model["attributes"]["error_type"] == "LLMError"
    assert events[-1]["event"] == "task_failed"


def test_timeout_is_traced(client: TestClient) -> None:
    use([HIT], FakeLLM(delay=5))
    events = trace_of(client, ask(client).json())

    assert events[-1]["event"] == "task_timeout"
    model = next(e for e in events if e["event"] == "model_call_finished")
    assert model["attributes"]["error_type"] == "CancelledError"


def test_trace_endpoint_rejects_bad_ids_and_requires_admin(client: TestClient) -> None:
    admin = {"X-Admin-Key": "k"}
    assert client.get("/v1/traces/trace_" + "0" * 32, headers=admin).status_code == 404
    assert client.get("/v1/traces/not-a-trace", headers=admin).status_code == 422
    assert client.get("/v1/traces/trace_" + "0" * 32).status_code == 401


def test_unknown_corpus_is_404(tmp_path: Path) -> None:
    settings = Settings(corpora_dir=str(tmp_path), _env_file=None)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_llm_client] = lambda: FakeLLM()
    try:
        response = TestClient(app).post("/v1/tasks", json={"question": "q", "corpus": "nope"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 404


def test_task_records_its_corpus(client: TestClient) -> None:
    use([], FakeLLM())
    assert ask(client).json()["corpus"] == "engineering-docs"


def test_unknown_task_is_404(client: TestClient) -> None:
    assert client.get("/v1/tasks/task_missing").status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "ok", "unexpected": True},
        {"question": "ok", "corpus": "../etc"},
        {"question": "ok", "max_steps": 0},
    ],
)
def test_invalid_requests_are_422(client: TestClient, payload: dict[str, Any]) -> None:
    use([], FakeLLM())
    assert client.post("/v1/tasks", json=payload).status_code == 422
