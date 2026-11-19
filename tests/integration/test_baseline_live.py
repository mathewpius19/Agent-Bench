"""Milestone 1 acceptance: real index + real model through POST /v1/tasks.

Opt-in because it needs `make ingest`, the cached embedding model, and the
provider in `.env` (Ollama locally):  AGENTBENCH_LIVE_LLM=1 make test
"""

import os

import pytest
from fastapi.testclient import TestClient

from app.main import app

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENTBENCH_LIVE_LLM") != "1", reason="Opt-in live model test"
)

ANSWERABLE = [
    ("How many retry attempts does inventory allow?", "inventory.md"),
    ("Do inventory writes need an idempotency key?", "inventory.md"),
    ("Are payment validation errors retried?", "payments.md"),
]


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.mark.parametrize("question,source", ANSWERABLE)
def test_known_questions_cite_the_right_document(
    client: TestClient, question: str, source: str
) -> None:
    response = client.post("/v1/tasks", json={"question": question})
    body = response.json()

    assert response.status_code == 200, body
    assert body["status"] == "completed", body
    assert body["insufficient_evidence"] is False
    assert source in {citation["source"] for citation in body["citations"]}
    assert body["usage"]["input_tokens"] is not None


def test_unanswerable_question_abstains(client: TestClient) -> None:
    response = client.post(
        "/v1/tasks", json={"question": "What database does the billing service use?"}
    )
    body = response.json()

    assert response.status_code == 200, body
    assert body["status"] == "completed", body
    assert body["insufficient_evidence"] is True
    assert body["citations"] == []
