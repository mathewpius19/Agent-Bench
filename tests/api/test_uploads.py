"""Tests for corpus and rule pack uploads (fake embedder, real FAISS)."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_embedder, get_settings
from app.core.config import Settings
from app.main import app
from app.rag.embeddings import EmbeddingSpec

KEY = "test-admin-key"
ADMIN = {"X-Admin-Key": KEY}


HEADER = "# Title\n\nStatus: active\n\n"


class HashEmbedder:
    spec = EmbeddingSpec("hash-fixture", "rev-1", 8, 4096)

    def encode(self, texts: list[str]) -> Any:
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            rows.append([b + 1 for b in digest[:8]])
        return np.array(rows, dtype=np.float32).reshape(-1, 8)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        corpora_dir=str(tmp_path / "corpora"),
        rulepacks_dir=str(tmp_path / "packs"),
        traces_dir=str(tmp_path / "traces"),
        admin_api_key=KEY,
        task_agent="baseline",  # these tests exercise the baseline pipeline
        rerank=False,
        _env_file=None,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_embedder] = lambda: HashEmbedder()
    yield TestClient(app)
    app.dependency_overrides.clear()


def upload(client: TestClient, corpus: str = "accounting", **extra: Any) -> Any:
    body = {
        "corpus": corpus,
        "documents": [
            {"filename": "recon-policy.md", "text": HEADER + "Reconcile cash monthly."},
            {"filename": "materiality.txt", "text": HEADER + "Items above 5,000 are material."},
        ],
        **extra,
    }
    return client.post("/v1/documents/ingest", json=body, headers=ADMIN)


def test_upload_creates_and_indexes_a_new_corpus(client: TestClient, tmp_path: Path) -> None:
    response = upload(client)

    assert response.status_code == 200, response.json()
    body = response.json()
    assert (body["corpus"], body["documents"], body["uploaded"]) == ("accounting", 2, 2)
    assert (tmp_path / "corpora" / "accounting" / "index" / "CURRENT").is_file()
    assert client.get("/v1/corpora").json() == [
        {"name": "accounting", "documents": 2, "indexed": True}
    ]


def test_upload_adds_unless_replace(client: TestClient) -> None:
    upload(client)
    extra = {"filename": "close-calendar.md", "text": HEADER + "Close runs on business day 3."}
    added = client.post(
        "/v1/documents/ingest",
        json={"corpus": "accounting", "documents": [extra]},
        headers=ADMIN,
    ).json()
    assert added["documents"] == 3
    replaced = client.post(
        "/v1/documents/ingest",
        json={"corpus": "accounting", "documents": [extra], "replace": True},
        headers=ADMIN,
    ).json()
    assert replaced["documents"] == 1


@pytest.mark.parametrize(
    "corpus,filename",
    [
        ("../etc", "a.md"),
        ("Accounting", "a.md"),
        ("accounting", "../escape.md"),
        ("accounting", "script.py"),
        ("accounting", ".hidden.md"),
    ],
)
def test_unsafe_names_are_rejected(client: TestClient, corpus: str, filename: str) -> None:
    body = {"corpus": corpus, "documents": [{"filename": filename, "text": HEADER}]}
    assert client.post("/v1/documents/ingest", json=body, headers=ADMIN).status_code == 422


@pytest.mark.parametrize(
    "text",
    [
        "No header at all.",
        "# Title\n\nNo status line.",
        "# Title\n\nStatus: final\n",
        "# Title\n\nStatus: superseded\n",
        "# Title\n\nOwner: Controller\nStatus: active\n",
        "# Title\n\nStatus: Active\n",
    ],
)
def test_a_document_without_the_header_is_rejected_before_anything_changes(
    client: TestClient, tmp_path: Path, text: str
) -> None:
    upload(client)
    body = {
        "corpus": "accounting",
        "documents": [{"filename": "new.md", "text": text}],
        "replace": True,
    }
    response = client.post("/v1/documents/ingest", json=body, headers=ADMIN)
    assert response.status_code == 422
    assert "new.md must start with" in response.json()["detail"]
    docs = tmp_path / "corpora" / "accounting" / "docs"
    assert sorted(p.name for p in docs.iterdir()) == ["materiality.txt", "recon-policy.md"]


def test_uploads_require_the_admin_key(client: TestClient) -> None:
    body = {"corpus": "accounting", "documents": [{"filename": "a.md", "text": "x"}]}
    assert client.post("/v1/documents/ingest", json=body).status_code == 401
    wrong = {"X-Admin-Key": "nope"}
    assert client.post("/v1/documents/ingest", json=body, headers=wrong).status_code == 401
    assert client.post("/v1/rulepacks", content=b"{}", headers=wrong).status_code == 401


def test_uploads_are_disabled_without_a_configured_key(tmp_path: Path) -> None:
    settings = Settings(corpora_dir=str(tmp_path), admin_api_key=None, _env_file=None)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        response = TestClient(app).post("/v1/rulepacks", content=b"{}", headers=ADMIN)
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503


PACK = """
pack_id: month-end-recon
version: 1
domain: accounting
description: Cash reconciliation checks
category_defaults:
  reconciliation:
    - {rule: numbers_traceable}
"""


def test_rulepack_upload_list_and_fetch(client: TestClient) -> None:
    created = client.post(
        "/v1/rulepacks", content=PACK, headers={**ADMIN, "content-type": "application/yaml"}
    )
    assert created.status_code == 201, created.json()
    ref = created.json()["ref"]
    assert ref.startswith("month-end-recon@1#")

    assert client.get("/v1/rulepacks").json()[0]["latest"] == ref
    fetched = client.get("/v1/rulepacks/month-end-recon/1").json()
    assert fetched["ref"] == ref
    assert fetched["pack"]["category_defaults"]["reconciliation"] == [{"rule": "numbers_traceable"}]
    assert client.get("/v1/rulepacks/month-end-recon").json()["version"] == 1


def test_rulepack_errors(client: TestClient) -> None:
    bad_rule = PACK.replace("numbers_traceable", "run_shell")
    assert client.post("/v1/rulepacks", content=bad_rule, headers=ADMIN).status_code == 422
    assert client.post("/v1/rulepacks", content=PACK, headers=ADMIN).status_code == 201
    changed = PACK.replace("Cash reconciliation checks", "Changed")
    conflict = client.post("/v1/rulepacks", content=changed, headers=ADMIN)
    assert conflict.status_code == 409
    assert client.get("/v1/rulepacks/missing").status_code == 404
    assert client.get("/v1/rulepacks/..%2Fetc").status_code in (404, 422)


def test_tasks_can_target_an_uploaded_corpus(client: TestClient) -> None:
    upload(client)
    from app.api.dependencies import get_llm_client
    from app.llm.client import LLMResponse

    class FakeLLM:
        model = "fake"

        async def generate(self, messages: list[dict[str, str]], **_: Any) -> LLMResponse:
            evidence = json.loads(messages[1]["content"])["evidence"]
            reply = {
                "answer": "Cash is reconciled monthly.",
                "cited_chunk_ids": [evidence[0]["chunk_id"]],
                "insufficient_evidence": False,
            }
            return LLMResponse(json.dumps(reply), "fake", 1, 1, 1.0, "stop")

    app.dependency_overrides[get_llm_client] = lambda: FakeLLM()
    body = client.post("/v1/tasks", json={"question": "How often?", "corpus": "accounting"}).json()

    assert body["status"] == "completed", body
    assert body["corpus"] == "accounting"
    assert body["citations"][0]["source"] in {"recon-policy.md", "materiality.txt"}
