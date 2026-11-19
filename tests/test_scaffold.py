"""AI-generated smoke tests for app wiring."""

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.dependencies import get_llm_client, get_retriever_factory
from app.main import app

client = TestClient(app)


def _unavailable() -> None:
    raise HTTPException(status_code=503, detail="index_not_ready")


def test_liveness() -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


def test_readiness_is_503_when_index_is_unavailable() -> None:
    app.dependency_overrides[get_retriever_factory] = lambda: lambda corpus: _unavailable()
    try:
        response = client.get("/readyz")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json() == {"detail": "index_not_ready"}


def test_readiness_reports_model_when_dependencies_load() -> None:
    class Model:
        model = "fake-model"

    app.dependency_overrides[get_retriever_factory] = lambda: lambda corpus: object()
    app.dependency_overrides[get_llm_client] = lambda: Model()
    try:
        response = client.get("/readyz")
    finally:
        app.dependency_overrides.clear()
    assert response.json()["status"] == "ready"
    assert response.json()["model"] == "fake-model"


def test_api_contract_is_available() -> None:
    assert "/v1/tasks" in client.get("/openapi.json").json()["paths"]
