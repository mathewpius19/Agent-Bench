"""Routes behind the web UI: task streaming, trace list, ledger views. AI-written."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents import baseline
from app.api.dependencies import get_settings
from app.core.config import Settings
from app.main import app
from app.telemetry.tracing import Tracer
from app.tools.ledger_seed import build_ledger
from tests.api.test_tasks import HIT, FakeLLM, answer_citing, use

KEY = {"X-Admin-Key": "k"}


@pytest.fixture(scope="module")
def ledger_db(tmp_path_factory: pytest.TempPathFactory) -> str:
    return str(build_ledger(tmp_path_factory.mktemp("ledger") / "ledger.sqlite"))


@pytest.fixture
def client(tmp_path: Path, ledger_db: str) -> Iterator[TestClient]:
    (tmp_path / "engineering-docs" / "docs").mkdir(parents=True)
    settings = Settings(
        corpora_dir=str(tmp_path),
        traces_dir=str(tmp_path / "traces"),
        ledger_db=ledger_db,
        admin_api_key="k",
        task_timeout_seconds=1,
        task_agent="baseline",  # these tests exercise the baseline pipeline
        _env_file=None,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def sse(text: str) -> list[tuple[str, Any]]:
    """Parse a server-sent-events body into (event, data) pairs."""
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def stream(client: TestClient, **body: Any) -> Any:
    payload = {"question": "How many retries?", "agent": "baseline", **body}
    return client.post("/v1/tasks/stream", json=payload, headers=KEY)


# --- streaming -----------------------------------------------------------------


def test_stream_sends_trace_events_then_the_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(baseline, "parse_grounded_answer", answer_citing("chunk-1"))
    use([HIT], FakeLLM())
    response = stream(client)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    messages = sse(response.text)
    kinds = [kind for kind, _ in messages]
    assert kinds[-1] == "result" and set(kinds[:-1]) == {"trace"}
    events = [data["event"] for kind, data in messages if kind == "trace"]
    assert events[0] == "task_started" and events[-1] == "task_completed"
    assert "model_call_finished" in events
    result = messages[-1][1]
    assert result["status"] == "completed"
    assert {data["trace_id"] for kind, data in messages if kind == "trace"} == {result["trace_id"]}


def test_stream_is_admin_only(client: TestClient) -> None:
    use([HIT], FakeLLM())
    response = client.post("/v1/tasks/stream", json={"question": "q"})
    assert response.status_code == 401


def test_stream_rejects_unknown_fixture_before_streaming(client: TestClient) -> None:
    use([HIT], FakeLLM())
    assert stream(client, fixture="no-such-world").status_code == 422


def test_stream_reports_a_model_failure_as_a_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.llm.client import LLMError

    use([HIT], FakeLLM(error=LLMError("provider down")))
    kind, result = sse(stream(client).text)[-1]
    assert kind == "result" and result["status"] == "failed"


def test_broken_listener_never_fails_the_task() -> None:
    def explode(_: Any) -> None:
        raise RuntimeError("ui went away")

    tracer = Tracer("task_x", "trace_" + "0" * 32, listener=explode)
    tracer.record("task_started")
    assert len(tracer.events) == 1


# --- traces --------------------------------------------------------------------


def test_trace_list_summarizes_recent_runs(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(baseline, "parse_grounded_answer", answer_citing("chunk-1"))
    use([HIT], FakeLLM())
    trace_id = client.post("/v1/tasks", json={"question": "q"}).json()["trace_id"]
    rows = client.get("/v1/traces", headers=KEY).json()
    assert rows[0]["trace_id"] == trace_id
    assert rows[0]["outcome"] == "completed"
    assert rows[0]["agent"] == "baseline"
    assert rows[0]["model_calls"] == 1 and rows[0]["input_tokens"] == 300
    assert client.get("/v1/traces").status_code == 401


def test_trace_list_is_empty_before_any_task(client: TestClient) -> None:
    assert client.get("/v1/traces", headers=KEY).json() == []


# --- ledger --------------------------------------------------------------------


def test_ledger_accounts_list_periods(client: TestClient) -> None:
    accounts = {a["account"]: a for a in client.get("/v1/ledger/accounts").json()}
    assert accounts["1010"]["name"] == "Cash - Operating"
    assert "2026-11" in accounts["1010"]["statement_periods"]
    assert "2026-11" not in accounts["1020"]["statement_periods"]  # the missing statement


def test_ledger_reconcile_view(client: TestClient) -> None:
    body = client.get("/v1/ledger/reconcile", params={"account": "1010", "period": "2026-11"})
    assert body.status_code == 200
    assert body.json()["unexplained_difference"] == "-310.00"


def test_ledger_entries_are_capped(client: TestClient) -> None:
    params = {"account": "1010", "period": "2026-12", "limit": 3}
    assert len(client.get("/v1/ledger/entries", params=params).json()["entries"]) <= 3


@pytest.mark.parametrize(
    "view,params,code",
    [
        ("reconcile", {"account": "9999", "period": "2026-11"}, 400),
        ("reconcile", {"account": "1010; DROP TABLE x", "period": "2026-11"}, 422),
        ("flux", {"account": "6200", "period": "November"}, 422),
        ("shell", {"account": "1010", "period": "2026-11"}, 422),
    ],
)
def test_ledger_rejects_bad_requests(
    client: TestClient, view: str, params: dict[str, str], code: int
) -> None:
    assert client.get(f"/v1/ledger/{view}", params=params).status_code == code


# --- who may use admin routes ------------------------------------------------------


def settings_for(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(traces_dir=str(tmp_path / "traces"), _env_file=None, **overrides)


@pytest.mark.parametrize(
    "trust,host,key,code",
    [
        (True, "127.0.0.1", None, 200),  # local UI: no credential in the browser
        (True, "::1", None, 200),
        (True, "203.0.113.7", None, 503),  # remote caller, no key configured
        (True, "203.0.113.7", "k", 401),  # remote caller without the key
        (False, "127.0.0.1", None, 503),  # trust is opt-in
        (False, "127.0.0.1", "k", 401),
    ],
)
def test_admin_routes_trust_loopback_only_when_enabled(
    tmp_path: Path, trust: bool, host: str, key: str | None, code: int
) -> None:
    settings = settings_for(tmp_path, trust_loopback=trust, admin_api_key=key)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        response = TestClient(app, client=(host, 50000)).get("/v1/traces")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == code


def test_machine_clients_still_use_the_injected_key(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, admin_api_key="from-vault")
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        remote = TestClient(app, client=("203.0.113.7", 50000))
        assert remote.get("/v1/traces", headers={"X-Admin-Key": "from-vault"}).status_code == 200
        assert remote.get("/v1/traces", headers={"X-Admin-Key": "guess"}).status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_secrets_are_read_from_a_secrets_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    (tmp_path / "admin_api_key").write_text("from-vault-file")
    settings = Settings(_env_file=None, _secrets_dir=str(tmp_path))
    assert settings.admin_api_key is not None
    assert settings.admin_api_key.get_secret_value() == "from-vault-file"


def test_environment_overrides_the_secrets_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "admin_api_key").write_text("from-file")
    monkeypatch.setenv("ADMIN_API_KEY", "from-env")
    settings = Settings(_env_file=None, _secrets_dir=str(tmp_path))
    assert settings.admin_api_key is not None
    assert settings.admin_api_key.get_secret_value() == "from-env"
