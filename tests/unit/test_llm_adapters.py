"""AI-written tests for the Ollama and OpenRouter HTTP adapters (no network)."""

import json
from typing import Any

import httpx
import pytest

from app.llm import client as llm_client
from app.llm.client import LLMError, OllamaClient, OpenRouterClient

MESSAGES = [{"role": "user", "content": "hi"}]
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


def recording(response: httpx.Response | Exception) -> tuple[list[httpx.Request], Any]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if isinstance(response, Exception):
            raise response
        return response

    return seen, httpx.MockTransport(handler)


OLLAMA_OK = {
    "model": "qwen3:4b",
    "message": {"role": "assistant", "content": '{"answer": "x"}'},
    "done": True,
    "done_reason": "stop",
    "total_duration": 5_000_000,
    "prompt_eval_count": 10,
    "eval_count": 3,
}


def ollama(transport: Any) -> OllamaClient:
    return OllamaClient("http://ollama", "qwen3:4b", 5, think=True, transport=transport)


async def test_ollama_sends_schema_thinking_flag_and_disables_streaming() -> None:
    seen, transport = recording(httpx.Response(200, json=OLLAMA_OK))

    response = await ollama(transport).generate(MESSAGES, response_schema=SCHEMA)

    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/chat"
    assert body["stream"] is False
    assert body["think"] is True
    assert body["format"] == SCHEMA
    assert body["options"] == {"temperature": 0}
    assert response.text == '{"answer": "x"}'
    assert (response.input_tokens, response.output_tokens, response.duration_ms) == (10, 3, 5.0)


async def test_ollama_omits_format_and_think_when_unset() -> None:
    seen, transport = recording(httpx.Response(200, json=OLLAMA_OK))

    await OllamaClient("http://ollama", "qwen3:4b", 5, transport=transport).generate(MESSAGES)

    body = json.loads(seen[0].content)
    assert "format" not in body
    assert "think" not in body


@pytest.mark.parametrize(
    "response,message",
    [
        (httpx.ConnectError("refused"), "Could not reach Ollama"),
        (httpx.ReadTimeout("slow"), "timed out"),
        (httpx.Response(500, text="boom"), "HTTP 500"),
        (httpx.Response(200, text="not json"), "non-JSON"),
        (httpx.Response(200, json={**OLLAMA_OK, "done": False}), "did not finish"),
        (httpx.Response(200, json={**OLLAMA_OK, "model": ""}), "'model'"),
    ],
)
async def test_ollama_failures_raise_llm_error(
    response: httpx.Response | Exception, message: str
) -> None:
    _, transport = recording(response)

    with pytest.raises(LLMError, match=message):
        await ollama(transport).generate(MESSAGES)


OPENROUTER_OK = {
    "model": "openai/gpt-4o-mini",
    "choices": [{"message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 8, "cost": 0.00002},
}


def openrouter(transport: Any, model: str = "openai/gpt-4o-mini") -> OpenRouterClient:
    return OpenRouterClient("sk-test", model, 5, "http://or/api/v1", transport)


@pytest.fixture(autouse=True)
def fresh_parameter_cache() -> Any:
    llm_client._SUPPORTED_PARAMETERS.clear()
    yield
    llm_client._SUPPORTED_PARAMETERS.clear()


def chat(seen: list[httpx.Request]) -> httpx.Request:
    [request] = [r for r in seen if r.url.path.endswith("/chat/completions")]
    return request


MODELS = {
    "data": [
        {"id": "openai/gpt-4o-mini", "supported_parameters": ["temperature", "response_format"]},
        {
            "id": "anthropic/claude-haiku-5.5",
            "supported_parameters": ["reasoning", "response_format"],
        },
    ]
}


def routed(chat_response: httpx.Response) -> tuple[list[httpx.Request], Any]:
    """/models answers with MODELS, /chat/completions with chat_response."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        return chat_response

    return seen, httpx.MockTransport(handler)


async def test_temperature_is_sent_only_when_the_model_supports_it() -> None:
    seen, transport = routed(httpx.Response(200, json=OPENROUTER_OK))
    await openrouter(transport).generate(MESSAGES, response_schema=SCHEMA)
    assert json.loads(chat(seen).content)["temperature"] == 0

    seen, transport = routed(httpx.Response(200, json=OPENROUTER_OK))
    await openrouter(transport, "anthropic/claude-haiku-5.5").generate(
        MESSAGES, response_schema=SCHEMA
    )
    assert "temperature" not in json.loads(chat(seen).content)


async def test_model_lookup_happens_once_per_model() -> None:
    seen, transport = routed(httpx.Response(200, json=OPENROUTER_OK))
    client = openrouter(transport)
    await client.generate(MESSAGES)
    await client.generate(MESSAGES)
    assert sum(r.url.path.endswith("/models") for r in seen) == 1


async def test_unknown_parameters_keep_sending_temperature() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(500)
        return httpx.Response(200, json=OPENROUTER_OK)

    await openrouter(httpx.MockTransport(handler)).generate(MESSAGES)
    assert json.loads(chat(seen).content)["temperature"] == 0


async def test_routing_404_explains_itself() -> None:
    message = "No endpoints found that can handle the requested parameters."
    _, transport = routed(httpx.Response(404, json={"error": {"code": 404, "message": message}}))
    with pytest.raises(LLMError, match="HTTP 404: No endpoints found"):
        await openrouter(transport).generate(MESSAGES)


async def test_openrouter_sends_strict_schema_auth_and_parameter_routing() -> None:
    seen, transport = recording(httpx.Response(200, json=OPENROUTER_OK))

    response = await openrouter(transport).generate(MESSAGES, response_schema=SCHEMA)

    body = json.loads(chat(seen).content)
    assert chat(seen).url.path == "/api/v1/chat/completions"
    assert chat(seen).headers["authorization"] == "Bearer sk-test"
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "strict": True, "schema": SCHEMA},
    }
    assert body["provider"] == {"require_parameters": True}
    assert (response.input_tokens, response.output_tokens) == (120, 8)
    assert response.cost_usd == 0.00002
    assert response.finish_reason == "stop"
    assert response.duration_ms is not None and response.duration_ms >= 0


async def test_openrouter_missing_usage_stays_none() -> None:
    _, transport = recording(httpx.Response(200, json={**OPENROUTER_OK, "usage": None}))

    response = await openrouter(transport).generate(MESSAGES)

    assert (response.input_tokens, response.output_tokens, response.cost_usd) == (None,) * 3


@pytest.mark.parametrize(
    "response,message",
    [
        (httpx.Response(401, json={"error": "bad key"}), "HTTP 401"),
        (httpx.Response(200, json={**OPENROUTER_OK, "choices": []}), "'choices'"),
        (httpx.ReadTimeout("slow"), "timed out"),
    ],
)
async def test_openrouter_failures_raise_llm_error(
    response: httpx.Response | Exception, message: str
) -> None:
    _, transport = recording(response)

    with pytest.raises(LLMError, match=message):
        await openrouter(transport).generate(MESSAGES)


def test_error_messages_never_include_the_api_key() -> None:
    with pytest.raises(ValueError, match="api_key is required"):
        OpenRouterClient("", "m", 5)


def sequence(*responses: httpx.Response) -> tuple[list[httpx.Request], Any]:
    """/models fails (unknown parameters); chat calls get `responses` in order."""
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(500)
        seen.append(request)
        return queue.pop(0)

    return seen, httpx.MockTransport(handler)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(llm_client.asyncio, "sleep", fake_sleep)
    return recorded


async def test_rate_limit_is_retried_then_succeeds(sleeps: list[float]) -> None:
    seen, transport = sequence(
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(503),
        httpx.Response(200, json=OPENROUTER_OK),
    )
    response = await openrouter(transport).generate(MESSAGES)
    assert response.input_tokens == 120
    assert len(seen) == 3
    assert sleeps == [3.0, 2.0]  # Retry-After honoured, then backoff


async def test_retries_are_bounded(sleeps: list[float]) -> None:
    seen, transport = sequence(*(httpx.Response(429) for _ in range(3)))
    with pytest.raises(LLMError, match="HTTP 429"):
        await openrouter(transport).generate(MESSAGES)
    assert len(seen) == 3 and len(sleeps) == 2


async def test_client_errors_are_not_retried(sleeps: list[float]) -> None:
    seen, transport = sequence(httpx.Response(400))
    with pytest.raises(LLMError, match="HTTP 400"):
        await openrouter(transport).generate(MESSAGES)
    assert len(seen) == 1 and sleeps == []


def test_openrouter_reply_keeps_provider_and_generation_id() -> None:
    from app.llm.client import parse_openrouter_response
    from app.llm.usage import call_attributes

    reply = parse_openrouter_response(
        {
            "id": "gen-123",
            "provider": "OpenAI",
            "model": "openai/gpt-4o-mini",
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.00001},
        },
        duration_ms=5.0,
    )
    assert (reply.provider, reply.generation_id) == ("OpenAI", "gen-123")
    assert call_attributes(reply) == {
        "input_tokens": 10,
        "output_tokens": 2,
        "cost_usd": 0.00001,
        "provider": "OpenAI",
        "generation_id": "gen-123",
    }
