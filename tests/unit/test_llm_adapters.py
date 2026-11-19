"""AI-written tests for the Ollama and OpenRouter HTTP adapters (no network)."""

import json
from typing import Any

import httpx
import pytest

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


def openrouter(transport: Any) -> OpenRouterClient:
    return OpenRouterClient("sk-test", "openai/gpt-4o-mini", 5, "http://or/api/v1", transport)


async def test_openrouter_sends_strict_schema_auth_and_parameter_routing() -> None:
    seen, transport = recording(httpx.Response(200, json=OPENROUTER_OK))

    response = await openrouter(transport).generate(MESSAGES, response_schema=SCHEMA)

    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-test"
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
