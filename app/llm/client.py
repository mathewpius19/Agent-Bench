"""Model adapters behind one `LLMClient` interface.

`LLMResponse` and `parse_ollama_response` are learner-written. The HTTP adapters
and `parse_openrouter_response` were AI-written at the learner's request.
"""

import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


class LLMError(Exception):
    """The model call failed: unreachable, timed out, rejected, or malformed reply."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    duration_ms: float | None
    finish_reason: str | None
    cost_usd: float | None = None


class LLMClient(Protocol):
    @property
    def model(self) -> str: ...

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Return the model's reply with usage. Raise `LLMError` on any failure."""
        ...


def parse_ollama_response(data: dict[str, Any]) -> LLMResponse:
    model = data.get("model")
    if not model:
        raise ValueError("Ollama response is missing 'model'")

    message = data.get("message")
    if not isinstance(message, dict):
        raise ValueError("Ollama response is missing 'message'")

    text = message.get("content")
    if not text:
        raise ValueError("Ollama response is missing 'content'")

    total_duration = data.get("total_duration")
    duration_ms = total_duration / 1_000_000 if total_duration is not None else None

    return LLMResponse(
        text=text,
        model=model,
        input_tokens=data.get("prompt_eval_count"),
        output_tokens=data.get("eval_count"),
        duration_ms=duration_ms,
        finish_reason=data.get("done_reason"),
    )


def parse_openrouter_response(data: dict[str, Any], duration_ms: float) -> LLMResponse:
    """Parse a non-streaming Chat Completions reply. OpenRouter credits are USD."""
    model = data.get("model")
    if not model:
        raise ValueError("OpenRouter response is missing 'model'")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("OpenRouter response is missing 'choices'")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("OpenRouter response is missing 'message'")
    text = message.get("content")
    if not text:
        raise ValueError("OpenRouter response is missing 'content'")
    raw_usage = data.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    return LLMResponse(
        text=text,
        model=model,
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        duration_ms=duration_ms,
        finish_reason=choices[0].get("finish_reason"),
        cost_usd=usage.get("cost"),
    )


async def _post_json(
    client: httpx.AsyncClient, url: str, payload: dict[str, Any], provider: str
) -> dict[str, Any]:
    try:
        response = await client.post(url, json=payload)
    except httpx.TimeoutException as exc:
        raise LLMError(f"{provider} request timed out") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Could not reach {provider}") from exc
    if response.status_code != 200:
        # Status only: provider error bodies can echo prompt content.
        raise LLMError(f"{provider} returned HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError(f"{provider} returned a non-JSON body") from exc
    if not isinstance(data, dict):
        raise LLMError(f"{provider} returned an unexpected body")
    return data


class OllamaClient:
    """Local Ollama `/api/chat`. `think=None` uses the model default.

    A new HTTP client per call keeps the adapter safe across event loops.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float,
        think: bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self._model = model
        self._think = think
        self._client_args: dict[str, Any] = {
            "base_url": base_url,
            "timeout": timeout_seconds,
            "transport": transport,
        }

    @property
    def model(self) -> str:
        return self._model

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if self._think is not None:
            payload["think"] = self._think
        if response_schema is not None:
            payload["format"] = response_schema
        async with httpx.AsyncClient(**self._client_args) as client:
            data = await _post_json(client, "/api/chat", payload, "Ollama")
        if data.get("done") is not True:
            raise LLMError("Ollama did not finish the response")
        try:
            return parse_ollama_response(data)
        except ValueError as exc:
            raise LLMError(str(exc)) from exc


class OpenRouterClient:
    """OpenRouter Chat Completions. Routes only to endpoints that support the schema."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        base_url: str = "https://openrouter.ai/api/v1",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        if not model:
            raise ValueError("model is required")
        self._model = model
        self._client_args: dict[str, Any] = {
            "base_url": base_url,
            "timeout": timeout_seconds,
            "transport": transport,
            "headers": {"Authorization": f"Bearer {api_key}", "X-Title": "AgentBench"},
        }

    @property
    def model(self) -> str:
        return self._model

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": response_schema},
            }
            payload["provider"] = {"require_parameters": True}
        started = time.perf_counter()
        async with httpx.AsyncClient(**self._client_args) as client:
            data = await _post_json(client, "/chat/completions", payload, "OpenRouter")
        try:
            return parse_openrouter_response(
                data, duration_ms=(time.perf_counter() - started) * 1000
            )
        except ValueError as exc:
            raise LLMError(str(exc)) from exc
