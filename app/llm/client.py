"""Model response types and Ollama response parsing."""

from dataclasses import dataclass
from typing import Any, Protocol


class LLMClient(Protocol):
    async def generate(self, messages: list[dict[str, str]], temperature: float = 0) -> str:
        """Interface for model adapters that generate text."""
        ...


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    duration_ms: float | None
    finish_reason: str | None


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
