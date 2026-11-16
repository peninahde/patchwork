"""Direct calls to the OpenRouter chat completions API."""

import os
from dataclasses import dataclass

import httpx

API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterError(Exception):
    """Raised when OpenRouter cannot return a usable reply."""


@dataclass
class ChatResult:
    """The model's reply plus the usage numbers OpenRouter reported (None if missing)."""

    text: str
    output_tokens: int | None
    cost: float | None
    reasoning_tokens: int | None = None
    provider: str | None = None


def chat(model: str, messages: list[dict], timeout: float = 120.0) -> ChatResult:
    """Send the conversation to the model and return the reply with its usage."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set (add it to .env).")

    try:
        response = httpx.post(
            API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": messages,
                "usage": {"include": True},
                # Prefer the cheapest provider; fallbacks to others stay allowed.
                "provider": {"sort": "price"},
            },
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        raise OpenRouterError(f"Request failed: {exc}") from exc

    if response.status_code != 200:
        raise OpenRouterError(f"HTTP {response.status_code}: {response.text[:300]}")

    data = response.json()
    if "error" in data:
        raise OpenRouterError(str(data["error"]))
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as exc:
        raise OpenRouterError(f"Unexpected response shape: {data}") from exc

    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return ChatResult(
        text=text,
        output_tokens=usage.get("completion_tokens"),
        cost=usage.get("cost"),
        reasoning_tokens=details.get("reasoning_tokens"),
        provider=data.get("provider"),
    )
