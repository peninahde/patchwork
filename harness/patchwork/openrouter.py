"""Direct calls to the OpenRouter chat completions API."""

import os

import httpx

API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterError(Exception):
    """Raised when OpenRouter cannot return a usable reply."""


def chat(model: str, messages: list[dict], timeout: float = 120.0) -> str:
    """Send the conversation to the model and return the reply text."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set (add it to .env).")

    try:
        response = httpx.post(
            API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": messages},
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
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as exc:
        raise OpenRouterError(f"Unexpected response shape: {data}") from exc
