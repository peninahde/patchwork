"""Direct calls to the OpenRouter chat completions API."""

import os
from dataclasses import dataclass, field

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
    tool_calls: list[dict] = field(default_factory=list)
    message: dict = field(default_factory=dict)
    input_tokens: int | None = None  # the whole conversation is sent (and billed) again on every call


def chat(
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    timeout: float = 120.0,
    tool_choice: dict | None = None,
    reasoning_effort: str | None = None,
) -> ChatResult:
    """Send the conversation (and optional tool definitions) and return the reply with its usage."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set (add it to .env).")

    # Prefer the cheapest provider; fallbacks to others stay allowed.
    provider: dict = {"sort": "price"}
    body: dict = {"model": model, "messages": messages, "usage": {"include": True}, "provider": provider}
    if tools:
        body["tools"] = tools
        body["parallel_tool_calls"] = True  # the model may request several tools in one reply
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    if reasoning_effort is not None:
        body["reasoning"] = {"effort": reasoning_effort}  # how much hidden thinking the model does
        # Only route to providers that support tool calling for this model.
        provider["require_parameters"] = True

    try:
        response = httpx.post(
            API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        raise OpenRouterError(f"Request failed: {exc}") from exc

    if response.status_code != 200:
        raise OpenRouterError(f"HTTP {response.status_code}: {response.text[:300]}")

    try:
        data = response.json()
    except ValueError as exc:
        raise OpenRouterError(f"Reply is not valid JSON: {response.text[:300]}") from exc
    if "error" in data:
        raise OpenRouterError(str(data["error"]))
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError) as exc:
        raise OpenRouterError(f"Unexpected response shape: {data}") from exc
    text = message.get("content") or ""
    tool_calls = message.get("tool_calls") or []

    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return ChatResult(
        text=text,
        output_tokens=usage.get("completion_tokens"),
        cost=usage.get("cost"),
        reasoning_tokens=details.get("reasoning_tokens"),
        provider=data.get("provider"),
        input_tokens=usage.get("prompt_tokens"),
        tool_calls=tool_calls,
        message={"role": "assistant", "content": text, **({"tool_calls": tool_calls} if tool_calls else {})},
    )
