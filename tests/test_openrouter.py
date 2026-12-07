"""openrouter.chat: building the request and turning OpenRouter's reply (or its failure) into a
ChatResult or an OpenRouterError. httpx.post is faked; OpenRouter itself is assumed to work."""

import httpx
import pytest
from patchwork import openrouter

TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
GOOD_REPLY = {
    "provider": "DeepInfra",
    "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]}}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "cost": 0.0002,
              "completion_tokens_details": {"reasoning_tokens": 12}},
}


class FakeResponse:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self._body


@pytest.fixture
def post(monkeypatch):
    """Fake httpx.post. Set .response (or .error) before calling chat; .sent records each request."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")

    class Post:
        def __init__(self):
            self.response = FakeResponse(body=GOOD_REPLY)
            self.error = None
            self.sent: list[dict] = []

        def __call__(self, url, headers, json, timeout):
            self.sent.append({"url": url, "headers": headers, "json": json})
            if self.error:
                raise self.error
            return self.response

    fake = Post()
    monkeypatch.setattr(httpx, "post", fake)
    return fake


def test_a_tool_call_reply_is_parsed_with_its_usage(post):
    result = openrouter.chat("some/model", [{"role": "user", "content": "hi"}], tools=[{"type": "function"}])

    assert result.text == "" and result.tool_calls == [TOOL_CALL]
    assert (result.input_tokens, result.output_tokens, result.reasoning_tokens) == (120, 30, 12)
    assert (result.cost, result.provider) == (0.0002, "DeepInfra")
    assert result.message == {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]}


def test_the_request_carries_the_key_tools_and_reasoning_settings(post):
    openrouter.chat("some/model", [], tools=[{"type": "function"}], tool_choice={"type": "function"},
                    reasoning_effort="low")

    [sent] = post.sent
    assert sent["headers"] == {"Authorization": "Bearer sk-test"}
    body = sent["json"]
    assert body["tools"] == [{"type": "function"}] and body["parallel_tool_calls"] is True
    assert body["tool_choice"] == {"type": "function"}
    assert body["reasoning"] == {"effort": "low"}
    assert body["provider"] == {"sort": "price", "require_parameters": True}


def test_a_reply_without_usage_reports_unknown_numbers_not_zero(post):
    post.response = FakeResponse(body={"choices": [{"message": {"content": "Done."}}]})

    result = openrouter.chat("some/model", [])

    assert result.text == "Done." and result.tool_calls == []
    assert (result.input_tokens, result.output_tokens, result.cost) == (None, None, None)


def test_a_missing_key_fails_before_any_request(post, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")

    with pytest.raises(openrouter.OpenRouterError, match="OPENROUTER_API_KEY is not set"):
        openrouter.chat("some/model", [])
    assert post.sent == []


@pytest.mark.parametrize("response,error,message", [
    (None, httpx.ConnectError("connection refused"), "Request failed: connection refused"),
    (FakeResponse(429, text="rate limited"), None, "HTTP 429: rate limited"),
    (FakeResponse(body={"error": {"message": "model not found"}}), None, "model not found"),
    (FakeResponse(body={"choices": []}), None, "Unexpected response shape"),
    (FakeResponse(body={"choices": [{}]}), None, "Unexpected response shape"),
    (FakeResponse(body=None, text="<html>Bad gateway</html>"), None, "not valid JSON"),
])
def test_every_failure_becomes_an_openrouter_error(post, response, error, message):
    post.response, post.error = response, error

    with pytest.raises(openrouter.OpenRouterError, match=message):
        openrouter.chat("some/model", [])
