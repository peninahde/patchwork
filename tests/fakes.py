"""Test doubles and sample data shared by the tests."""

import json

from patchwork import openrouter

PROGRAM = "def add(a, b):\n    return a - b\n"
FIX_DIFF = (
    "--- a/calc.py\n"
    "+++ b/calc.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def add(a, b):\n"
    "-    return a - b\n"
    "+    return a + b\n"
)


def tool_call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


class FakeModel:
    """Stands in for openrouter.chat: replays scripted replies and records what it was sent.

    Each scripted reply is a string (a final answer), a list of tool_call(...) dicts, or an
    exception to raise.
    """

    def __init__(self, replies: list, cost: float | None = 0.001, output_tokens: int | None = 10):
        self.replies = list(replies)
        self.cost = cost
        self.output_tokens = output_tokens
        self.requests: list[dict] = []

    def __call__(self, model, messages, tools=None, timeout=120.0, tool_choice=None, reasoning_effort=None):
        self.requests.append({"messages": list(messages), "tool_choice": tool_choice})
        if not self.replies:
            raise AssertionError("the fake model ran out of scripted replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            calls, text = [], reply
        else:
            n = len(self.requests)
            calls = [
                {"id": f"call_{n}_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for i, c in enumerate(reply)
            ]
            text = ""
        message = {"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})}
        return openrouter.ChatResult(
            text=text, output_tokens=self.output_tokens, cost=self.cost, input_tokens=100,
            tool_calls=calls, message=message,
        )
