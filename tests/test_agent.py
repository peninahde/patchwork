"""The tool loop in agent.py, driven by a scripted model instead of OpenRouter."""

import pytest
from fakes import FIX_DIFF, tool_call
from patchwork import agent, openrouter


def test_a_reply_without_tools_ends_the_request(fake_model, run_agent, test_runs):
    fake_model(["Nothing to change."])

    result, _ = run_agent()

    assert (result.stop_reason, result.final_text, result.calls) == ("model finished", "Nothing to change.", 1)
    assert test_runs == [] and result.tests is None


def test_only_the_first_call_is_forced_to_search(fake_model, run_agent):
    model = fake_model([[tool_call("search_text", pattern="def add")], "Done."])

    run_agent()

    assert [r["tool_choice"] for r in model.requests] == [agent.FIRST_CALL_TOOL, None]


def test_search_read_patch_fixes_the_file_and_runs_the_tests_once(fake_model, run_agent, ws, test_runs):
    model = fake_model([
        [tool_call("search_text", pattern="def add")],
        [tool_call("read_file", path="calc.py")],
        [tool_call("apply_diff", path="calc.py", diff=FIX_DIFF)],
        "Fixed add.",
    ])

    result, _ = run_agent()

    assert (ws / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"
    assert len(test_runs) == 1
    assert result.stop_reason == "model finished" and result.tests.status == "passed"
    last_tool_result = model.requests[-1]["messages"][-1]["content"]
    assert last_tool_result.startswith("Patch applied.") and "1 passed, 0 failed" in last_tool_result


def test_every_tool_call_in_one_reply_gets_its_own_result_in_order(fake_model, run_agent):
    fake_model([[tool_call("read_file", path="calc.py"), tool_call("list_files")], "Done."])

    _, messages = run_agent()

    assistant = next(m for m in messages if m.get("tool_calls"))
    results = [m for m in messages if m["role"] == "tool"]
    assert [r["tool_call_id"] for r in results] == [c["id"] for c in assistant["tool_calls"]]
    assert "return a - b" in results[0]["content"] and "calc.py (2 lines)" in results[1]["content"]


def test_the_model_cannot_change_a_test_file(fake_model, run_agent, ws, test_runs):
    before = (ws / "tests" / "test_calc.py").read_text()
    diff = "--- a/tests/test_calc.py\n+++ b/tests/test_calc.py\n@@ -1 +1 @@\n-from calc import add\n+add = None\n"
    fake_model([[tool_call("apply_diff", path="tests/test_calc.py", diff=diff)], "Done."])

    _, messages = run_agent()

    assert (ws / "tests" / "test_calc.py").read_text() == before
    assert "is a test file" in messages[-2]["content"]
    assert test_runs == []


def test_stops_at_the_call_limit(fake_model, run_agent):
    fake_model([[tool_call("list_files")]] * 10)

    result, _ = run_agent(max_calls=3)

    assert (result.stop_reason, result.calls) == ("call limit reached", 3)


def test_stops_before_the_next_call_once_the_budget_is_spent(fake_model, run_agent):
    fake_model([[tool_call("list_files")]] * 10, cost=0.01)

    result, _ = run_agent(max_calls=10, max_cost=0.025)

    assert result.calls == 3
    assert result.stop_reason.startswith("budget reached")


def test_a_failed_model_call_ends_the_request_with_the_reason(fake_model, run_agent):
    fake_model([openrouter.OpenRouterError("HTTP 502: bad gateway")])

    result, _ = run_agent()

    assert (result.stop_reason, result.calls) == ("model call failed (HTTP 502: bad gateway)", 1)


@pytest.mark.parametrize("values,total", [
    ([3, 4], 7),
    ([0.5, 0.25], 0.75),
    ([3, None], None),  # one call did not report: the total is unknown, not too small
    ([], None),
])
def test_usage_total_is_unknown_when_any_call_did_not_report(values, total):
    assert agent._total(values) == total


@pytest.mark.parametrize("name,arguments,shown", [
    ("search_text", '{"pattern": "add", "path": "calc.py"}', "search_text('add' in calc.py)"),
    ("read_lines", '{"path": "calc.py", "start": 1, "end": 5}', "read_lines(calc.py:1-5)"),
    ("list_files", "{}", "list_files(.)"),
    ("apply_diff", '{"path": "calc.py", "diff": "--- a/calc.py"}', "apply_diff(calc.py)"),
    ("read_file", "not json", "read_file(?)"),
    ("read_file", "[1, 2]", "read_file(?)"),
])
def test_tool_calls_are_shown_without_the_diff_body_and_never_crash(name, arguments, shown):
    assert agent.describe_call(name, arguments) == shown
