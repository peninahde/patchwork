"""Shared fixtures. Nothing here calls OpenRouter or Docker: the model is scripted and the
test sandbox is replaced, so the harness's own logic is tested on its own, in milliseconds."""

from pathlib import Path

import pytest
from fakes import PROGRAM, FakeModel
from patchwork import agent, openrouter, sandbox, tools


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    """A tiny workspace: one program file with a bug and one test file."""
    (tmp_path / "calc.py").write_text(PROGRAM)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_calc.py").write_text("from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    return tmp_path


@pytest.fixture
def ctx(ws: Path) -> tools.ToolContext:
    return tools.ToolContext(ws=ws, approve=None)


@pytest.fixture(autouse=True)
def test_runs(monkeypatch) -> list[Path]:
    """Replace the Docker sandbox: every suite run 'passes' and is recorded."""
    runs: list[Path] = []

    def fake_run_test_suite(ws: Path, timeout: int, *args, **kwargs) -> sandbox.SuiteResult:
        runs.append(ws)
        return sandbox.SuiteResult("passed", timeout, 0, passed=1, failed=0)

    monkeypatch.setattr(sandbox, "run_test_suite", fake_run_test_suite)
    return runs


@pytest.fixture
def fake_model(monkeypatch):
    """Install a FakeModel with the given script in place of the real OpenRouter call."""

    def install(replies: list, **kwargs) -> FakeModel:
        model = FakeModel(replies, **kwargs)
        monkeypatch.setattr(openrouter, "chat", model)
        return model

    return install


@pytest.fixture
def run_agent(ctx):
    """Run one request through the real tool loop. Returns (result, messages)."""

    def run(max_calls: int = 6, max_cost: float | None = None):
        messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]
        result = agent.run_request("fake/model", messages, "fix add", ctx, max_calls, lambda line: None, max_cost)
        return result, messages

    return run
