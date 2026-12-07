"""How a test run is classified (passed, failed or unverified) from pytest's exit status and
JUnit report, without Docker: ensure_ready and run_command are replaced."""

from pathlib import Path

import pytest
from patchwork import sandbox
from patchwork.sandbox import (
    run_test_suite,  # the real one; conftest replaces sandbox.run_test_suite
)

TWO_PASS_TWO_FAIL = """<testsuites><testsuite>
<testcase classname="tests.test_calc" name="test_add"/>
<testcase classname="tests.test_calc" name="test_sub"/>
<testcase classname="tests.test_calc" name="test_mul"><failure message="assert 6 == 5"/></testcase>
<testcase classname="tests.test_calc" name="test_div"><error message="ZeroDivisionError"/></testcase>
<testcase classname="tests.test_calc" name="test_later"><skipped/></testcase>
</testsuite></testsuites>"""
ALL_PASS = '<testsuites><testsuite><testcase classname="t" name="a"/></testsuite></testsuites>'
NO_CASES = "<testsuites><testsuite/></testsuites>"


@pytest.fixture
def docker(monkeypatch):
    """Fake Docker. Set .code, .report (XML text or None), .timed_out, .output; .copies records
    the files that reached the sandbox copy of the workspace."""

    class Docker:
        def __init__(self):
            self.code, self.report, self.timed_out, self.output = 0, ALL_PASS, False, ""
            self.copies: list[list[str]] = []

        def run_command(self, copy: Path, command, timeout, report_dir: Path, *args):
            self.copies.append(sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()))
            if self.report is not None:
                (report_dir / "report.xml").write_text(self.report)
            return self.code, self.output, self.timed_out

    fake = Docker()
    monkeypatch.setattr(sandbox, "ensure_ready", lambda: Path("/deps"))
    monkeypatch.setattr(sandbox, "run_command", fake.run_command)
    return fake


def test_failures_and_errors_both_count_as_failed_and_skips_count_as_neither(ws, docker):
    docker.code, docker.report = 1, TWO_PASS_TWO_FAIL

    result = run_test_suite(ws, 30)

    assert (result.status, result.passed, result.failed) == ("failed", 2, 2)
    assert result.failures == [("tests.test_calc::test_mul", "assert 6 == 5"),
                               ("tests.test_calc::test_div", "ZeroDivisionError")]


def test_a_clean_run_passes(ws, docker):
    result = run_test_suite(ws, 30)
    assert (result.status, result.passed, result.failed) == ("passed", 1, 0)


@pytest.mark.parametrize("code,report,timed_out,reason", [
    (0, ALL_PASS, True, "tests timed out after 30s"),
    (127, None, False, "test command could not run: python: not found"),
    (5, None, False, "no tests ran"),
    (0, NO_CASES, False, "no tests ran"),
    (2, None, False, "test command could not run (exit status 2): python: not found"),
])
def test_runs_that_prove_nothing_are_unverified_not_passed(ws, docker, code, report, timed_out, reason):
    docker.code, docker.report, docker.timed_out, docker.output = code, report, timed_out, "python: not found"

    result = run_test_suite(ws, 30)

    assert (result.status, result.reason) == ("unverified", reason)


def test_no_docker_means_unverified(ws, docker, monkeypatch):
    def not_running():
        raise sandbox.SandboxError("Docker is not running")

    monkeypatch.setattr(sandbox, "ensure_ready", not_running)

    result = run_test_suite(ws, 30)

    assert (result.status, result.reason) == ("unverified", "test command could not run: Docker is not running")
    assert docker.copies == []


def test_secrets_and_git_data_never_reach_the_sandbox(ws, docker):
    (ws / ".env").write_text("OPENROUTER_API_KEY=sk-not-real\n")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("[core]\n")

    run_test_suite(ws, 30)

    assert docker.copies == [["calc.py", "tests/test_calc.py"]]


def test_the_tests_fingerprint_changes_with_any_test_file_but_not_program_files(ws):
    before = sandbox.tests_fingerprint(ws)
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    assert sandbox.tests_fingerprint(ws) == before

    (ws / "tests" / "conftest.py").write_text("")
    assert sandbox.tests_fingerprint(ws) != before
