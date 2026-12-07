"""The checks between the model and the workspace in tools.py: bad requests, paths outside
the workspace, stale or unapproved patches, test protection, test reuse and undo."""

import json

import pytest
from fakes import FIX_DIFF, PROGRAM
from patchwork import sandbox, tools

NEW_FILE_DIFF = "--- /dev/null\n+++ b/helpers.py\n@@ -0,0 +1 @@\n+X = 1\n"


def call(ctx, name: str, **arguments) -> str:
    return tools.run_tool(ctx, name, json.dumps(arguments))


@pytest.mark.parametrize("name,raw,error", [
    ("delete_everything", "{}", "unknown tool 'delete_everything'"),
    ("read_file", "{not json", "not valid JSON"),
    ("read_file", "[1]", "must be a JSON object"),
    ("read_file", "{}", "Missing or empty argument 'path'"),
    ("read_file", '{"path": ""}', "Missing or empty argument 'path'"),
    ("read_file", '{"path": 5}', "Missing or empty argument 'path'"),
    ("apply_diff", '{"path": "calc.py"}', "Missing or empty argument 'diff'"),
])
def test_bad_requests_come_back_to_the_model_as_errors(ctx, name, raw, error):
    result = tools.run_tool(ctx, name, raw)
    assert result.startswith("Error:") and error in result


@pytest.mark.parametrize("path,error", [
    ("../outside.py", "outside the workspace"),
    (".env", "is excluded"),
    (".git/config", "is excluded"),
    ("tests", "is not a file"),
    ("missing.py", "is not a file"),
])
def test_files_outside_the_workspace_or_excluded_cannot_be_read(ctx, ws, path, error):
    (ws.parent / "outside.py").write_text("OUTSIDE_VALUE = 1\n")
    (ws / ".env").write_text("OPENROUTER_API_KEY=sk-not-real\n")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("[remote]\nurl = git-remote-value\n")

    result = call(ctx, "read_file", path=path)

    assert result.startswith("Error:") and error in result
    assert not any(v in result for v in ("OUTSIDE_VALUE", "sk-not-real", "git-remote-value"))


def test_a_file_must_be_read_before_it_is_patched(ctx, ws, test_runs):
    result = call(ctx, "apply_diff", path="calc.py", diff=FIX_DIFF)

    assert "Read 'calc.py' with read_file or read_lines before changing it" in result
    assert (ws / "calc.py").read_text() == PROGRAM and test_runs == []


def test_a_patch_is_refused_if_the_file_changed_after_the_model_read_it(ctx, ws):
    call(ctx, "read_file", path="calc.py")
    (ws / "calc.py").write_text("def add(a, b):\n    return b - a\n")  # someone else edits it

    result = call(ctx, "apply_diff", path="calc.py", diff=FIX_DIFF)

    assert "changed since the model read it" in result
    assert (ws / "calc.py").read_text() == "def add(a, b):\n    return b - a\n"


@pytest.mark.parametrize("diff,error", [
    (FIX_DIFF.replace(" def add(a, b):", " def add(x, y):"), "Patch rejected"),  # context does not match
    (FIX_DIFF.replace("+++ b/calc.py", "+++ b/other.py"), "only 'calc.py' may be edited"),
    ("Here is the fix: return a + b", "Patch rejected"),
])
def test_a_bad_patch_leaves_the_file_unchanged_and_runs_no_tests(ctx, ws, test_runs, diff, error):
    call(ctx, "read_file", path="calc.py")

    result = call(ctx, "apply_diff", path="calc.py", diff=diff)

    assert error in result
    assert (ws / "calc.py").read_text() == PROGRAM and test_runs == []


def test_a_patch_the_user_rejects_is_not_applied(ctx, ws, test_runs):
    shown = []
    ctx.approve = lambda path, diff: shown.append(path) or False
    call(ctx, "read_file", path="calc.py")

    result = call(ctx, "apply_diff", path="calc.py", diff=FIX_DIFF)

    assert shown == ["calc.py"] and "The user rejected the patch" in result
    assert (ws / "calc.py").read_text() == PROGRAM and test_runs == []


@pytest.mark.parametrize("path", ["tests/test_calc.py", "tests/test_new.py", "./tests/../tests/test_calc.py"])
def test_files_under_tests_cannot_be_changed_or_created(ctx, ws, path):
    before = (ws / "tests" / "test_calc.py").read_text()

    result = call(ctx, "apply_diff", path=path, diff="--- /dev/null\n+++ b/x\n@@ -0,0 +1 @@\n+x\n")

    assert "is a test file" in result
    assert sorted(p.name for p in (ws / "tests").iterdir()) == ["test_calc.py"]
    assert (ws / "tests" / "test_calc.py").read_text() == before


def test_tests_changed_during_a_request_make_the_result_unverified(ctx, ws, test_runs):
    ctx.tests_hash = sandbox.tests_fingerprint(ws)
    (ws / "tests" / "test_calc.py").write_text("def test_add():\n    pass\n")

    result = tools.run_suite(ctx)

    assert result.status == "unverified" and "tests were modified" in result.reason
    assert test_runs == []


def test_run_tests_reuses_the_last_result_until_something_changes(ctx, ws, test_runs):
    call(ctx, "read_file", path="calc.py")
    call(ctx, "apply_diff", path="calc.py", diff=FIX_DIFF)
    assert len(test_runs) == 1

    assert call(ctx, "run_tests").startswith("Tests already ran after the last change")
    assert len(test_runs) == 1

    (ws / "notes.py").write_text("NOTE = 1\n")
    assert call(ctx, "run_tests").startswith("Test command:")
    assert len(test_runs) == 2


def test_undo_restores_edited_files_and_removes_created_ones(ctx, ws):
    ctx.begin_checkpoint()
    call(ctx, "read_file", path="calc.py")
    call(ctx, "apply_diff", path="calc.py", diff=FIX_DIFF)
    assert call(ctx, "apply_diff", path="helpers.py", diff=NEW_FILE_DIFF).startswith("Created helpers.py")

    undone = tools.undo_last_request(ctx)

    assert set(undone) == {"calc.py", "helpers.py"}
    assert (ws / "calc.py").read_text() == PROGRAM
    assert not (ws / "helpers.py").exists()
    assert "calc.py" not in ctx.read_hashes  # the model must read it again before the next patch


def test_undo_skips_requests_that_changed_nothing(ctx, ws):
    ctx.begin_checkpoint()
    call(ctx, "read_file", path="calc.py")
    call(ctx, "apply_diff", path="calc.py", diff=FIX_DIFF)
    ctx.begin_checkpoint()  # a later request that only read files

    assert set(tools.undo_last_request(ctx)) == {"calc.py"}
    assert tools.undo_last_request(ctx) is None


def test_read_file_refuses_long_files_and_points_to_read_lines(ctx, ws):
    (ws / "big.py").write_text("x = 1\n" * (tools.MAX_READ_FILE_LINES + 1))

    result = call(ctx, "read_file", path="big.py")

    assert result.startswith("Error:") and "read_lines" in result


@pytest.mark.parametrize("start,end,expected", [
    (2, 2, "(lines 2-2 of 2 in calc.py)"),
    (-5, 99, "(lines 1-2 of 2 in calc.py)"),  # clamped to the file
    (3, 9, "calc.py has only 2 lines."),
    ("one", 2, "Argument 'start' must be a whole number."),
])
def test_read_lines_clamps_the_range_to_the_file(ctx, start, end, expected):
    assert call(ctx, "read_lines", path="calc.py", start=start, end=end).endswith(expected)


def test_a_search_that_misses_lists_the_program_files_but_not_the_tests(ctx):
    result = call(ctx, "search_text", pattern="multiply")
    assert result == "No matches for 'multiply'. Program files: calc.py"
