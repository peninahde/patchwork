"""Diff extraction, new-file patches and the workspace boundary (patches.py, workspace.py)."""

import pytest
from fakes import FIX_DIFF, PROGRAM
from patchwork import patches, workspace


@pytest.mark.parametrize("reply", [
    f"Here is the fix:\n```diff\n{FIX_DIFF}```\nDone.",
    FIX_DIFF,
    "\n\n" + FIX_DIFF.rstrip("\n"),  # bare diff, no final newline
])
def test_extract_diff_finds_the_diff_in_a_reply(reply):
    assert patches.extract_diff(reply) == FIX_DIFF


def test_extract_diff_rejects_a_reply_with_no_diff():
    with pytest.raises(patches.PatchError, match="did not contain a diff"):
        patches.extract_diff("I changed a - b to a + b.")


def test_a_dry_run_checks_the_patch_without_writing(ws):
    expected = patches.file_hash(PROGRAM)
    assert patches.apply_patch(ws, "calc.py", FIX_DIFF, expected, dry_run=True) == PROGRAM
    assert (ws / "calc.py").read_text() == PROGRAM


def test_create_file_makes_folders_and_writes_the_new_file(ws):
    diff = "--- /dev/null\n+++ b/pkg/helpers.py\n@@ -0,0 +1,2 @@\n+X = 1\n+Y = 2\n"
    assert patches.create_file(ws, "pkg/helpers.py", diff) == "X = 1\nY = 2\n"
    assert (ws / "pkg" / "helpers.py").read_text() == "X = 1\nY = 2\n"


@pytest.mark.parametrize("filename,diff,error", [
    ("calc.py", "--- /dev/null\n+++ b/calc.py\n@@ -0,0 +1 @@\n+X = 1\n", "already exists"),
    ("new.py", "--- a/new.py\n+++ b/new.py\n@@ -1 +1 @@\n-a\n+b\n", "send a diff from '--- /dev/null'"),
    ("new.py", "--- /dev/null\n+++ b/other.py\n@@ -0,0 +1 @@\n+X = 1\n", "only 'new.py' may be edited"),
])
def test_create_file_refuses_unsafe_new_file_patches(ws, filename, diff, error):
    with pytest.raises(patches.PatchError, match=error):
        patches.create_file(ws, filename, diff)
    assert (ws / "calc.py").read_text() == PROGRAM


@pytest.mark.parametrize("path,excluded", [
    (".env", True),
    (".env.local", True),
    ("certs/server.pem", True),
    (".git/config", True),
    (".venv/lib/site.py", True),
    ("pkg.egg-info/PKG-INFO", True),
    ("src/__pycache__/calc.cpython-313.pyc", True),
    ("calc.py", False),
    ("tests/test_calc.py", False),
    ("environment.py", False),  # only the exact secret names, not anything starting with "env"
])
def test_exclusions_hide_secrets_git_data_and_generated_files(path, excluded):
    assert workspace.is_excluded(path) is excluded


def test_a_symlink_cannot_lead_out_of_the_workspace(ws, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret.txt").write_text("secret")
    (ws / "link").symlink_to(outside)

    with pytest.raises(workspace.WorkspaceError, match="outside the workspace"):
        workspace.resolve_path(ws, "link/secret.txt")
