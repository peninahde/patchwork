"""Extracting, checking and applying unified diffs to one workspace file."""

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

from patchwork import workspace

DIFF_BLOCK = re.compile(r"```diff\s*\n(.*?)```", re.DOTALL)
TARGET_LINE = re.compile(r"^\+\+\+ (\S+)", re.MULTILINE)


class PatchError(Exception):
    """Raised when a patch is rejected. The message is the reason."""


def file_hash(content: str) -> str:
    """Fingerprint of the exact file content the model was shown."""
    return hashlib.sha256(content.encode()).hexdigest()


def with_line_numbers(content: str) -> str:
    """Show the file with line numbers so the model does not have to count."""
    return "\n".join(f"{i:4d} | {line}" for i, line in enumerate(content.splitlines(), 1))


def extract_diff(reply: str) -> str:
    """Return the diff from a ```diff block, or the reply itself if it is a bare diff."""
    match = DIFF_BLOCK.search(reply)
    if match:
        text = match.group(1)
    elif reply.lstrip().startswith("---"):
        text = reply.strip()
    else:
        raise PatchError("Reply did not contain a diff.")
    return text if text.endswith("\n") else text + "\n"


def _strip_level(patch: str) -> int:
    """Use -p1 for a/ b/ style paths, -p0 for bare file names."""
    targets = TARGET_LINE.findall(patch)
    return 1 if targets and all(t.startswith("b/") for t in targets) else 0


def _check_targets(patch: str, filename: str) -> None:
    """The patch may only change the one program file."""
    targets = TARGET_LINE.findall(patch)
    if not targets:
        raise PatchError("Patch has no '+++' file header.")
    for target in targets:
        name = target[2:] if target.startswith("b/") else target
        if name != filename:
            raise PatchError(f"Patch changes '{name}', but only '{filename}' may be edited.")


def _git_apply(folder: Path, patch_file: Path, strip: int, check_only: bool) -> None:
    args = ["git", "apply", "--recount", f"-p{strip}", str(patch_file)]
    if check_only:
        args.insert(2, "--check")
    result = subprocess.run(args, cwd=folder, capture_output=True, text=True)
    if result.returncode != 0:
        raise PatchError(result.stderr.strip() or "git apply failed.")


def apply_patch(ws: Path, filename: str, patch: str, expected_hash: str, dry_run: bool = False) -> str:
    """Run both checks, then apply the patch. Returns the new file content.

    Check 1: the file still matches the version the model read (same hash).
    Check 2: the whole patch applies (git apply --check).
    If either fails, PatchError is raised and the workspace file is untouched.
    """
    _check_targets(patch, filename)
    path = workspace.resolve_path(ws, filename)
    current = path.read_text()

    if file_hash(current) != expected_hash:
        raise PatchError(f"{filename} changed since the model read it.")

    strip = _strip_level(patch)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / filename).parent.mkdir(parents=True, exist_ok=True)
        (tmp_dir / filename).write_text(current)
        patch_file = tmp_dir / "change.diff"
        patch_file.write_text(patch)

        _git_apply(tmp_dir, patch_file, strip, check_only=True)
        if dry_run:
            return current
        _git_apply(tmp_dir, patch_file, strip, check_only=False)
        new_content = (tmp_dir / filename).read_text()

    path.write_text(new_content)
    return new_content


def is_new_file_patch(patch: str) -> bool:
    """A diff whose old side is /dev/null creates a new file."""
    return re.search(r"^--- /dev/null\s*$", patch, re.MULTILINE) is not None


def create_file(ws: Path, filename: str, patch: str, dry_run: bool = False) -> str:
    """Create a new workspace file from a '--- /dev/null' diff. Returns its content.

    The same checks apply: only this file may be named, the file must not exist yet,
    and the whole patch must apply (git apply --check) before anything is written.
    """
    if not is_new_file_patch(patch):
        raise PatchError(f"'{filename}' does not exist. To create it, send a diff from '--- /dev/null'.")
    _check_targets(patch, filename)
    path = workspace.resolve_path(ws, filename)
    if path.exists():
        raise PatchError(f"'{filename}' already exists.")

    strip = _strip_level(patch)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        patch_file = tmp_dir / "change.diff"
        patch_file.write_text(patch)
        _git_apply(tmp_dir, patch_file, strip, check_only=True)
        if dry_run:
            return ""
        _git_apply(tmp_dir, patch_file, strip, check_only=False)
        content = (tmp_dir / filename).read_text()

    workspace.write_file(ws, filename, content)
    return content
