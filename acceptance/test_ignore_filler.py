"""Acceptance test for the --ignore-filler feature request, on an input neither model ever saw.

Kept outside the workspace, prompts and search index. patchwork model-compare mounts it read-only
into the test sandbox and points PROGRAM_DIR at the saved version of the program being checked.
"""

import os
import subprocess
import sys
from pathlib import Path

PROGRAM = Path(os.environ.get("PROGRAM_DIR", ".")) / "wordstats.py"

INPUT = "The minion and THE evil man sat in a box.\nAn evil man pushed the minion.\n"

# Every line must match exactly, except the order of words tied in "Top 3 words":
# the request does not say how ties are ordered, so any order of tied words is accepted.
EXPECTED_LINES = [
    "Words: 16",
    "Lines: 2",
    "Characters: 73",
    "Unique words: 6",  # minion, evil, man, sat, box, pushed
    "Filler words skipped: 7",  # The, and, THE, in, a, An, the
    "Average word length: 3.44",  # unchanged: all 16 words, 55 letters
    "Words appearing exactly once: 3",  # sat, box, pushed
    "Top 3 words:",
]
EXPECTED_TOP = {"minion: 2", "evil: 2", "man: 2"}


def run_program(tmp_path: Path, *options: str) -> list[str]:
    text_file = tmp_path / "minion.txt"
    text_file.write_text(INPUT)
    result = subprocess.run(
        [sys.executable, str(PROGRAM), str(text_file), *options], capture_output=True, text=True, timeout=10
    )
    error = (result.stderr.strip().splitlines() or result.stdout.strip().splitlines() or ["no output"])[-1]
    assert result.returncode == 0, f"program could not run (exit {result.returncode}): {error}"
    return result.stdout.splitlines()


def test_ignore_filler_on_new_input(tmp_path):
    lines = run_program(tmp_path, "--ignore-filler")
    assert lines[: len(EXPECTED_LINES)] == EXPECTED_LINES
    top = [line.strip() for line in lines[len(EXPECTED_LINES) :]]
    assert set(top) == EXPECTED_TOP, f"top words were {top}"
