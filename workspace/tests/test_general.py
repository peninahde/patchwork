"""General test: run the whole program on a file and check its full output."""

import subprocess
import sys
from pathlib import Path

PROGRAM = Path(__file__).resolve().parent.parent / "wordstats.py"

EXPECTED_OUTPUT = """Words: 6
Lines: 2
Characters: 23
Unique words: 5
Average word length: 2.83
Words appearing exactly once: 4
Top 3 words:
  the: 2
  cat: 1
  sat: 1
"""


def test_program_output_for_sample_file(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("the cat sat\non the mat\n")

    result = subprocess.run(
        [sys.executable, str(PROGRAM), str(sample)], capture_output=True, text=True, timeout=10
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == EXPECTED_OUTPUT
