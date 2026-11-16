"""Test for the requested change: a --top N option (default 3).

Usage: python test_top_option.py <path to wordstats.py>
Exits 0 if the change works, 1 otherwise.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ENTRY = re.compile(r"^\s+(\w+): (\d+)\s*$")


def top_entries(program: str, sample: Path, *extra: str) -> list[tuple[str, int]]:
    result = subprocess.run(
        [sys.executable, program, str(sample), *extra], capture_output=True, text=True, timeout=10
    )
    if result.returncode != 0:
        raise AssertionError(f"exit code {result.returncode}: {result.stderr.strip()}")
    return [(m.group(1), int(m.group(2))) for line in result.stdout.splitlines() if (m := ENTRY.match(line))]


def main() -> None:
    program = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "sample.txt"
        sample.write_text("the cat sat\non the mat\nthe dog sat\n")

        default = top_entries(program, sample)
        assert len(default) == 3, f"default should list 3 words, got {len(default)}"

        top2 = top_entries(program, sample, "--top", "2")
        assert len(top2) == 2, f"--top 2 should list 2 words, got {len(top2)}"
        assert top2[0] == ("the", 3), f"first entry should be the: 3, got {top2[0]}"
        assert top2[1] == ("sat", 2), f"second entry should be sat: 2, got {top2[1]}"

    print("top option test passed")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"top option test failed: {exc}")
        sys.exit(1)
