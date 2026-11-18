"""Exact text search with ripgrep, shared by the search_text tool and the lookup evaluation."""

import subprocess
from pathlib import Path


class TextSearchError(Exception):
    """ripgrep is missing or the pattern is invalid. The message is the reason."""


def ripgrep(ws: Path, pattern: str, files: list[str], ignore_case: bool = False) -> list[tuple[str, int, str]]:
    """Search exactly `files` (workspace-relative) for a regex. Returns (path, line number, line) per hit,
    sorted by path then line so the same search always gives the same order."""
    if not files:
        return []
    command = ["rg", "--no-config", "--line-number", "--no-heading", "--with-filename", "--color", "never",
               "--sort", "path"]
    if ignore_case:
        command.append("--ignore-case")
    command += ["-e", pattern, "--", *files]
    try:
        result = subprocess.run(command, cwd=ws, capture_output=True, text=True, timeout=30)
    except FileNotFoundError as exc:
        raise TextSearchError("ripgrep (rg) is not installed on this computer.") from exc
    if result.returncode == 1:
        return []
    if result.returncode != 0:
        raise TextSearchError(f"Search failed: {result.stderr.strip()}")
    hits = []
    for line in result.stdout.splitlines():
        path, number, text = line.split(":", 2)
        hits.append((path, int(number), text))
    return hits
