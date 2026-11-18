"""Reading and writing files inside the workspace folder only."""

import fnmatch
from pathlib import Path

# One exclusion list for listing, searching and reading, so the model can never
# find or open a file through one tool that another tool would hide.
EXCLUDED_DIRS = {
    ".git",  # Git data
    ".venv", "venv", "env", "site-packages", "node_modules",  # dependencies
    "__pycache__", ".pytest_cache", ".mypy_cache", "build", "dist",  # generated files
    ".patchwork",  # generated: patchwork's own code index cache
}
EXCLUDED_DIR_PATTERNS = ["*.egg-info"]  # generated files
EXCLUDED_FILE_PATTERNS = [
    ".env", ".env.*", "*.pem", "*.key",  # secrets
    "*.pyc", "*.pyo",  # generated files
]


class WorkspaceError(Exception):
    """Raised when a path would leave the workspace."""


def resolve_path(workspace: Path, relative: str) -> Path:
    """Return the absolute path for a workspace file, refusing paths outside it."""
    root = workspace.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise WorkspaceError(f"'{relative}' is outside the workspace.")
    return target


def is_excluded(relative: str) -> bool:
    """True for secrets, Git data, dependencies and generated files."""
    parts = Path(relative).parts
    for folder in parts[:-1]:
        if folder in EXCLUDED_DIRS or any(fnmatch.fnmatch(folder, p) for p in EXCLUDED_DIR_PATTERNS):
            return True
    name = parts[-1] if parts else ""
    if name in EXCLUDED_DIRS or any(fnmatch.fnmatch(name, p) for p in EXCLUDED_DIR_PATTERNS):
        return True
    return any(fnmatch.fnmatch(name, p) for p in EXCLUDED_FILE_PATTERNS)


def list_files(workspace: Path, folder: str = ".") -> list[str]:
    """All non-excluded files under `folder`, as workspace-relative paths."""
    root = workspace.resolve()
    start = resolve_path(workspace, folder)
    files = []
    for path in sorted(start.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_file() and not is_excluded(relative):
            files.append(relative)
    return files


def has_python_files(workspace: Path) -> bool:
    """True once the demo program exists (any .py file outside tests/)."""
    return any(f.endswith(".py") and not f.startswith("tests/") for f in list_files(workspace))


def read_file(workspace: Path, relative: str) -> str:
    return resolve_path(workspace, relative).read_text()


def write_file(workspace: Path, relative: str, content: str) -> Path:
    target = resolve_path(workspace, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return target


def snapshot(workspace: Path) -> dict[str, str]:
    """The text of every non-excluded file, used to show what a session changed."""
    files = {}
    for relative in list_files(workspace):
        try:
            files[relative] = read_file(workspace, relative)
        except UnicodeDecodeError:
            continue
    return files
