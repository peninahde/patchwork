"""Reading and writing files inside the workspace folder only."""

from pathlib import Path


class WorkspaceError(Exception):
    """Raised when a path would leave the workspace."""


def resolve_path(workspace: Path, relative: str) -> Path:
    """Return the absolute path for a workspace file, refusing paths outside it."""
    root = workspace.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise WorkspaceError(f"'{relative}' is outside the workspace.")
    return target


def find_program_file(workspace: Path) -> str | None:
    """Return the single Python file in the workspace, if there is exactly one."""
    files = sorted(p.name for p in workspace.glob("*.py"))
    return files[0] if len(files) == 1 else None


def read_file(workspace: Path, relative: str) -> str:
    return resolve_path(workspace, relative).read_text()


def write_file(workspace: Path, relative: str, content: str) -> Path:
    target = resolve_path(workspace, relative)
    target.write_text(content)
    return target
