"""The tools the model can call: their definitions, request checks and execution."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from patchwork import codeindex, patches, sandbox, textsearch, workspace

MAX_READ_FILE_LINES = 150  # read_file only returns whole files up to this size
MAX_READ_LINES = 120  # read_lines returns at most this many lines per call
MAX_SEARCH_HITS = 50
MAX_LINE_LENGTH = 200

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                f"Read a whole file of at most {MAX_READ_FILE_LINES} lines. Returns its content with line numbers "
                "(the numbers are for reference only and are not part of the file). "
                "For larger files, locate code with search_text and read it with read_lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to the workspace."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_diff",
            "description": (
                "Change a file by applying a unified diff. Use '--- a/<path>' and '+++ b/<path>' headers "
                "and @@ hunks with 3 unchanged context lines copied exactly from the file. "
                "An existing file must have been read (read_file or read_lines) first. To create a new file, "
                "send a diff from '--- /dev/null' to '+++ b/<path>' with every line added. "
                "Files under tests/ cannot be changed. "
                "After a successful patch the full test suite runs and its result is included."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to the workspace."},
                    "diff": {"type": "string", "description": "The unified diff to apply."},
                },
                "required": ["path", "diff"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run the full unit test suite in an isolated sandbox. "
                "Returns the test command, its exit status, pass/fail counts and the test output."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the files in the workspace (or one folder of it) with their line counts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "description": "Folder relative to the workspace. Default: all."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_lines",
            "description": (
                f"Read lines start..end (1-based, inclusive) of a workspace file, at most {MAX_READ_LINES} lines. "
                "Returns them with line numbers (for reference only, not part of the file). "
                "Counts as reading the file for apply_diff."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to the workspace."},
                    "start": {"type": "integer", "description": "First line to read (1-based)."},
                    "end": {"type": "integer", "description": "Last line to read (inclusive)."},
                },
                "required": ["path", "start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": (
                "Search workspace files for a regular expression. Returns one line per hit as "
                "path:line_number:matching_line."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search for."},
                    "path": {"type": "string", "description": "Limit the search to this file or folder."},
                    "ignore_case": {"type": "boolean", "description": "Match regardless of case."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": (
                "Find program code by meaning (local embedding search over functions and top-level blocks). "
                "Use it when you do not know the exact names to search for. Returns path:start-end, the name "
                "and a similarity score per result; read the lines with read_lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What the code does, in plain words."},
                    "top_k": {"type": "integer", "description": "How many results (1-10, default 5)."},
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_NAMES = [schema["function"]["name"] for schema in TOOL_SCHEMAS]


@dataclass
class ToolContext:
    """What the tools need: the workspace, what the model has read, and how patches are approved."""

    ws: Path
    approve: Callable[[str, str], bool] | None  # None means automatic edits
    read_hashes: dict[str, str] = field(default_factory=dict)
    test_timeout: int = 30
    on_test: Callable[[sandbox.SuiteResult], None] | None = None  # prints each test run
    tests_hash: str | None = None  # fingerprint of tests/ at the start of the request
    last_test: sandbox.SuiteResult | None = None
    last_tested_hash: str | None = None
    # One checkpoint per request: {file: content before the request changed it, or None if it was created}.
    checkpoints: list[dict[str, str | None]] = field(default_factory=list)

    def begin_checkpoint(self) -> None:
        self.checkpoints.append({})

    def record_original(self, rel: str, content: str | None) -> None:
        """Remember a file's content the first time this request changes it."""
        if not self.checkpoints:
            self.begin_checkpoint()
        self.checkpoints[-1].setdefault(rel, content)


def undo_last_request(ctx: ToolContext) -> dict[str, str | None] | None:
    """Put back every file the most recent changing request touched. Returns that checkpoint, or None."""
    while ctx.checkpoints and not ctx.checkpoints[-1]:
        ctx.checkpoints.pop()  # requests that changed nothing
    if not ctx.checkpoints:
        return None
    checkpoint = ctx.checkpoints.pop()
    for rel, original in checkpoint.items():
        path = workspace.resolve_path(ctx.ws, rel)
        if original is None:
            path.unlink(missing_ok=True)  # the request created this file
        else:
            path.write_text(original)
        ctx.read_hashes.pop(rel, None)  # the model must read it again before patching
    return checkpoint


class ToolError(Exception):
    """A rejected tool request. The message is sent back to the model."""


def _parse_arguments(raw: str, required: list[str]) -> dict:
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise ToolError(f"Arguments are not valid JSON: {exc}") from exc
    if not isinstance(args, dict):
        raise ToolError("Arguments must be a JSON object.")
    for name in required:
        if not isinstance(args.get(name), str) or not args[name]:
            raise ToolError(f"Missing or empty argument '{name}'.")
    return args


def _workspace_path(ctx: ToolContext, path: str) -> tuple[Path, str]:
    """Check the path stays inside the workspace and is not excluded. Returns (absolute, relative)."""
    try:
        target = workspace.resolve_path(ctx.ws, path)
    except workspace.WorkspaceError as exc:
        raise ToolError(str(exc)) from exc
    rel = target.relative_to(ctx.ws.resolve()).as_posix()
    if workspace.is_excluded(rel):
        raise ToolError(f"'{path}' is excluded (secrets, Git data, dependencies and generated files).")
    return target, rel


def _workspace_file(ctx: ToolContext, path: str) -> str:
    """An existing, non-excluded workspace file, relative to the workspace."""
    target, rel = _workspace_path(ctx, path)
    if not target.is_file():
        raise ToolError(f"'{path}' is not a file in the workspace.")
    return rel


def _clean_diff(diff: str) -> str:
    if "```" in diff:
        return patches.extract_diff(diff)
    return diff if diff.endswith("\n") else diff + "\n"


def read_file(ctx: ToolContext, args: dict) -> str:
    rel = _workspace_file(ctx, args["path"])
    content = workspace.read_file(ctx.ws, rel)
    line_count = len(content.splitlines())
    if line_count > MAX_READ_FILE_LINES:
        raise ToolError(
            f"'{rel}' has {line_count} lines; read_file only returns files of up to {MAX_READ_FILE_LINES} lines. "
            f"Use search_text to find the relevant part, then read_lines (up to {MAX_READ_LINES} lines per call)."
        )
    ctx.read_hashes[rel] = patches.file_hash(content)
    return patches.with_line_numbers(content)


def _as_int(value, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"Argument '{name}' must be a whole number.") from exc


def read_lines(ctx: ToolContext, args: dict) -> str:
    rel = _workspace_file(ctx, args["path"])
    content = workspace.read_file(ctx.ws, rel)
    ctx.read_hashes[rel] = patches.file_hash(content)  # the whole file is fingerprinted
    lines = content.splitlines()
    start = max(1, _as_int(args.get("start"), "start"))
    end = min(len(lines), _as_int(args.get("end"), "end"), start + MAX_READ_LINES - 1)
    if start > len(lines):
        return f"{rel} has only {len(lines)} lines."
    numbered = "\n".join(f"{i:4d} | {lines[i - 1]}" for i in range(start, end + 1))
    return f"{numbered}\n(lines {start}-{end} of {len(lines)} in {rel})"


def list_files(ctx: ToolContext, args: dict) -> str:
    folder = args.get("folder") or "."
    _, rel = _workspace_path(ctx, folder)
    try:
        files = workspace.list_files(ctx.ws, folder)
    except FileNotFoundError:
        raise ToolError(f"'{folder}' is not a folder in the workspace.")
    if not files:
        return "No files."
    rows = []
    for name in files:
        try:
            count = len(workspace.read_file(ctx.ws, name).splitlines())
            rows.append(f"{name} ({count} lines)")
        except UnicodeDecodeError:
            rows.append(f"{name} (binary)")
    return "\n".join(rows)


def search_text(ctx: ToolContext, args: dict) -> str:
    """ripgrep over exactly the files list_files allows, so exclusions always apply."""
    scope = args.get("path") or "."
    _, rel = _workspace_path(ctx, scope)
    if (ctx.ws / rel).is_file():
        files = [rel]
    else:
        files = workspace.list_files(ctx.ws, scope)
    if not files:
        return "No files to search."
    try:
        found = textsearch.ripgrep(ctx.ws, args["pattern"], files, bool(args.get("ignore_case")))
    except textsearch.TextSearchError as exc:
        raise ToolError(str(exc)) from exc
    if not found:
        # Save the model a call: when a search misses, show what the project contains.
        listing = ", ".join(f for f in workspace.list_files(ctx.ws) if not f.startswith("tests/"))
        return f"No matches for {args['pattern']!r}. Program files: {listing}"
    hits = []
    for path, number, text in found:
        if len(text) > MAX_LINE_LENGTH:
            text = text[:MAX_LINE_LENGTH] + "..."
        hits.append(f"{path}:{number}:{text}")
    shown = hits[:MAX_SEARCH_HITS]
    if len(hits) > MAX_SEARCH_HITS:
        shown.append(f"... {len(hits) - MAX_SEARCH_HITS} more hits not shown; narrow the search.")
    return "\n".join(shown)


def search_code(ctx: ToolContext, args: dict) -> str:
    """Embedding search. The index is refreshed first, so results always match the current files."""
    try:
        top_k = min(10, max(1, int(args.get("top_k") or 5)))
    except (TypeError, ValueError) as exc:
        raise ToolError("Argument 'top_k' must be a whole number.") from exc
    try:
        index = codeindex.CodeIndex(ctx.ws)
        report = index.refresh()
        results = index.search(args["query"], top_k)
    except (ImportError, OSError) as exc:
        raise ToolError(f"Code search is unavailable: {exc}") from exc
    if not results:
        return "No indexed code."
    lines = [f"{chunk.location()}  {chunk.name} ({chunk.kind})  score {score:.3f}" for chunk, score in results]
    if report.summary() != "index up to date":
        lines.append(f"({report.summary()})")
    return "\n".join(lines)


def _is_test_file(rel: str) -> bool:
    return rel == "tests" or rel.startswith("tests/")


def _program_fingerprint(ctx: ToolContext) -> str:
    """Hash of every workspace file, to know whether anything changed since the last test run."""
    return patches.file_hash("".join(f"{k}\0{v}\0" for k, v in sorted(workspace.snapshot(ctx.ws).items())))


def run_suite(ctx: ToolContext) -> sandbox.SuiteResult:
    """Run the full test suite, unless the tests changed since the request started."""
    if ctx.tests_hash is not None and sandbox.tests_fingerprint(ctx.ws) != ctx.tests_hash:
        result = sandbox.SuiteResult("unverified", ctx.test_timeout, reason="tests were modified during the run")
    else:
        result = sandbox.run_test_suite(ctx.ws, ctx.test_timeout)
    ctx.last_test = result
    ctx.last_tested_hash = _program_fingerprint(ctx)
    if ctx.on_test is not None:
        ctx.on_test(result)
    return result


def run_tests(ctx: ToolContext, args: dict) -> str:
    # The suite already ran after the last patch and nothing changed since: reuse that result.
    if ctx.last_test is not None and ctx.last_tested_hash == _program_fingerprint(ctx):
        return "Tests already ran after the last change and nothing changed since:\n" + ctx.last_test.for_model()
    return run_suite(ctx).for_model()


def _create_file(ctx: ToolContext, rel: str, diff: str) -> str:
    try:
        patches.create_file(ctx.ws, rel, diff, dry_run=True)
    except patches.PatchError as exc:
        raise ToolError(f"File not created: {exc}") from exc
    if ctx.approve is not None and not ctx.approve(rel, diff):
        raise ToolError(f"The user rejected the patch. {rel} not created.")
    ctx.record_original(rel, None)
    try:
        content = patches.create_file(ctx.ws, rel, diff)
    except patches.PatchError as exc:
        raise ToolError(f"File not created: {exc}") from exc
    ctx.read_hashes[rel] = patches.file_hash(content)
    tests = run_suite(ctx)
    return f"Created {rel} ({len(content.splitlines())} lines).\n\n{tests.for_model()}"


def apply_diff(ctx: ToolContext, args: dict) -> str:
    target, rel = _workspace_path(ctx, args["path"])
    if _is_test_file(rel):
        raise ToolError(f"'{rel}' is a test file. Tests cannot be changed; change the program instead.")
    if not target.exists():
        return _create_file(ctx, rel, _clean_diff(args["diff"]))
    if not target.is_file():
        raise ToolError(f"'{rel}' is not a file in the workspace.")
    if rel not in ctx.read_hashes:
        raise ToolError(f"Read '{rel}' with read_file or read_lines before changing it.")
    expected_hash = ctx.read_hashes[rel]
    try:
        diff = _clean_diff(args["diff"])
        patches.apply_patch(ctx.ws, rel, diff, expected_hash, dry_run=True)
    except patches.PatchError as exc:
        raise ToolError(f"Patch rejected, {rel} unchanged: {exc}") from exc

    if ctx.approve is not None and not ctx.approve(rel, diff):
        raise ToolError(f"The user rejected the patch. {rel} unchanged.")

    ctx.record_original(rel, workspace.read_file(ctx.ws, rel))
    try:
        new_content = patches.apply_patch(ctx.ws, rel, diff, expected_hash)
    except patches.PatchError as exc:
        raise ToolError(f"Patch rejected, {rel} unchanged: {exc}") from exc
    ctx.read_hashes[rel] = patches.file_hash(new_content)
    tests = run_suite(ctx)
    return f"Patch applied. {rel} now has {len(new_content.splitlines())} lines.\n\n{tests.for_model()}"


HANDLERS = {
    "read_file": (read_file, ["path"]),
    "apply_diff": (apply_diff, ["path", "diff"]),
    "run_tests": (run_tests, []),
    "list_files": (list_files, []),
    "read_lines": (read_lines, ["path"]),
    "search_text": (search_text, ["pattern"]),
    "search_code": (search_code, ["query"]),
}


def run_tool(ctx: ToolContext, name: str, raw_arguments: str) -> str:
    """Check a tool request, run it, and return the result text for the model."""
    if name not in HANDLERS:
        return f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOL_NAMES)}."
    handler, required = HANDLERS[name]
    try:
        args = _parse_arguments(raw_arguments, required)
        return handler(ctx, args)
    except ToolError as exc:
        return f"Error: {exc}"
