"""The tools the model can call: their definitions, request checks and execution."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from patchwork import patches, sandbox, workspace

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a file in the workspace. Returns its content with line numbers "
                "(the numbers are for reference only and are not part of the file). "
                "You must read a file before changing it."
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
                "The file must have been read with read_file first. Files under tests/ cannot be changed. "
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


def _workspace_file(ctx: ToolContext, path: str) -> str:
    """Check the path stays inside the workspace and return it relative to the workspace."""
    try:
        target = workspace.resolve_path(ctx.ws, path)
    except workspace.WorkspaceError as exc:
        raise ToolError(str(exc)) from exc
    if not target.is_file():
        raise ToolError(f"'{path}' is not a file in the workspace.")
    return target.relative_to(ctx.ws.resolve()).as_posix()


def _clean_diff(diff: str) -> str:
    if "```" in diff:
        return patches.extract_diff(diff)
    return diff if diff.endswith("\n") else diff + "\n"


def read_file(ctx: ToolContext, args: dict) -> str:
    rel = _workspace_file(ctx, args["path"])
    content = workspace.read_file(ctx.ws, rel)
    ctx.read_hashes[rel] = patches.file_hash(content)
    return patches.with_line_numbers(content)


def _is_test_file(rel: str) -> bool:
    return rel == "tests" or rel.startswith("tests/")


def run_suite(ctx: ToolContext) -> sandbox.SuiteResult:
    """Run the full test suite, unless the tests changed since the request started."""
    if ctx.tests_hash is not None and sandbox.tests_fingerprint(ctx.ws) != ctx.tests_hash:
        result = sandbox.SuiteResult("unverified", ctx.test_timeout, reason="tests were modified during the run")
    else:
        result = sandbox.run_test_suite(ctx.ws, ctx.test_timeout)
    ctx.last_test = result
    if ctx.on_test is not None:
        ctx.on_test(result)
    return result


def run_tests(ctx: ToolContext, args: dict) -> str:
    return run_suite(ctx).for_model()


def apply_diff(ctx: ToolContext, args: dict) -> str:
    rel = _workspace_file(ctx, args["path"])
    if _is_test_file(rel):
        raise ToolError(f"'{rel}' is a test file. Tests cannot be changed; change the program instead.")
    if rel not in ctx.read_hashes:
        raise ToolError(f"Read '{rel}' with read_file before changing it.")
    expected_hash = ctx.read_hashes[rel]
    try:
        diff = _clean_diff(args["diff"])
        patches.apply_patch(ctx.ws, rel, diff, expected_hash, dry_run=True)
    except patches.PatchError as exc:
        raise ToolError(f"Patch rejected, {rel} unchanged: {exc}") from exc

    if ctx.approve is not None and not ctx.approve(rel, diff):
        raise ToolError(f"The user rejected the patch. {rel} unchanged.")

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
