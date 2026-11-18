"""patchwork command-line interface."""

import json
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table

from patchwork import agent, codeindex, openrouter, patches, sandbox, textsearch, tools, tracing, workspace

console = Console()
app = typer.Typer(
    help="patchwork: a terminal coding assistant that writes code in your workspace folder.",
    add_completion=False,
)

MAX_ATTEMPTS = 3  # first try + 2 retries

SYSTEM_PROMPT = """You are the code writer inside patchwork, a coding assistant.
You work on one Python source file in the user's workspace.
The file must run with `python <filename>.py` and use only the Python standard library.
Each request says which reply format to use.

WHOLE FILE format: the complete file and nothing else.
FILE: <filename>.py
```python
<entire file content>
```

DIFF format: only a unified diff of the change and nothing else.
```diff
--- a/<filename>.py
+++ b/<filename>.py
@@ -<old start>,<old count> +<new start>,<new count> @@
 <unchanged context line>
-<removed line>
+<added line>
```
Include 3 unchanged context lines around each change, copied exactly from the file.
Line numbers shown with the file are for reference only and are not part of the file."""

FILE_PATTERN = re.compile(r"^FILE:\s*(\S+)\s*$", re.MULTILINE)
CODE_PATTERN = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


@dataclass
class EditResult:
    ok: bool
    reason: str
    attempts: int
    output_tokens: int | None
    cost: float | None
    elapsed: float
    reasoning_tokens: int | None = None
    providers: str | None = None


def parse_whole_reply(reply: str) -> tuple[str, str]:
    """Extract the filename and file content from a WHOLE FILE reply."""
    file_match = FILE_PATTERN.search(reply)
    code_match = CODE_PATTERN.search(reply)
    if not file_match or not code_match:
        raise ValueError("Reply did not contain a FILE line and a code block.")
    return file_match.group(1), code_match.group(1)


def build_message(request: str, ws: Path, current_file: str | None, mode: str) -> tuple[str, str | None]:
    """Build the user message. Returns the message and the hash of the file the model is shown."""
    if current_file is None:
        return f"Request: {request}\n\nReply in WHOLE FILE format.", None
    content = workspace.read_file(ws, current_file)
    if mode == "diff":
        message = (
            f"Current file {current_file}:\n{patches.with_line_numbers(content)}\n\n"
            f"Request: {request}\n\nReply in DIFF format."
        )
    else:
        message = (
            f"Current file {current_file}:\n```python\n{content}```\n\n"
            f"Request: {request}\n\nReply in WHOLE FILE format."
        )
    return message, patches.file_hash(content)


def show_patch(patch: str) -> None:
    console.print(Syntax(patch, "diff", theme="ansi_dark"))


def run_edit(
    model: str,
    messages: list[dict],
    ws: Path,
    current_file: str | None,
    request: str,
    mode: str,
    confirm: Callable[[str], bool],
) -> tuple[EditResult, str | None]:
    """Ask the model for one change, retrying unusable replies. Returns the result and the file written."""
    message, expected_hash = build_message(request, ws, current_file, mode)
    messages.append({"role": "user", "content": message})

    tokens: list[int | None] = []
    costs: list[float | None] = []
    reasoning: list[int | None] = []
    providers: list[str] = []
    elapsed = 0.0
    reason = ""

    def result(ok: bool, why: str, attempt: int) -> EditResult:
        total_tokens = None if not tokens or None in tokens else sum(tokens)
        total_cost = None if not costs or None in costs else sum(costs)
        total_reasoning = None if not reasoning or None in reasoning else sum(reasoning)
        provider_names = ", ".join(dict.fromkeys(providers)) or None
        return EditResult(
            ok, why, attempt, total_tokens, total_cost, elapsed, total_reasoning, provider_names
        )

    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.perf_counter()
        try:
            with console.status(f"Waiting for the model (attempt {attempt})..."):
                reply = openrouter.chat(model, messages)
        except openrouter.OpenRouterError as exc:
            elapsed += time.perf_counter() - start
            return result(False, f"Model call failed: {exc}", attempt), None
        tokens.append(reply.output_tokens)
        costs.append(reply.cost)
        reasoning.append(reply.reasoning_tokens)
        if reply.provider:
            providers.append(reply.provider)
        messages.append({"role": "assistant", "content": reply.text})

        patch = None
        try:
            if mode == "diff" and current_file is not None:
                patch = patches.extract_diff(reply.text)
                patches.apply_patch(ws, current_file, patch, expected_hash, dry_run=True)
            else:
                filename, content = parse_whole_reply(reply.text)
                if current_file and filename != current_file:
                    raise ValueError(f"Model returned '{filename}' but the program file is '{current_file}'.")
                workspace.resolve_path(ws, filename)
        except (patches.PatchError, ValueError, workspace.WorkspaceError) as exc:
            elapsed += time.perf_counter() - start
            reason = str(exc)
            if patch is not None:
                console.print(f"[yellow]Rejected diff from attempt {attempt}:[/yellow]")
                show_patch(patch)
            if attempt < MAX_ATTEMPTS:
                console.print(f"[yellow]Attempt {attempt} unusable: {reason} Retrying.[/yellow]")
                messages.append(
                    {"role": "user", "content": f"That reply could not be used: {reason}\nSend a corrected reply."}
                )
            continue
        elapsed += time.perf_counter() - start
        break
    else:
        return result(False, f"No usable reply after {MAX_ATTEMPTS} attempts: {reason}", MAX_ATTEMPTS), None

    if mode == "diff" and current_file is not None:
        if not confirm(patch):
            return result(False, "Patch rejected by the user.", attempt), None
        try:
            patches.apply_patch(ws, current_file, patch, expected_hash)
        except patches.PatchError as exc:
            return result(False, str(exc), attempt), None
        return result(True, "Patch applied.", attempt), current_file

    workspace.write_file(ws, filename, content)
    return result(True, "File written.", attempt), filename


def ask_to_apply(patch: str) -> bool:
    show_patch(patch)
    return Confirm.ask("Apply this patch?")


def print_test_run(result: sandbox.SuiteResult) -> None:
    """Print the command, the counts and every failing test with its message."""
    console.print(f"  tests: {result.command}  (timeout {result.timeout}s, docker sandbox, no network)")
    if result.status == "unverified":
        console.print(f"         [yellow]UNVERIFIED: {result.reason}[/yellow]")
        return
    color = "green" if result.status == "passed" else "red"
    console.print(f"         [{color}]{result.passed} passed, {result.failed} failed[/{color}]")
    for name, message in result.failures:
        console.print(f"         [red]FAILED {name}: {message}[/red]")


def approve_patch(path: str, patch: str) -> bool:
    """Approval step for the apply_diff tool."""
    console.print(f"The model wants to change [bold]{path}[/bold]:")
    return ask_to_apply(patch)


def apply_patch_file(ws: Path, patch_path: str) -> None:
    """Handle '/apply <file>': run a patch file through the same checks."""
    try:
        patch = Path(patch_path).read_text()
    except OSError as exc:
        console.print(f"[red]Cannot read patch: {exc}[/red]")
        return
    targets = patches.TARGET_LINE.findall(patch)
    if not targets:
        console.print("[red]Patch has no '+++' file header.[/red]\n")
        return
    target = targets[0].removeprefix("b/")
    try:
        expected_hash = patches.file_hash(workspace.read_file(ws, target))
    except (OSError, workspace.WorkspaceError) as exc:
        console.print(f"[red]Cannot patch {target}: {exc}[/red]\n")
        return
    if not ask_to_apply(patch):
        console.print("Patch not applied.\n")
        return
    try:
        patches.apply_patch(ws, target, patch, expected_hash)
    except patches.PatchError as exc:
        console.print(f"[red]Patch rejected, {target} unchanged: {exc}[/red]\n")
        return
    console.print(f"[green]Patched {target}[/green]\n")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    workspace_dir: Path = typer.Option(
        Path("."), "--workspace", "-w", help="Workspace folder the model may change."
    ),
    model: str = typer.Option(
        None, "--model", "-m", help="OpenRouter model ID, e.g. deepseek/deepseek-v4.1-flash-1017."
    ),
    auto: bool = typer.Option(False, "--auto", help="Apply patches without asking for approval."),
    max_calls: int = typer.Option(10, "--max-calls", help="Maximum model calls per request."),
    test_timeout: int = typer.Option(30, "--test-timeout", help="Seconds before a test run is stopped."),
) -> None:
    """Start patchwork in a workspace folder and type what you want to build or change.

    Inside the session, '/apply <patch file>' runs a patch file through the same checks.
    """
    load_dotenv(find_dotenv(usecwd=True))
    if ctx.invoked_subcommand is not None:
        return

    if max_calls < 1 or test_timeout < 1:
        console.print("[red]--max-calls and --test-timeout must be at least 1.[/red]")
        raise typer.Exit(1)

    ws = workspace_dir.resolve()
    if not ws.is_dir():
        console.print(f"[red]Workspace folder not found: {ws}[/red]")
        raise typer.Exit(1)

    if not model:
        model = Prompt.ask("Model (OpenRouter ID)")

    tracing_status = tracing.start()
    console.print(
        Panel(
            f"[bold]patchwork[/bold]\nmodel: {model}\nworkspace: {ws}\n"
            f"patches: {'automatic' if auto else 'approve each'}\n"
            f"model call limit: {max_calls} per request\n"
            f"tests: {sandbox.COMMAND_TEXT}\n"
            f"test timeout: {test_timeout}s (docker sandbox, no network)\ntracing: {tracing_status}",
            title="patchwork",
            expand=False,
        )
    )
    console.print("Type a request, '/apply <patch file>', or 'exit' to quit.\n")

    tool_ctx = tools.ToolContext(
        ws=ws, approve=None if auto else approve_patch, test_timeout=test_timeout, on_test=print_test_run
    )
    agent_messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]
    has_program = workspace.has_python_files(ws)

    while True:
        request = Prompt.ask("[bold cyan]request[/bold cyan]").strip()
        if request.lower() in {"exit", "quit"}:
            break
        if not request:
            continue
        if request.startswith("/apply "):
            apply_patch_file(ws, request.removeprefix("/apply ").strip())
            continue

        if not has_program:
            # No program yet: create it as one whole file.
            create_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            outcome, written = run_edit(model, create_messages, ws, None, request, "whole", ask_to_apply)
            if not outcome.ok:
                console.print(f"[red]No file written: {outcome.reason}[/red]\n")
                continue
            has_program = True
            console.print(f"[green]{outcome.reason} {written}[/green]\n")
            continue

        result = agent.run_request(model, agent_messages, request, tool_ctx, max_calls, console.print)
        if result.final_text:
            console.print(f"\n[bold]model:[/bold] {result.final_text}")
        console.print(f"[bold]Model calls: {result.calls} / {result.limit} (stopped: {result.stop_reason})[/bold]")
        if result.tests is None:
            console.print("[bold]Tests: not run (no edit made)[/bold]\n")
        else:
            color = {"passed": "green", "failed": "red"}.get(result.tests.status, "yellow")
            console.print(f"[bold {color}]Tests: {result.tests.summary()}[/bold {color}]\n")


DEFAULT_REQUEST = (
    "Add a --top N command-line option that sets how many most common words are printed "
    "(default 3). Keep the existing output format."
)


def run_change_test(test: Path, ws: Path, file_name: str) -> tuple[str, str]:
    """Run the change's test script on one result, inside the sandbox. Returns (PASS/FAIL, detail)."""
    shutil.copy(test, ws / test.name)
    try:
        sandbox.ensure_image()
        code, output, timed_out = sandbox.run_command(ws, ["python", test.name, file_name], timeout=30)
    except sandbox.SandboxError as exc:
        return "UNVERIFIED", str(exc)
    if timed_out:
        return "FAIL", "test timed out"
    lines = output.strip().splitlines()
    return ("PASS" if code == 0 else "FAIL"), (lines[-1] if lines else "")


def show(value: float | int | None, fmt: str) -> str:
    return "unavailable" if value is None else format(value, fmt)


@app.command()
def compare(
    model: str = typer.Option(..., "--model", "-m", help="OpenRouter model ID used for both runs."),
    request: str = typer.Option(DEFAULT_REQUEST, "--request", "-r", help="The small change to request."),
    baseline: Path = typer.Option(
        Path("inputs/wordstats_baseline.py"), "--baseline", help="Starting copy of the demo file."
    ),
    test: Path = typer.Option(
        Path("inputs/test_top_option.py"), "--test", help="Script that tests the requested change."
    ),
    file_name: str = typer.Option("wordstats.py", "--file-name", help="Name of the demo file."),
) -> None:
    """Request the same change as a whole file and as a diff, then compare the results."""
    for path in (baseline, test):
        if not path.is_file():
            console.print(f"[red]Not found: {path}[/red]")
            raise typer.Exit(1)

    table = Table(title=f"whole file vs diff, model {model}")
    for column in (
        "mode", "edit", "attempts", "test", "output tokens", "reasoning tokens",
        "elapsed (s)", "cost (USD)", "provider",
    ):
        table.add_column(column)

    for mode in ("whole", "diff"):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            shutil.copy(baseline, ws / file_name)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            console.print(f"Running the {mode} request...")
            outcome, _ = run_edit(model, messages, ws, file_name, request, mode, lambda patch: True)
            if outcome.ok:
                test_result, detail = run_change_test(test.resolve(), ws, file_name)
            else:
                test_result, detail = "FAILED EDIT", outcome.reason
            console.print(f"{mode}: {test_result} {detail}")
            table.add_row(
                mode,
                "applied" if outcome.ok else "failed",
                str(outcome.attempts),
                test_result,
                show(outcome.output_tokens, "d"),
                show(outcome.reasoning_tokens, "d"),
                show(outcome.elapsed, ".2f"),
                show(outcome.cost, ".6f"),
                outcome.providers or "unavailable",
            )

    console.print(table)


def _workspace_or_exit(workspace_dir: Path) -> Path:
    ws = workspace_dir.resolve()
    if not ws.is_dir():
        console.print(f"[red]Workspace folder not found: {ws}[/red]")
        raise typer.Exit(1)
    return ws


def _load_index(ws: Path) -> codeindex.CodeIndex:
    """Load the model and bring the index up to date, printing how long each part took."""
    embedder = codeindex.get_embedder()
    with console.status("Loading the embedding model..."):
        embedder.query("warm up")  # loads the model once, outside any timing
    console.print(f"model: {codeindex.MODEL_NAME} @ {codeindex.MODEL_REVISION[:7]} (loaded in {embedder.load_seconds:.1f}s)")
    index = codeindex.CodeIndex(ws, embedder)
    with console.status("Updating the code index..."):
        report = index.refresh()
    files = len({c.path for c in index.chunks})
    console.print(f"{report.summary()}  [{len(index.chunks)} chunks from {files} files]")
    return index


@app.command()
def find(
    query: str = typer.Argument(..., help="What the code does, in plain words."),
    workspace_dir: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace folder to search."),
    top_k: int = typer.Option(5, "--top", "-k", help="How many results."),
) -> None:
    """Search the workspace code by meaning, the same search the model's search_code tool uses."""
    ws = _workspace_or_exit(workspace_dir)
    index = _load_index(ws)
    start = time.perf_counter()
    results = index.search(query, top_k)
    elapsed = (time.perf_counter() - start) * 1000
    console.print(f"\nquery: '{query}'  (lookup {elapsed:.1f} ms)", highlight=False)
    for chunk, score in results:
        console.print(f"  {chunk.location():24s} {chunk.name:32s} score {score:.3f}")


def _first_distinct(ids: list[str], n: int = 3) -> list[str]:
    distinct: list[str] = []
    for item in ids:
        if item not in distinct:
            distinct.append(item)
        if len(distinct) == n:
            break
    return distinct


@app.command("lookup-eval")
def lookup_eval(
    questions_file: Path = typer.Option(
        Path("../inputs/lookup_questions.json"), "--questions", "-q", help="The marked lookup questions."
    ),
    workspace_dir: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace folder to search."),
) -> None:
    """Compare grep and embedding search on marked questions: top 3 distinct blocks, hits and lookup time."""
    ws = _workspace_or_exit(workspace_dir)
    try:
        questions = json.loads(questions_file.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        console.print(f"[red]Cannot read {questions_file}: {exc}[/red]")
        raise typer.Exit(1)

    index = _load_index(ws)
    known = {c.id for c in index.chunks}
    for q in questions:
        for answer in q["answers"]:
            if answer not in known:
                console.print(f"[yellow]Question {q['id']}: marked answer {answer} is not in the index.[/yellow]")
    files = codeindex.source_files(ws)
    totals = {"grep": [0, 0.0], "embeddings": [0, 0.0]}

    for q in questions:
        answers = set(q["answers"])
        console.print(f"\n[bold]Q{q['id']} ({q['kind']}): {q['question']}[/bold]")
        console.print(f"  marked answer: {', '.join(sorted(answers))}")

        start = time.perf_counter()
        try:
            hits = textsearch.ripgrep(ws, q["grep"], files, q.get("grep_ignore_case", False))
        except textsearch.TextSearchError as exc:
            console.print(f"[red]  grep failed: {exc}[/red]")
            hits = []
        grep_ms = (time.perf_counter() - start) * 1000
        grep_blocks = [c.id for path, line, _ in hits if (c := codeindex.chunk_at(index.chunks, path, line))]
        grep_top = _first_distinct(grep_blocks)

        start = time.perf_counter()
        embed_results = index.search(q["embedding"], 3)
        embed_ms = (time.perf_counter() - start) * 1000
        embed_top = [c.id for c, _ in embed_results]

        for method, query_text, top, ms in (
            ("grep", f"'{q['grep']}'" + (" (ignore case)" if q.get("grep_ignore_case") else ""), grep_top, grep_ms),
            ("embeddings", f"'{q['embedding']}'", embed_top, embed_ms),
        ):
            hit = bool(answers & set(top))
            totals[method][0] += hit
            totals[method][1] += ms
            mark = "[green]HIT[/green]" if hit else "[red]MISS[/red]"
            console.print(f"  {method:10s} query: {query_text}  ({ms:.1f} ms)  {mark}", highlight=False)
            if not top:
                console.print("             (no results)")
            for rank, block in enumerate(top, 1):
                tick = "  <- marked answer" if block in answers else ""
                console.print(f"             {rank}. {block}{tick}")

    table = Table(title=f"lookup results over {len(questions)} questions (lookup time measured after indexing)")
    for column in ("method", "hits", "avg lookup (ms)", "total lookup (ms)"):
        table.add_column(column)
    for method, (hits, ms) in totals.items():
        table.add_row(method, f"{hits} / {len(questions)}", f"{ms / len(questions):.1f}", f"{ms:.1f}")
    console.print()
    console.print(table)
