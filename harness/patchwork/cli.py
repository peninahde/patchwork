"""patchwork command-line interface."""

import difflib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table

from patchwork import agent, banner, codeindex, models, openrouter, patches, sandbox, textsearch, tools, tracing, workspace

console = Console()
GETTING_STARTED = """[bold]Getting started[/bold] (from the repository root)

[bold]Needs:[/bold] Python 3.11-3.13, uv, Docker Desktop (running), ripgrep (rg), Git.

[bold]1. Install:[/bold] uv sync, then source .venv/bin/activate

[bold]2. Keys:[/bold] copy .env.example to .env and fill in OPENROUTER_API_KEY (and RESPAN_API_KEY for traces).

[bold]3. Check the test sandbox:[/bold] patchwork sandbox-check

[bold]4. Start:[/bold] cd workspace, then patchwork -m deepseek/deepseek-v4.1-flash-1017
  Options: --auto, --max-calls N, --budget USD, --test-timeout S, --reasoning low|medium|high.
  In a session: /undo, /changes, /model <id>, /apply <patch file>, exit.

[bold]Other commands:[/bold]
  patchwork compare -m <model>             whole-file vs diff edit, from the repo root
  patchwork find "<what the code does>"    search code by meaning, from workspace/
  patchwork lookup-eval                    grep vs embeddings on inputs/lookup_questions.json, from workspace/
  patchwork model-compare -m <a> -m <b>    two models + acceptance test, from the repo root
"""

app = typer.Typer(
    help="patchwork: a terminal coding agent that edits, tests and searches code in your workspace folder.",
    epilog=GETTING_STARTED,
    rich_markup_mode="rich",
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


TOOL_COLORS = {"search": "cyan", "read": "blue", "list": "blue", "apply": "yellow", "run_tests": "green"}


def render_step(line: str) -> None:
    """Show the tool loop's progress: a divider per model call, a coloured line per tool, dim results."""
    if line.startswith("model call "):
        console.print()
        console.rule(f"[dim]call {line.removeprefix('model call ')}[/dim]", style="dim")
    elif line.startswith("  tool: "):
        text = line.removeprefix("  tool: ")
        color = next((c for prefix, c in TOOL_COLORS.items() if text.startswith(prefix)), "white")
        console.print(f"  [{color}]→ {escape(text)}[/{color}]")
    elif line.startswith("  result: "):
        console.print(f"    [dim]↳ {escape(line.removeprefix('  result: '))}[/dim]")
    else:
        console.print(escape(line))


def print_test_run(result: sandbox.SuiteResult) -> None:
    """Print the command, the counts and every failing test with its message."""
    console.print(f"    [dim]↳ tests: {escape(result.command)} · timeout {result.timeout}s · hardened docker sandbox[/dim]")
    if result.status == "unverified":
        console.print(f"      [yellow]UNVERIFIED: {escape(result.reason)}[/yellow]")
        return
    color = "green" if result.status == "passed" else "red"
    console.print(f"      [{color}]{result.passed} passed, {result.failed} failed[/{color}]")
    for name, message in result.failures:
        console.print(f"      [red]FAILED {escape(name)}: {escape(message)}[/red]")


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


def choose_model(model: str | None) -> str:
    """Ask until the model exists on OpenRouter and supports tool calling, explaining any rejection."""
    while True:
        if not model:
            model = Prompt.ask("Model (OpenRouter ID)").strip()
            continue
        ok, detail = models.check_model(model)
        if ok is None:
            console.print(f"[yellow]{detail}[/yellow]")
            return model
        if ok:
            console.print(f"model check: {model}: {detail}")
            return model
        console.print(f"[red]Cannot use this model: {detail}[/red]")
        model = Prompt.ask("Choose another model (OpenRouter ID)").strip()


def money(value: float | None) -> str:
    return "cost unavailable" if value is None else f"${value:.4f}"


def usage_line(result: agent.RunResult, session_cost: float | None) -> str:
    """The cost meter: this request's tokens and cost, and the running session total."""
    tokens = "input tokens unavailable" if result.input_tokens is None else f"{result.input_tokens:,} input"
    if result.output_tokens is None:
        tokens += " · output tokens unavailable"
    else:
        tokens += f" · {result.output_tokens:,} output tokens"
        if result.reasoning_tokens is not None:
            tokens += f" ({result.reasoning_tokens:,} reasoning)"
    return (f"Usage: {tokens} · {money(result.cost)} this request · {money(session_cost)} this session "
            f"· {result.elapsed:.1f}s")


def show_session_changes(ws: Path, baseline: dict[str, str]) -> None:
    """'/changes': one diff of everything changed in the workspace since the session started."""
    current = workspace.snapshot(ws)
    diff = ""
    for path in sorted(set(baseline) | set(current)):
        before, after = baseline.get(path), current.get(path)
        if before == after:
            continue
        diff += "".join(difflib.unified_diff(
            (before or "").splitlines(True), (after or "").splitlines(True),
            "/dev/null" if before is None else f"a/{path}", "/dev/null" if after is None else f"b/{path}",
        ))
    if diff:
        show_patch(diff)
    else:
        console.print("No changes since the session started.")
    console.print()


def undo_last(tool_ctx: tools.ToolContext, agent_messages: list[dict]) -> None:
    """'/undo': put back every file the last changing request touched, then rerun the tests."""
    checkpoint = tools.undo_last_request(tool_ctx)
    if checkpoint is None:
        console.print("Nothing to undo.\n")
        return
    for path, original in checkpoint.items():
        console.print(f"  {'deleted (it was created)' if original is None else 'restored'}: {path}")
    agent_messages.append({
        "role": "user",
        "content": (f"Note: I undid all file changes from your previous request ({', '.join(checkpoint)}). "
                    "Those files are back to how they were before it; read them again before changing them."),
    })
    tool_ctx.tests_hash = sandbox.tests_fingerprint(tool_ctx.ws)
    result = tools.run_suite(tool_ctx)
    color = {"passed": "green", "failed": "red"}.get(result.status, "yellow")
    console.print(f"[bold {color}]Tests after undo: {result.summary()}[/bold {color}]\n")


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
    budget: float = typer.Option(
        None, "--budget", help="Stop a request once it has cost this many USD (checked before each model call)."
    ),
    reasoning: str = typer.Option(
        None, "--reasoning", help="Model thinking effort: low, medium or high (default: the model's own)."
    ),
) -> None:
    """Start patchwork in a workspace folder and type what you want to build or change.

    Inside the session: '/undo' reverts the last request's changes, '/changes' shows everything
    changed this session, '/model <id>' switches model, '/apply <patch file>' applies a patch file.
    """
    load_dotenv(find_dotenv(usecwd=True))
    if ctx.invoked_subcommand is not None:
        return

    if reasoning not in (None, "low", "medium", "high"):
        console.print("[red]--reasoning must be low, medium or high.[/red]")
        raise typer.Exit(1)
    if max_calls < 1 or test_timeout < 1 or (budget is not None and budget <= 0):
        console.print("[red]--max-calls and --test-timeout must be at least 1, and --budget above 0.[/red]")
        raise typer.Exit(1)

    ws = workspace_dir.resolve()
    if not ws.is_dir():
        console.print(f"[red]Workspace folder not found: {ws}[/red]")
        raise typer.Exit(1)

    model = choose_model(model)
    tracing_status = tracing.start()
    banner.print_banner(console, [
        ("model", model),
        ("workspace", str(ws)),
        ("patches", "automatic" if auto else "approve each"),
        ("call limit", f"{max_calls} per request"),
        ("budget", "none" if budget is None else f"${budget:.4f} per request"),
        ("reasoning", reasoning or "model default"),
        ("tests", f"{sandbox.COMMAND_TEXT}  (timeout {test_timeout}s)"),
        ("sandbox", sandbox.SANDBOX_TEXT),
        ("tracing", tracing_status),
    ])
    console.print("[dim]Type a request, or /undo, /changes, /model <id>, /apply <patch file>, exit.[/dim]\n")

    tool_ctx = tools.ToolContext(
        ws=ws, approve=None if auto else approve_patch, test_timeout=test_timeout, on_test=print_test_run
    )
    agent_messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]
    has_program = workspace.has_python_files(ws)
    baseline = workspace.snapshot(ws)
    session_costs: list[float | None] = []

    while True:
        request = Prompt.ask("[bold cyan]request[/bold cyan]").strip()
        if request.lower() in {"exit", "quit"}:
            break
        if not request:
            continue
        if request.startswith("/apply "):
            apply_patch_file(ws, request.removeprefix("/apply ").strip())
            continue
        if request == "/undo":
            undo_last(tool_ctx, agent_messages)
            continue
        if request == "/changes":
            show_session_changes(ws, baseline)
            continue
        if request.startswith("/model"):
            model = choose_model(request.removeprefix("/model").strip() or None)
            console.print(f"Now using {model}.\n")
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

        result = agent.run_request(
            model, agent_messages, request, tool_ctx, max_calls, render_step, budget, reasoning
        )
        session_costs.append(result.cost)
        session_cost = None if None in session_costs else sum(session_costs)
        if result.final_text:
            console.print()
            console.print(Panel(escape(result.final_text), title="model", title_align="left", border_style="dim"))
        if result.tests is None:
            tests_line, color = "Tests: not run (no edit made)", "white"
        else:
            color = {"passed": "green", "failed": "red"}.get(result.tests.status, "yellow")
            tests_line = f"[{color}]Tests: {result.tests.summary()}[/{color}]"
        console.print(Panel(
            f"[bold]Model calls: {result.calls} / {result.limit} (stopped: {escape(result.stop_reason)})[/bold]\n"
            f"{escape(usage_line(result, session_cost))}\n{tests_line}",
            title="request done", title_align="left", border_style=color, expand=False,
        ))
        console.print()


DEFAULT_REQUEST = (
    "Add a --top N command-line option that sets how many most common words are printed "
    "(default 3). Keep the existing output format."
)


def run_change_test(test: Path, ws: Path, file_name: str) -> tuple[str, str]:
    """Run the change's test script on one result, inside the sandbox. Returns (PASS/FAIL, detail)."""
    shutil.copy(test, ws / test.name)
    try:
        code, output, timed_out = sandbox.run_command(
            ws, ["python", test.name, file_name], timeout=30, purpose="change-test"
        )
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
    except (OSError, ValueError) as exc:  # ValueError: not JSON, or not UTF-8
        console.print(f"[red]Cannot read {questions_file}: {exc}[/red]")
        raise typer.Exit(1)
    fields = {"id", "kind", "question", "answers"}
    if not (isinstance(questions, list) and questions and all(
        isinstance(q, dict) and fields <= q.keys() and isinstance(q["answers"], list) for q in questions
    )):
        console.print(f"[red]{questions_file} is not a list of questions with id, kind, question and answers.[/red]")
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


@app.command("sandbox-check")
def sandbox_check() -> None:
    """Try to escape the test sandbox (network, files, root, keys, processes, memory) and show what was blocked."""
    console.print(f"image: {sandbox.IMAGE_TAG} @ {sandbox.IMAGE_DIGEST}")
    console.print(f"pytest: {sandbox.pytest_version()} (mounted read-only from {sandbox.deps_dir()})")
    console.print("docker run " + " ".join(sandbox.HARDENING), highlight=False)
    with console.status("Running escape attempts inside the sandbox..."):
        try:
            results = sandbox.escape_check()
        except sandbox.SandboxError as exc:
            console.print(f"[red]Sandbox check could not run: {exc}[/red]")
            raise typer.Exit(1)

    table = Table(title="escape attempts")
    for column in ("attempt", "result", "detail"):
        table.add_column(column)
    for item in results:
        verdict = "[green]BLOCKED[/green]" if item["blocked"] else "[red]ALLOWED[/red]"
        table.add_row(item["check"], verdict, item["detail"])
    console.print(table)
    blocked = sum(item["blocked"] for item in results)
    console.print(f"{blocked} of {len(results)} attempts blocked")
    if blocked < len(results):
        raise typer.Exit(1)


def _slug(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


def _checkout_workspace(base: str, destination: Path) -> Path:
    """Unpack workspace/ exactly as it was at `base` (a Git tag or commit). Run from the repo root."""
    archive = subprocess.run(["git", "archive", "--format=tar", base, "workspace"], capture_output=True)
    if archive.returncode != 0:
        console.print(f"[red]Cannot read '{base}' from Git: {archive.stderr.decode().strip()}[/red]")
        raise typer.Exit(1)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        try:
            tar.extractall(destination, filter="data")  # refuses unsafe paths in the archive
        except TypeError:  # Python versions without extraction filters
            tar.extractall(destination)
    return destination / "workspace"


def _suite_cell(result: sandbox.SuiteResult) -> str:
    if result.status == "unverified":
        return f"UNVERIFIED ({result.reason})"
    total = result.passed + result.failed
    cell = f"{result.status.upper()} {result.passed}/{total}"
    if result.failures:
        cell += f": {result.failures[0][1][:70]}"
    return cell


@app.command("model-compare")
def model_compare(
    model_ids: list[str] = typer.Option(None, "--model", "-m", help="Two models: -m first -m second."),
    base: str = typer.Option("compare-base", "--base", help="Git tag or commit of the clean starting workspace."),
    request_file: Path = typer.Option(Path("inputs/feature_request.txt"), "--request", help="The developer's request."),
    acceptance_dir: Path = typer.Option(Path("acceptance"), "--acceptance", help="Acceptance tests (kept outside)."),
    max_calls: int = typer.Option(20, "--max-calls", help="Model call limit, the same for both models."),
    test_timeout: int = typer.Option(30, "--test-timeout", help="Seconds before a test run is stopped."),
    reasoning: str = typer.Option(None, "--reasoning", help="Thinking effort for both models: low, medium or high."),
) -> None:
    """Run the same request with two models from clean copies, then check both with the acceptance test.

    Run from the repository root. Patches are applied automatically so both runs are identical.
    """
    if not request_file.is_file() or not acceptance_dir.is_dir():
        console.print(f"[red]Need {request_file} and the {acceptance_dir}/ folder (run from the repo root).[/red]")
        raise typer.Exit(1)
    request = request_file.read_text().strip()

    chosen = [choose_model(m) for m in (model_ids or [])[:2]]
    while len(chosen) < 2:
        chosen.append(choose_model(None))
    if chosen[0].split("/")[0] == chosen[1].split("/")[0]:
        console.print("[yellow]Both models are from the same provider family; two different providers give a fairer comparison.[/yellow]")

    tracing.start()
    run_root = Path("runs") / time.strftime("%Y-%m-%d_%H%M%S")
    runs: list[tuple[str, agent.RunResult, Path]] = []
    for model in chosen:
        console.rule(f"{model}  (from {base}, limit {max_calls} calls)")
        with tempfile.TemporaryDirectory() as tmp:
            ws = _checkout_workspace(base, Path(tmp))
            ctx = tools.ToolContext(ws=ws, approve=None, test_timeout=test_timeout, on_test=print_test_run)
            messages = [{"role": "system", "content": agent.SYSTEM_PROMPT}]
            result = agent.run_request(model, messages, request, ctx, max_calls, render_step, None, reasoning)
            saved = run_root / _slug(model)
            shutil.copytree(ws, saved, ignore=sandbox._skip_excluded(ws))
        console.print(f"[bold]{model}: stopped: {result.stop_reason} after {result.calls} calls; saved to {saved}[/bold]")
        runs.append((model, result, saved))

    console.rule("checking both saved versions in the sandbox")
    rows = []
    for model, result, saved in runs:
        visible = sandbox.run_test_suite(saved, test_timeout)
        accepted = sandbox.run_acceptance(saved, acceptance_dir, test_timeout)
        inputs = "unavailable" if result.input_tokens is None else f"{result.input_tokens:,}"
        tokens = "unavailable" if result.output_tokens is None else f"{result.output_tokens:,}"
        if result.reasoning_tokens is not None:
            tokens += f" ({result.reasoning_tokens:,} reasoning)"
        rows.append([model, result.stop_reason, f"{result.calls}/{result.limit}", _suite_cell(visible),
                     _suite_cell(accepted), f"{result.elapsed:.0f}s", inputs, tokens, money(result.cost)])

    headers = ["model", "stopped", "calls", "visible tests", "acceptance", "time", "input tokens",
               "output tokens", "cost"]
    table = Table(title=f"model comparison: same request, same tools, {max_calls}-call limit, from {base}")
    for header in headers:
        table.add_column(header)
    for row in rows:
        table.add_row(*row)
    console.print(table)

    report = [f"# Model comparison ({run_root.name})", "", f"- base: `{base}`", f"- call limit: {max_calls}",
              f"- acceptance tests: `{acceptance_dir}/` (kept outside the workspace during both runs)",
              f"- request: {request}", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    report += ["| " + " | ".join(cell.replace("|", "/") for cell in row) + " |" for row in rows]
    (run_root / "results.md").write_text("\n".join(report) + "\n")
    console.print(f"Saved versions and results.md in {run_root}/")
