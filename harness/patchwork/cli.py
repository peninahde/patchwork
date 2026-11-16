"""patchwork command-line interface."""

import re
from pathlib import Path

import typer
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from patchwork import openrouter, workspace

console = Console()
app = typer.Typer(
    help="patchwork: a terminal coding assistant that writes code in your workspace folder.",
    add_completion=False,
)

SYSTEM_PROMPT = """You are the code writer inside patchwork, a coding assistant.
You work on one Python source file in the user's workspace.
Every reply must contain the complete file, in exactly this format and nothing else:

FILE: <filename>.py
```python
<entire file content>
```

The file must run with `python <filename>.py` and use only the Python standard library.
When a current file is given, keep its filename and return the whole updated file."""

FILE_PATTERN = re.compile(r"^FILE:\s*(\S+)\s*$", re.MULTILINE)
CODE_PATTERN = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def parse_reply(reply: str) -> tuple[str, str]:
    """Extract the filename and file content from the model's reply."""
    file_match = FILE_PATTERN.search(reply)
    code_match = CODE_PATTERN.search(reply)
    if not file_match or not code_match:
        raise ValueError("Reply did not contain a FILE line and a code block.")
    return file_match.group(1), code_match.group(1)


def build_user_message(request: str, ws: Path, current_file: str | None) -> str:
    if current_file is None:
        return f"Request: {request}"
    content = workspace.read_file(ws, current_file)
    return f"Current file {current_file}:\n```python\n{content}```\n\nRequest: {request}"


@app.command()
def main(
    workspace_dir: Path = typer.Option(
        Path("."), "--workspace", "-w", help="Workspace folder the model may change."
    ),
    model: str = typer.Option(
        None, "--model", "-m", help="OpenRouter model ID, e.g. deepseek/deepseek-v4.1-flash-1017."
    ),
) -> None:
    """Start patchwork in a workspace folder and type what you want to build or change."""
    load_dotenv(find_dotenv(usecwd=True))

    ws = workspace_dir.resolve()
    if not ws.is_dir():
        console.print(f"[red]Workspace folder not found: {ws}[/red]")
        raise typer.Exit(1)

    if not model:
        model = Prompt.ask("Model (OpenRouter ID)")

    console.print(
        Panel(
            f"[bold]patchwork[/bold]\nmodel: {model}\nworkspace: {ws}",
            title="patchwork",
            expand=False,
        )
    )
    console.print("Type a request, or 'exit' to quit.\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    current_file = workspace.find_program_file(ws)

    while True:
        request = Prompt.ask("[bold cyan]request[/bold cyan]").strip()
        if request.lower() in {"exit", "quit"}:
            break
        if not request:
            continue

        messages.append({"role": "user", "content": build_user_message(request, ws, current_file)})
        try:
            with console.status("Waiting for the model..."):
                reply = openrouter.chat(model, messages)
        except openrouter.OpenRouterError as exc:
            console.print(f"[red]Model call failed: {exc}[/red]")
            messages.pop()
            continue
        messages.append({"role": "assistant", "content": reply})

        try:
            filename, content = parse_reply(reply)
            if current_file and filename != current_file:
                raise ValueError(f"Model returned '{filename}' but the program file is '{current_file}'.")
            path = workspace.write_file(ws, filename, content)
        except (ValueError, workspace.WorkspaceError) as exc:
            console.print(f"[red]No file written: {exc}[/red]")
            continue

        current_file = filename
        line_count = len(content.splitlines())
        console.print(f"[green]Wrote {path.relative_to(ws)} ({line_count} lines)[/green]\n")
