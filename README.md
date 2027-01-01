# patchwork

![patchwork terminal banner: a small ghost-like mascot next to the name in ASCII art](docs/banner.png)

A coding agent for the terminal that edits a Python project from a plain-English request, then **runs the full test suite in a locked-down container after every change**. The agent loop is written from scratch, without an agent framework.

[Watch the demo](https://drive.google.com/file/d/1EFuyMp5GwSi44svX0pdD9scT3-2BFmuO/view)

## What it does

- Takes a request in plain English and changes the code to match
- Shows each diff for approval before applying it
- Runs the tests in a locked-down Docker container after every change
- Searches code by exact text or by meaning

## How it works

The agent is a tool loop. A model on OpenRouter asks to search, read, patch or test, and the Python program carries out the request and sends back the result. It can only see one workspace folder. Patches are checked with `git apply` before anything is written, text search uses ripgrep, search by meaning uses a local embedding model, and runs can be traced in Respan.

## Design decisions

- **Code written by a model is treated as untrusted.** Tests run with no network, a read-only system, no root, and limits on memory and processes. `patchwork sandbox-check` tries to break out, so you can test that claim yourself.
- **A bad patch can't leave the project half-edited.** Every diff is checked before anything is written, and `/undo` reverses a change.
- **The agent can't spend without limit.** Each request can have a cap on model calls and a budget in dollars.

## Results

- 108 automated tests for the agent itself. They use a scripted fake model, so they need no API key or Docker: `uv run pytest`.
- In a comparison run, both models I tested added a new feature that passed all 12 unit tests and a hidden acceptance test, for under $0.003 per request.

## Run it

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/), Docker Desktop (running), ripgrep and Git.

```bash
uv sync
source .venv/bin/activate
cp .env.example .env   # add OPENROUTER_API_KEY (RESPAN_API_KEY is optional)
cd workspace
patchwork -m deepseek/deepseek-v4.1-flash-1017
```

Options, other commands and the project layout are in [docs/usage.md](docs/usage.md).

## What I learned

How a coding agent is put together. The model runs in a loop, asking for tools to search, edit and test code, while my program decides what actually happens. I also got practice sandboxing with Docker, searching code with embeddings and tracing runs to see what the agent did.

## Limits

- It works on Python projects tested with pytest.
- The model comparison is one feature on one small project. It shows that the loop works, not which model is better.

Built for my Advanced Systems Development Using AI course at Reichman University.
