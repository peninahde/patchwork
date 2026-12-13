# patchwork

![patchwork terminal banner: a small ghost-like mascot next to the name in ASCII art](docs/banner.png)

A coding agent for the terminal that edits and tests a Python project. I built it for an exercise in my Advanced Systems Development Using AI course.

[Watch the demo](https://drive.google.com/file/d/1EFuyMp5GwSi44svX0pdD9scT3-2BFmuO/view)

## What it does

- Takes a request in plain English and changes the code to match
- Shows each diff for approval before applying it
- Runs the tests in a locked-down Docker container after every change
- Searches code by exact text or by meaning

## How it works

The agent is a tool loop. A model on OpenRouter asks to search, read, patch or test, and the Python program carries out the request and sends back the result. It can only see one workspace folder. Patches are checked with `git apply` before anything is written, text search uses ripgrep, search by meaning uses a local embedding model, and runs can be traced in Respan.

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
