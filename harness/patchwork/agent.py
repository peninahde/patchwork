"""The tool loop: call the model, run the tools it asks for, repeat until it stops."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from patchwork import openrouter, sandbox, tools, tracing

SYSTEM_PROMPT = """You are the coding agent inside patchwork. You change Python code in the user's workspace using tools.
Work efficiently: every reply is a paid model call, and each request has a call limit.
- Request several tools in ONE reply whenever you can (e.g. read two files at once, or patch two files at once).
- Find the code yourself: start by searching for the key terms in the request (option names, output
  labels, function names) with search_text. Read only the files you will change, in full with read_file
  (up to 150 lines) or in part with read_lines. When you do not know the exact names, use search_code
  to find code by meaning. Do not read tests unless they fail or the request is about them.
- Make the smallest change that does what was asked. Keep existing behaviour and output unchanged.
- Change files only with apply_diff, sending a unified diff with '--- a/<path>' and '+++ b/<path>' headers
  and @@ hunks with 3 unchanged context lines copied exactly from the file.
  Line numbers shown by read_file and read_lines are not part of the file.
  To create a new file, send a diff from '--- /dev/null' to '+++ b/<path>'.
  Read a file before changing it.
- After every successful patch the full test suite runs automatically and its result is in the reply;
  do not call run_tests again unless you need to.
- The tests under tests/ cannot be changed. If tests fail, read the failure and fix the program, not the tests.
- If a tool returns an error, fix the problem and try again.
- As soon as the change is done and the tests pass, reply with a one or two sentence summary and no tool call."""


@dataclass
class RunResult:
    calls: int
    limit: int
    stop_reason: str
    final_text: str
    tests: sandbox.SuiteResult | None = None  # the last test run in this request
    output_tokens: int | None = None  # None when a call did not report usage
    reasoning_tokens: int | None = None
    cost: float | None = None
    providers: list[str] = field(default_factory=list)
    elapsed: float = 0.0
    input_tokens: int | None = None


# The first model call of every request must be a search, so each run starts by
# locating code from the request's own words instead of reading whole files.
FIRST_CALL_TOOL = {"type": "function", "function": {"name": "search_text"}}


@tracing.task(name="model_call")
def call_model(
    model: str, messages: list[dict], tool_choice: dict | None = None, reasoning_effort: str | None = None
) -> openrouter.ChatResult:
    return openrouter.chat(
        model, messages, tools=tools.TOOL_SCHEMAS, tool_choice=tool_choice, reasoning_effort=reasoning_effort
    )


def run_tool_traced(ctx: tools.ToolContext, name: str, arguments: str) -> str:
    """Run one tool inside its own trace span. Only the arguments and result are recorded."""

    @tracing.tool(name=name)
    def run(arguments: str) -> str:
        return tools.run_tool(ctx, name, arguments)

    return run(arguments)


def describe_call(name: str, arguments: str) -> str:
    """Short form of a tool call for the terminal, without the diff body."""
    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except ValueError:
        return f"{name}(?)"
    if name == "search_code":
        return f"search_code({args.get('query', '')!r})"
    if name == "search_text":
        where = f" in {args['path']}" if args.get("path") else ""
        return f"search_text({args.get('pattern', '')!r}{where})"
    if name == "read_lines":
        return f"read_lines({args.get('path', '')}:{args.get('start', '?')}-{args.get('end', '?')})"
    if name == "list_files":
        return f"list_files({args.get('folder') or '.'})"
    return f"{name}({args.get('path', '')})"


def _total(values: list) -> int | float | None:
    """Sum of reported numbers; None if any call did not report one."""
    return None if not values or None in values else sum(values)


def run_request(
    model: str,
    messages: list[dict],
    request: str,
    ctx: tools.ToolContext,
    max_calls: int,
    log: Callable[[str], None],
    max_cost: float | None = None,
    reasoning_effort: str | None = None,
) -> RunResult:
    """Handle one user request with the tool loop, as one Respan workflow trace.

    Stops when the model finishes, at the call limit, when a model call fails, or (with max_cost)
    once the request has cost at least max_cost, before making another model call.
    """

    @tracing.workflow(name="patchwork_request")
    def run(request: str) -> RunResult:
        messages.append({"role": "user", "content": request})
        ctx.tests_hash = sandbox.tests_fingerprint(ctx.ws)
        ctx.last_test = None
        ctx.begin_checkpoint()
        started = time.perf_counter()
        tokens: list[int | None] = []
        inputs: list[int | None] = []
        reasoning: list[int | None] = []
        costs: list[float | None] = []
        providers: list[str] = []
        calls = 0

        def finish(reason: str, text: str = "") -> RunResult:
            return RunResult(
                calls, max_calls, reason, text, ctx.last_test, _total(tokens), _total(reasoning), _total(costs),
                list(dict.fromkeys(providers)), time.perf_counter() - started, _total(inputs),
            )

        while True:
            if calls >= max_calls:
                return finish("call limit reached")
            spent = _total(costs)
            if max_cost is not None and spent is not None and spent >= max_cost:
                return finish(f"budget reached (${spent:.4f} of ${max_cost:.4f})")
            calls += 1
            log(f"model call {calls}/{max_calls}")
            try:
                reply = call_model(model, messages, FIRST_CALL_TOOL if calls == 1 else None, reasoning_effort)
            except openrouter.OpenRouterError as exc:
                return finish(f"model call failed ({exc})")
            tokens.append(reply.output_tokens)
            inputs.append(reply.input_tokens)
            reasoning.append(reply.reasoning_tokens)
            costs.append(reply.cost)
            if reply.provider:
                providers.append(reply.provider)
            messages.append(reply.message)

            if not reply.tool_calls:
                return finish("model finished", reply.text)

            for call in reply.tool_calls:
                name = call.get("function", {}).get("name", "")
                arguments = call.get("function", {}).get("arguments", "")
                log(f"  tool: {describe_call(name, arguments)}")
                result = run_tool_traced(ctx, name, arguments)
                log(f"  result: {result.splitlines()[0] if result else ''}")
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})

    return run(request)
