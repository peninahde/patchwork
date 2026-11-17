"""Respan tracing. Patchwork calls OpenRouter itself; Respan only receives the trace."""

import os

try:
    from respan_tracing import RespanTelemetry
    from respan_tracing import task, tool, workflow

    AVAILABLE = True
except ImportError:  # run without tracing if the package is not installed
    AVAILABLE = False

    def _passthrough(name: str | None = None, **_kwargs):
        def decorate(func):
            return func

        return decorate

    workflow = task = tool = _passthrough

_telemetry = None


def start() -> str:
    """Start sending traces if RESPAN_API_KEY is set. Returns a status line for the banner."""
    global _telemetry
    if not AVAILABLE:
        return "off (respan-tracing not installed)"
    if not os.environ.get("RESPAN_API_KEY"):
        return "off (RESPAN_API_KEY not set)"
    # log_level keeps Respan's own INFO messages out of the patchwork terminal; warnings still show.
    _telemetry = RespanTelemetry(app_name="patchwork", log_level="WARNING")
    return "on (Respan)"
