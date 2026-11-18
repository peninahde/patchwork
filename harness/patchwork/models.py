"""Checking a model before using it: does it exist on OpenRouter, and can it call tools?"""

import difflib

import httpx

MODELS_URL = "https://openrouter.ai/api/v1/models"
REQUIRED_PARAMETERS = ("tools", "tool_choice")  # tool calls, and forcing the first search

_catalog: list[dict] | None = None


def _load_catalog() -> list[dict]:
    global _catalog
    if _catalog is None:
        response = httpx.get(MODELS_URL, timeout=30)
        response.raise_for_status()
        _catalog = response.json().get("data", [])
    return _catalog


def check_model(model_id: str) -> tuple[bool | None, str]:
    """(True, details) if usable, (False, reason) if not, (None, note) if the list could not be fetched."""
    try:
        catalog = _load_catalog()
    except (httpx.HTTPError, ValueError) as exc:
        return None, f"could not fetch OpenRouter's model list ({exc}); trying {model_id} anyway"

    model = next((m for m in catalog if m.get("id") == model_id), None)
    if model is None:
        close = difflib.get_close_matches(model_id, [m.get("id", "") for m in catalog], n=3, cutoff=0.6)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        return False, f"'{model_id}' is not available on OpenRouter.{hint}"

    supported = model.get("supported_parameters") or []
    missing = [p for p in REQUIRED_PARAMETERS if p not in supported]
    if missing:
        return False, (
            f"'{model_id}' does not support {' and '.join(missing)}, which patchwork needs to give the model tools."
        )

    pricing = model.get("pricing") or {}
    try:
        cost = (f"${float(pricing.get('prompt', 0)) * 1e6:.3f}/M input, "
                f"${float(pricing.get('completion', 0)) * 1e6:.3f}/M output tokens")
    except (TypeError, ValueError):
        cost = "price unknown"
    return True, f"tool calling supported; {cost}"
