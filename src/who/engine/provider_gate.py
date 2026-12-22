"""
Commands whose answer must come from an AI provider. Without one they say so and produce nothing:
a template that looks like an answer is worse than no answer.
"""

from __future__ import annotations

from typing import Any, Dict

from who.config import settings

REQUIRES_LLM_PROVIDER = "REQUIRES_LLM_PROVIDER"
PROVIDER_FAILED = "PROVIDER_FAILED"


def provider_missing() -> bool:
    return settings.active_provider == "offline"


def needs_provider_message(command: str) -> str:
    return (
        f"`who-twin {command}` needs an AI provider to write its answer, and none is set up. "
        "Set one up with `who-twin init` or put an API key in .env. "
        "`explain` and `ask` work without one."
    )


def requires_provider(command: str, **extra: Any) -> Dict[str, Any]:
    """The result of a command that cannot run offline."""
    return {"status": REQUIRES_LLM_PROVIDER, "message": needs_provider_message(command), **extra}


def provider_failed(error: Exception, **extra: Any) -> Dict[str, Any]:
    """The result of a command whose provider call failed. No offline text takes its place."""
    return {"status": PROVIDER_FAILED, "message": f"{str(error).rstrip('. ')}. Nothing was generated; try again later.", **extra}
