"""
Shared CLI helpers: target-profile resolution and clean error reporting.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, TypeVar

import typer

from who.config import ProfileSlugCollisionError, ProviderCallError, TargetDirectories, settings
from who.utils.logger import console

F = TypeVar("F", bound=Callable[..., Any])


def profile_has_data(dirs: TargetDirectories) -> bool:
    """True when the profile directory exists and holds at least one corpus or vault file."""
    if not dirs.base_dir.exists():
        return False
    for sub in (dirs.raw_data_dir, dirs.vault_dir):
        if sub.exists() and any(p.is_file() for p in sub.rglob("*")):
            return True
    return False


def resolve_existing_target(target: str) -> TargetDirectories:
    """
    Resolve an existing target profile for a read-only command, or exit with a clean error.

    Never fabricates a persona for a name that has no profile (Zero-Substitution rule).
    """
    name = (target or "").strip()
    if not name:
        console.print("[bold red]Error:[/bold red] Target name must not be empty.")
        raise typer.Exit(2)
    dirs = settings.get_target_dirs(name, create=False)
    if not profile_has_data(dirs):
        console.print(
            f"[bold red]Error:[/bold red] Target profile '[cyan]{name}[/cyan]' not found in {settings.profiles_dir}. "
            f"Build it first with [cyan]who-twin harvest --target \"{name}\" --docs-dir <path>[/cyan]."
        )
        raise typer.Exit(1)
    return dirs


def clean_errors(func: F) -> F:
    """Turn expected domain errors into a one-line `Error:` message and exit code 1 instead of a traceback."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except (ProfileSlugCollisionError, ProviderCallError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    return wrapper  # type: ignore[return-value]
