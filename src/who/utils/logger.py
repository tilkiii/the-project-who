"""
Rich-based logger and terminal UI formatting for the who?? framework.
Enforces epistemic formatting and probabilistic evidence presentation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()
err_console = Console(stderr=True)


def get_logger(name: str = "who") -> logging.Logger:
    """Return a configured logger with RichHandler bound to stderr."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = RichHandler(
            console=err_console,
            rich_tracebacks=True,
            show_time=True,
            show_path=False,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def print_banner() -> None:
    """Print the ASCII banner and version for who??."""
    title = Text()
    title.append(" █     █░ ██░ ██  ▒█████   ██▀███      ▒███████▒▒███████▒\n", style="bold cyan")
    title.append("▓█░ █ ░█░▓██░ ██▒▒██▒  ██▒▓██ ▒ ██▒    ▒ ▒ ▒ ▄▀░▒ ▒ ▒ ▄▀░\n", style="bold cyan")
    title.append("▒█░ █ ░█ ▒██▀▀██░▒██░  ██▒▓██ ░▄█ ▒    ░ ▒ ▄▀▒░ ░ ▒ ▄▀▒░ \n", style="bold blue")
    title.append("░█░ █ ░█ ░▓█ ░██ ▒██   ██░▒██▀▀█▄        ▄▀▒   ░  ▄▀▒   ░\n", style="bold magenta")
    title.append("░░██▒██▓ ░▓█▒░██▓░ ████▓▒░░██▓ ▒██▒    ▒███████▒▒███████▒\n", style="bold magenta")
    title.append(" █ ▐ ▒   ▒ ░░▒░▒░ ▒░▒░▒░ ░ ▒▓ ░▒▓░    ░▒▒ ▓░▒░▒░▒▒ ▓░▒░▒\n", style="dim")
    console.print(title)
    console.print(
        Panel(
            "[bold white]who - Cognitive Digital Twin & Behavioral Modeling Toolkit[/bold white]\n"
            "[dim cyan]Semantic Vector Memory • Knowledge Graph • Agent Tools[/dim cyan]",
            border_style="cyan",
            expand=False,
        )
    )


_ANSWERS = {
    "SUPPORTED": "[green]Supported[/green]",
    "PARTIALLY_SUPPORTED": "[yellow]Partly supported[/yellow]",
    "TOPICAL_OVERLAP_ONLY": "[yellow]Topic only[/yellow]",
    "CONTESTED": "[yellow]Contested[/yellow]",
    "CONTRADICTED_BY_CORPUS": "[red]Contradicted[/red]",
    "UNSUPPORTED": "[red]No evidence[/red]",
    "LANGUAGE_MISMATCH": "[yellow]Not checked[/yellow]",
}
_CHECKED_BY = {
    "meaning": "meaning (AI provider)",
    "words (meaning check failed)": "words only: the AI provider did not answer",
}


def print_claim_finding(result: Dict[str, Any], offline: bool = False) -> None:
    """Show the result of `explain`: the answer, how much evidence there is, how it was checked, and the passages."""
    status = result.get("evidence_alignment_status", "UNSUPPORTED")
    evidence = result.get("evidence") or {}
    n_for, n_against, n_src = evidence.get("supporting", 0), evidence.get("contradicting", 0), evidence.get("sources", 0)
    checked = evidence.get("checked_by", "words")

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Field", style="bold white", width=12)
    table.add_column("Details", style="white")
    table.add_row("Claim", f"[italic]{result.get('original_claim', '')}[/italic]")
    table.add_row("Answer", _ANSWERS.get(status, status))
    table.add_row(
        "Evidence",
        f"{n_for} passage{'s' if n_for != 1 else ''} for, {n_against} against"
        + (f", from {n_src} source{'s' if n_src != 1 else ''}" if n_for or n_against else ""),
    )
    table.add_row("Checked by", _CHECKED_BY.get(checked, "words only (no AI provider)" if offline else "words only"))
    if status in ("PARTIALLY_SUPPORTED", "TOPICAL_OVERLAP_ONLY", "LANGUAGE_MISMATCH", "CONTESTED"):
        table.add_row("Note", result.get("required_phrasing", ""))
    quotes = result.get("primary_quotes") or []
    if quotes:
        from who.vault.passage_search import closest_excerpt

        claim = str(result.get("translated_claim") or result.get("original_claim") or "")
        table.add_row("Passages", "\n".join(f'[dim]"{escape(closest_excerpt(str(q), claim))}"[/dim]' for q in quotes[:5]))
        table.add_row("Sources", ", ".join(result.get("evidence_sources") or []))
    path = (result.get("graph_trace_paths") or [None])[0]
    if path:
        table.add_row("Concept path", " ➔ ".join(path))
    console.print(table)
