"""
CLI entry point for who digital twin and agent toolkit.
"""

from __future__ import annotations

from typing import Optional

import typer

from who import __version__

# Subcommand implementations
from who.cli.commands.harvest import (
    accounts,
    harvest,
    hunt,
    link_account,
    monitor,
    revoke_source,
    sources,
    sync_accounts,
)
from who.cli.commands.network import network
from who.cli.commands.system import doctor, mcp, providers, purge, targets
from who.cli.commands.twin import (
    arena,
    ask,
    chat,
    compose,
    evaluate_profile,
    explain,
    psych_insights,
    simulate,
)
from who.cli.commands.vault import (
    build_vault,
    graph,
    graph_export,
    learn,
    research,
    topics,
)
from who.utils.logger import console, print_banner

app = typer.Typer(
    name="who-twin",
    help="who - Evidence-grounded cognitive digital twin and behavioral modeling toolkit",
    add_completion=False,
)


def _version_callback(value: Optional[bool]) -> None:
    if value:
        typer.echo(f"who?? v{__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the package version and exit.",
    ),
) -> None:
    """Print banner if no subcommand given."""
    if ctx.invoked_subcommand is None:
        print_banner()
        console.print("[dim]Use [bold cyan]who-twin --help[/bold cyan] to view available commands.[/dim]\n")


# Register Harvest & OSINT Commands
app.command(name="harvest")(harvest)
app.command(name="hunt")(hunt)
app.command(name="monitor")(monitor)
app.command(name="link-account")(link_account)
app.command(name="accounts")(accounts)
app.command(name="sync-accounts")(sync_accounts)
app.command(name="sources")(sources)
app.command(name="revoke-source")(revoke_source)

# Register Vault & Autonomous Learning Commands
app.command(name="learn")(learn)
app.command(name="topics")(topics)
app.command(name="research")(research)
app.command(name="build-vault")(build_vault)
app.command(name="graph")(graph)
app.command(name="graph-export")(graph_export)

# Register Digital Twin & Reasoning Commands
app.command(name="evaluate-profile")(evaluate_profile)
app.command(name="explain")(explain)
app.command(name="psych-insights")(psych_insights)
app.command(name="ask")(ask)
app.command(name="simulate")(simulate)
app.command(name="compose")(compose)
app.command(name="chat")(chat)
app.command(name="arena")(arena)

# Register Social Network Commands
app.command(name="network")(network)

# Register System & MCP Server Commands
app.command(name="providers")(providers)
app.command(name="targets")(targets)
app.command(name="purge")(purge)
app.command(name="mcp")(mcp)
app.command(name="doctor")(doctor)


def main() -> None:
    """Entry point for the who-twin CLI."""
    app(prog_name="who-twin")


LEGACY_COMMAND_NOTICE = (
    "Note: the `who` command is deprecated and will be removed in a future release, because it "
    "clashes with the built-in `who` command on Linux and macOS. Use `who-twin` instead "
    "(or `python -m who.cli`)."
)


def legacy_main() -> None:
    """Deprecated `who` entry point. Prints a notice to stderr (keeps MCP stdout clean), then runs the CLI."""
    import sys

    print(LEGACY_COMMAND_NOTICE, file=sys.stderr)
    app(prog_name="who")


__all__ = ["app", "main", "legacy_main", "LEGACY_COMMAND_NOTICE"]
