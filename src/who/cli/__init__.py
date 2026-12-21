"""
CLI entry point for who digital twin and agent toolkit.
"""

from __future__ import annotations

from typing import Optional

import typer

from who import __version__
from who.cli.commands.common import clean_errors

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
from who.cli.commands.setup import demo, init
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
    reindex,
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


# Guided setup
app.command(name="init")(clean_errors(init))
app.command(name="demo")(clean_errors(demo))

# Register Harvest & OSINT Commands
app.command(name="harvest")(clean_errors(harvest))
app.command(name="hunt")(clean_errors(hunt))
app.command(name="monitor")(clean_errors(monitor))
app.command(name="link-account")(clean_errors(link_account))
app.command(name="accounts")(clean_errors(accounts))
app.command(name="sync-accounts")(clean_errors(sync_accounts))
app.command(name="sources")(clean_errors(sources))
app.command(name="revoke-source")(clean_errors(revoke_source))

# Register Vault & Autonomous Learning Commands
app.command(name="learn")(clean_errors(learn))
app.command(name="topics")(clean_errors(topics))
app.command(name="research")(clean_errors(research))
app.command(name="build-vault")(clean_errors(build_vault))
app.command(name="reindex")(clean_errors(reindex))
app.command(name="graph")(clean_errors(graph))
app.command(name="graph-export")(clean_errors(graph_export))

# Register Digital Twin & Reasoning Commands
app.command(name="evaluate-profile")(clean_errors(evaluate_profile))
app.command(name="explain")(clean_errors(explain))
app.command(name="psych-insights")(clean_errors(psych_insights))
app.command(name="ask")(clean_errors(ask))
app.command(name="simulate")(clean_errors(simulate))
app.command(name="compose")(clean_errors(compose))
app.command(name="chat")(clean_errors(chat))
app.command(name="arena")(clean_errors(arena))

# Register Social Network Commands
app.command(name="network")(clean_errors(network))

# Register System & MCP Server Commands
app.command(name="providers")(clean_errors(providers))
app.command(name="targets")(clean_errors(targets))
app.command(name="purge")(clean_errors(purge))
app.command(name="mcp")(clean_errors(mcp))
app.command(name="doctor")(clean_errors(doctor))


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
