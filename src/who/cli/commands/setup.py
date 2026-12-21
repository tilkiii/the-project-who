"""
Guided first-time setup: `who-twin init` picks a provider, saves it to .env and builds the first profile.
"""

from __future__ import annotations

import inspect
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import typer
from typer.models import ParameterInfo

from who.cli.commands.harvest import harvest
from who.cli.commands.vault import build_vault, learn
from who.config import DEMO_PROFILE_DIR, ProfileSlugCollisionError, settings
from who.providers.manager import provider_manager
from who.utils.logger import console, print_banner

# provider id -> (label, API key variable or None for providers that need no key)
PROVIDER_CHOICES: Dict[str, tuple[str, Optional[str]]] = {
    "offline": ("Offline - no account, nothing leaves this computer, limited answers", None),
    "ollama": ("Ollama - local model, nothing leaves this computer (needs Ollama running)", None),
    "gemini": ("Google Gemini - cloud", "GEMINI_API_KEY"),
    "openai": ("OpenAI - cloud", "OPENAI_API_KEY"),
    "anthropic": ("Anthropic - cloud", "ANTHROPIC_API_KEY"),
}
AUTHORSHIP_CHOICES = {
    "self": "the target wrote these texts",
    "interview": "interviews or dialogues with the target",
    "third_party": "texts by others about the target (kept as context only)",
}


def _pick(title: str, options: Dict[str, str], default: str) -> str:
    """Numbered menu; accepts the number or the name."""
    names = list(options)
    console.print(f"\n[bold]{title}[/bold]")
    for i, name in enumerate(names, start=1):
        console.print(f"  [cyan]{i}[/cyan]  {name}: {options[name]}")
    while True:
        answer = typer.prompt("Choice", default=str(names.index(default) + 1)).strip().lower()
        if answer in options:
            return answer
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        console.print(f"[yellow]Enter a number from 1 to {len(names)}.[/yellow]")


def update_env_file(path: Path, values: Dict[str, str]) -> None:
    """Set variables in a .env file. Every other line, including comments, stays as it is."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text.splitlines()
    for key, value in values.items():
        new_line = f"{key}={value}"
        pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(key)}\s*=")
        hits = [i for i, line in enumerate(lines) if pattern.match(line)]
        if hits:
            lines[hits[-1]] = new_line
        else:
            lines.append(new_line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _env_file_is_exposed(path: Path) -> bool:
    """True when .env lies in a git repository that does not ignore it."""
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"], cwd=path.parent, capture_output=True, timeout=10
        )
        if inside.returncode != 0:
            return False
        ignored = subprocess.run(["git", "check-ignore", "-q", path.name], cwd=path.parent, capture_output=True, timeout=10)
        return ignored.returncode == 1
    except (OSError, subprocess.SubprocessError):
        return False


def _run(command: Callable[..., Any], **values: Any) -> None:
    """Call a CLI command function with its declared defaults plus the given values."""
    kwargs = {
        name: p.default.default if isinstance(p.default, ParameterInfo) else p.default
        for name, p in inspect.signature(command).parameters.items()
    }
    kwargs.update(values)
    command(**kwargs)


def _configure_provider(provider: str, interactive: bool) -> None:
    key_name = PROVIDER_CHOICES[provider][1]
    env_path = Path.cwd() / ".env"
    values = {"WHO_PROVIDER": provider}
    if key_name and not os.getenv(key_name, "").strip():
        if not interactive:
            console.print(f"[bold red]Error:[/bold red] {key_name} is not set. Add it to {env_path} and run init again.")
            raise typer.Exit(1)
        console.print("[dim]Your key is not shown while you type. It is saved only in the .env file on this computer.[/dim]")
        key = typer.prompt(key_name, hide_input=True, default="", show_default=False).strip()
        if not key:
            console.print(f"[bold red]Error:[/bold red] No key entered. Add {key_name} to {env_path} or choose another provider.")
            raise typer.Exit(1)
        values[key_name] = key
    update_env_file(env_path, values)
    os.environ.update(values)
    console.print(f"[green]Saved[/green] WHO_PROVIDER={provider} in {env_path}")
    if _env_file_is_exposed(env_path):
        console.print("[bold yellow]Warning:[/bold yellow] git does not ignore .env here. Add `.env` to .gitignore before you commit.")
    if key_name:
        console.print(
            "[yellow]Note:[/yellow] with a cloud provider, passages from the texts you add are sent to that provider. "
            "Choose offline or ollama for private texts."
        )
    if provider != "offline" and provider_manager.detect_active_provider().provider_id != provider:
        console.print(f"[yellow]{provider} is not reachable right now; who?? runs in offline mode until it is.[/yellow]")


def demo(
    force: bool = typer.Option(False, "--force", help="Restore the demo files in an existing target_x profile"),
) -> None:
    """Add the fictional Target X demo profile to your profiles folder, to try who?? without your own texts."""
    destination = settings.profiles_dir / "target_x"
    if not DEMO_PROFILE_DIR.is_dir():
        console.print(f"[bold red]Error:[/bold red] The demo profile is missing from this installation ({DEMO_PROFILE_DIR}).")
        raise typer.Exit(1)
    if destination.exists() and (not force or destination.resolve() == DEMO_PROFILE_DIR.resolve()):
        console.print(f"Target X is already in {destination}; nothing was changed.")
    else:
        stored_name = settings.get_target_dirs("Target X", create=False).target_name  # refuses a profile of someone else
        if stored_name != "Target X":
            raise ProfileSlugCollisionError(f"{destination} belongs to '{stored_name}'.")
        shutil.copytree(DEMO_PROFILE_DIR, destination, dirs_exist_ok=True)
        console.print(f"[green]Added[/green] the fictional demo profile Target X to {destination}")
    console.print("\nTry:")
    console.print('  [cyan]who-twin explain --target "Target X" --claim "Prioritizes empirical verification"[/cyan]')
    console.print('  [cyan]who-twin ask --target "Target X" --prompt "What does this person require before trusting a proposal?"[/cyan]')
    console.print('  [cyan]who-twin chat --target "Target X"[/cyan]')


def init(
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="offline, ollama, gemini, openai or anthropic"),
    target: Optional[str] = typer.Option(None, "--target", "-t", help="Name of the person to model"),
    docs_dir: Optional[str] = typer.Option(None, "--docs-dir", "-d", help="Folder with the person's texts (PDF, DOCX, MD, TXT)"),
    authorship: Optional[str] = typer.Option(None, "--authorship", help="self, interview or third_party"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Ask nothing; use the given options and defaults"),
) -> None:
    """Guided setup: choose an AI provider, add your texts and build the first profile."""
    interactive = not yes and os.getenv("WHO_NON_INTERACTIVE", "").strip() != "1"
    print_banner()
    console.print("[bold green]Guided setup[/bold green]  Press Ctrl+C to stop at any time.")

    if provider is None:
        options = {pid: label for pid, (label, _) in PROVIDER_CHOICES.items()}
        provider = _pick("1. Which AI provider?", options, "offline") if interactive else "offline"
    provider = provider.strip().lower()
    if provider not in PROVIDER_CHOICES:
        console.print(f"[bold red]Error:[/bold red] Unknown provider '{provider}'. Choose: {', '.join(PROVIDER_CHOICES)}.")
        raise typer.Exit(2)
    if authorship is not None and authorship not in AUTHORSHIP_CHOICES:
        console.print(f"[bold red]Error:[/bold red] Unknown authorship '{authorship}'. Choose: {', '.join(AUTHORSHIP_CHOICES)}.")
        raise typer.Exit(2)
    # Check the folder before anything is written.
    if docs_dir and not Path(docs_dir).expanduser().is_dir():
        console.print(f"[bold red]Error:[/bold red] Folder not found: {docs_dir}")
        raise typer.Exit(1)

    _configure_provider(provider, interactive)

    if target is None and interactive:
        console.print("\n[bold]2. Whom do you want to model?[/bold]")
        target = typer.prompt("Name (leave empty to finish here)", default="", show_default=False)
    target = (target or "").strip()
    if not target:
        console.print("\nProvider is set up. Next: [cyan]who-twin init --target \"Name\" --docs-dir ./texts[/cyan]")
        return

    while docs_dir is None and interactive:
        console.print("\n[bold]3. Where are the texts?[/bold]  A folder with PDF, DOCX, MD or TXT files.")
        answer = typer.prompt("Folder").strip().strip('"')
        if Path(answer).expanduser().is_dir():
            docs_dir = answer
        else:
            console.print(f"[yellow]Folder not found: {answer}[/yellow]")
    if docs_dir is None:
        console.print("[bold red]Error:[/bold red] --docs-dir is required with --target.")
        raise typer.Exit(2)

    if authorship is None:
        if not interactive:
            console.print("[bold red]Error:[/bold red] --authorship is required: who?? does not guess who wrote a text.")
            raise typer.Exit(2)
        authorship = _pick("4. Who wrote these texts?", AUTHORSHIP_CHOICES, "self")

    settings.get_target_dirs(target)  # reports a name collision before any file is read
    _run(harvest, target=target, docs_dir=str(Path(docs_dir).expanduser()), authorship=authorship)
    # Literature search sends topic keywords to public APIs, so setup never turns it on by itself.
    _run(learn, target=target, research=False)
    _run(build_vault, target=target)

    console.print("\n[bold green]Setup complete.[/bold green] Try:")
    console.print(f'  [cyan]who-twin ask --target "{target}" --prompt "What matters most to them?"[/cyan]')
    console.print(f'  [cyan]who-twin explain --target "{target}" --claim "Values independent audits"[/cyan]')
    console.print(f'  [cyan]who-twin chat --target "{target}"[/cyan]')
