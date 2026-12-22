"""
Cognitive Digital Twin, Behavioral Simulation, Multi-Agent Arena, and Reasoning CLI Commands.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from who.cli.commands.common import resolve_existing_target
from who.engine.arena import SwarmArena
from who.engine.composer import Composer
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.provider_gate import PROVIDER_FAILED, REQUIRES_LLM_PROVIDER, needs_provider_message, provider_missing
from who.engine.psych_insights import PsychInsights
from who.engine.simulator import Simulator
from who.engine.twin_chat import TwinChat
from who.providers.manager import provider_manager
from who.utils.logger import console, print_banner, print_claim_finding
from who.vault.passage_search import closest_excerpt
from who.vault.vector_embedder import incompatible_index_message, index_state

_DATA_STATUS = {
    "DATA_COMPLETE": "[green]data complete[/green]",
    "TOO_LITTLE_TEXT": "[yellow]too little text[/yellow]",
    "PROFILE_FILES_MISSING": "[yellow]profile files missing: run learn and build-vault[/yellow]",
}


def evaluate_profile(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
) -> None:
    """Check the data a profile is built from: the person's own text, the profile quotes and the search index."""
    print_banner()
    dirs = resolve_existing_target(target)

    results = ProfileEvaluator(target, dirs).evaluate_profile()
    metrics = results.get("metrics", {})
    own = results.get("own_text", {})
    cit = metrics.get("citation_validity", {})
    ret = metrics.get("retrieval_quality", {})
    ret_status = ret.get("index_status", "UNKNOWN")

    table = Table(title=f"Profile data: {target}", header_style="bold cyan", show_lines=True)
    table.add_column("Check", style="bold white", width=24)
    table.add_column("Result", style="cyan", width=22)
    table.add_column("What it means")

    words = own.get("words", 0)
    table.add_row(
        "The person's own words",
        f"{words} words, {own.get('sources', 0)} source(s)",
        "Text the person wrote or said, without other speakers. "
        + (f"Below {own.get('min_words_recommended', 100)} words, the profile is thin." if words < own.get("min_words_recommended", 100) else "Enough to build a profile."),
    )
    approx = cit.get("approximate_verified", 0)
    table.add_row(
        "Profile quotes",
        (f"{cit.get('verbatim_verified', 0)} of {cit.get('quotes_checked', 0)} word for word" + (f", {approx} approximate" if approx else ""))
        if cit.get("quotes_checked") else "none stored",
        "Quotes stored in the profile that were found in the person's texts.",
    )
    built = "built for the active provider" if ret.get("index_compatible") else "not built for the active provider"
    probes = ret.get("self_retrieval_probes", 0)
    table.add_row(
        "Search index",
        f"{ret.get('chunks_indexed', 0)} passage(s)",
        f"{built.capitalize()}."
        + (f" Searching with {probes} of its own passages found {ret.get('self_retrieval_hits', 0)} of them." if probes else "")
        + ("" if ret_status == "VERIFIED" else f" Status: {ret_status}."),
    )
    leaks = ret.get("non_target_speaker_leaks", 0)
    table.add_row(
        "Other speakers in the index",
        f"{leaks}",
        "Passages by interviewers or other people. Must be 0." if not leaks else "[red]Passages by other people are in the index; harvest again with the right --authorship.[/red]",
    )
    missing = results.get("missing_files") or []
    if missing:
        table.add_row("Missing profile files", str(len(missing)), ", ".join(missing))

    console.print(table)
    verdict = results.get("evaluation_verdict", "")
    console.print(f"\n[bold]Profile data:[/bold] {_DATA_STATUS.get(verdict, f'[red]{verdict}[/red]')}")
    console.print("[dim]This checks the profile's data. It does not measure how accurately the twin answers.[/dim]\n")
    if ret_status == "INDEX_INCOMPATIBLE":
        state = index_state(dirs.chroma_dir)
        console.print(incompatible_index_message(target, dirs.chroma_dir, state["index_model"], state["active_model"]) + "\n", style="yellow", markup=False)


def explain(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    claim: str = typer.Option(..., "--claim", "-c", help="Claim to trace and verify"),
) -> None:
    """Check a claim against the person's own texts and show the passages for and against it."""
    dirs = resolve_existing_target(target)
    engine = ExplainabilityEngine(target, dirs)
    res = engine.explain_claim(claim)

    print_claim_finding(res, offline=provider_manager.get_provider().provider_id == "offline")

    if res.get("passage_search") == "words (embedding failed)":
        console.print(
            "[yellow]The AI provider could not embed the claim (quota or network), so passages were found by "
            "words only and some may be missing. Run it again later.[/yellow]"
        )
    if res.get("evidence_check") == "words (meaning check failed)":
        console.print(
            "[yellow]The AI provider did not answer (quota or network), so only the words were compared. "
            "Run it again later for the meaning check.[/yellow]"
        )

    dissonance = res.get("cognitive_dissonance_analysis", {})
    if dissonance.get("has_dissonance_tension"):
        console.print(Panel(
            f"[bold red]⚠️ {dissonance.get('probabilistic_warning')}[/bold red]",
            title="[bold yellow]⚡ Graph-Driven Cognitive Dissonance Alert[/bold yellow]",
            border_style="red"
        ))


def psych_insights(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
) -> None:
    """Counts from the person's own texts and the retrieved literature; a written report with an AI provider."""
    print_banner()
    dirs = resolve_existing_target(target)
    report = PsychInsights(target, dirs).generate_report()

    console.print(Panel(report.get("report_markdown", ""), title=f"[bold cyan]Text report: {target}[/bold cyan]", border_style="cyan"))
    console.print()

    cultural = report.get("cultural_signals") or {}
    if cultural.get("playlists") or cultural.get("top_artists") or cultural.get("visual_showcase_observations"):
        artists = ", ".join(a.get("name", "") for a in cultural.get("top_artists", [])[:6] if a.get("name")) or "None"
        genres = ", ".join(g.get("name", "") for g in cultural.get("top_genres", [])[:5] if g.get("name")) or "None"
        themes = ", ".join(str(t) for t in cultural.get("cultural_themes", [])[:8] if t) or "None"
        vis_obs = cultural.get("visual_showcase_observations", [])
        panel_lines = [
            f"[bold white]Playlists Isolated:[/bold white] {len(cultural.get('playlists', []))} ({cultural.get('total_tracks_analyzed', 0)} tracks)",
            f"[bold white]Top Artists:[/bold white] {artists}",
            f"[bold white]Genres:[/bold white] {genres}",
            f"[bold white]Observable Themes:[/bold white] {themes}",
        ]
        if vis_obs:
            obs_summary = "; ".join(
                f"{o.get('platform', 'social')}: {', '.join(o.get('observed_themes', []))}"
                for o in vis_obs[:3]
            )
            panel_lines.append(f"[bold white]Visual Showcase Observations:[/bold white] {obs_summary}")
        if cultural.get("scientific_disclaimer"):
            panel_lines.append(f"[dim]{cultural['scientific_disclaimer']}[/dim]")
        console.print(Panel(
            "\n".join(panel_lines),
            title="[bold cyan]Music and pictures (context only)[/bold cyan]",
            border_style="blue",
        ))
        console.print()

    weights = report.get("scientific_weights", [])
    if weights:
        w_table = Table(title="Reference literature (about people in general, not this person)", header_style="bold green")
        w_table.add_column("Behavioral Marker", style="bold white", width=22)
        w_table.add_column("Construct", style="cyan", width=22)
        w_table.add_column("Evidence Tier", style="blue", width=24)
        w_table.add_column("Effect Size", style="green", width=18)
        w_table.add_column("Source (DOI)", style="magenta", width=26)
        w_table.add_column("Note", style="dim")

        for w in weights[:6]:
            raw_r = w.get("correlation_coefficient_r")
            if raw_r is None:
                r_display = "no verified effect size"
            else:
                n_val = w.get("sample_size_total")
                r_display = f"r={float(raw_r):.2f}" + (f", N={n_val}" if n_val is not None else "")
            w_table.add_row(
                w.get("behavioral_marker", ""),
                w.get("correlated_psychometric", ""),
                w.get("evidence_type", "THEORETICAL_BACKGROUND_NO_EFFECT_SIZE"),
                r_display,
                w.get("evidence_source", ""),
                w.get("agent_reasoning_note", "") or w.get("citation", ""),
            )
        console.print(w_table)
        console.print()


_ASK_TITLES = {
    "EVIDENCE_MATCHED": ("Answer backed by {n} quote{s}", "green"),
    "CONTESTED_EVIDENCE": ("Answer: the texts point both ways", "yellow"),
    "NO_DIRECT_ANSWER": ("No answer in the texts", "yellow"),
    "NO_RELEVANT_EVIDENCE": ("No answer in the texts", "yellow"),
    "ANSWER_NOT_SUPPORTED": ("Not shown by the texts", "red"),
    "ANSWER_CONTRADICTS_EVIDENCE": ("Not shown by the texts", "red"),
    "UNCITED_ANSWER": ("Not shown by the texts", "red"),
    "INVALID_CITATION": ("Not shown by the texts", "red"),
    "PASSAGES_ONLY": ("Closest passages (no AI provider)", "cyan"),
    "PROVIDER_FAILED": ("No answer: the AI provider did not answer", "red"),
}


def ask(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Question to ask about the target"),
) -> None:
    """Answer a question about the person from their own texts, with the quotes behind the answer."""
    dirs = resolve_existing_target(target)
    oracle = Oracle(target, dirs)
    res = oracle.ask(prompt)

    console.print(f"\n[bold cyan]Question:[/bold cyan] {prompt}")
    status = res.get("evidence_status")
    cited = res.get("cited_passages") or []
    n_quotes = len(cited)
    title, color = _ASK_TITLES.get(status, ("Answer", "green"))
    console.print(Panel(escape(res.get("answer", "")), title=f"[bold {color}]{title.format(n=n_quotes, s='' if n_quotes == 1 else 's')}[/bold {color}]", border_style=color))

    if status in ("ANSWER_NOT_SUPPORTED", "ANSWER_CONTRADICTS_EVIDENCE", "UNCITED_ANSWER"):
        console.print("[bold yellow]The passages below do not show this answer. Do not rely on it.[/bold yellow]")
    if res.get("primary_quotes") and status != "PASSAGES_ONLY":
        is_evidence = status in ("EVIDENCE_MATCHED", "CONTESTED_EVIDENCE")
        console.print(f"[bold white]{'Quotes behind the answer' if is_evidence else 'Passages searched'}:[/bold white]")
        for pc in (cited or res.get("passage_citations") or [])[:4]:
            excerpt = closest_excerpt(pc["quote"], res.get("answer", "") if is_evidence else prompt)
            console.print(f"[dim]  {escape('[' + pc['ref'] + ']')} \"{escape(excerpt)}\" ({escape(str(pc['source_id']))})[/dim]")
    console.print()
    if status == PROVIDER_FAILED:
        raise typer.Exit(1)


def _stop_without_answer(res: dict) -> None:
    """Commands that need an AI provider print one clear message and exit non-zero instead of making text up."""
    if res.get("status") in (REQUIRES_LLM_PROVIDER, PROVIDER_FAILED):
        console.print(f"[bold red]{res.get('message')}[/bold red]")
        raise typer.Exit(1)


def _require_provider(command: str) -> None:
    if provider_missing():
        console.print(f"[bold red]{needs_provider_message(command)}[/bold red]")
        raise typer.Exit(1)


_STANCE_WORDS = {
    "ACCEPT": "Would accept",
    "COUNTER": "Would refuse these terms but suggest others",
    "CONCEDE": "Would give in",
    "WALK_AWAY": "Would walk away",
    "INSUFFICIENT_EVIDENCE": "The texts do not say",
}


def _print_passages(pool: list, cited: Optional[list] = None) -> None:
    if not pool:
        return
    cited_set = set(cited or [])
    console.print("[bold]Passages from the person's texts given to the model[/bold]" + (" (★ = cited)" if cited is not None else ""))
    for p in pool:
        mark = " ★" if p.get("ref") in cited_set else ""
        console.print(f"  [dim]{p.get('ref')}{mark} ({p.get('source_id')}):[/dim] {p.get('text', '')[:220]}")
    console.print()


def _render_ensemble_result(res: dict) -> None:
    """Show the ensemble as counts: how many samples took each stance, and the passages behind it."""
    status = res.get("status")
    if status != "OK":
        console.print(Panel(str(res.get("message", status)), title=f"[bold yellow]{status}[/bold yellow]", border_style="yellow"))
        _print_passages(res.get("evidence_pool") or [])
        return

    counts = res.get("stance_counts") or {}
    valid = res.get("valid_samples")
    run = res.get("samples_run")
    table = Table(
        title=f"Stances in {valid} usable answer(s) of {run}, each from a random sample of {res.get('evidence_pool_size')} passages",
        header_style="bold magenta",
    )
    table.add_column("Stance", style="bold white", width=28)
    table.add_column("Answers", style="bold green", width=10)
    for stance, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        if count:
            table.add_row(_STANCE_WORDS.get(stance, stance), f"{count} of {valid}")
    console.print(table)
    if res.get("citations_total"):
        console.print(
            f"Passage citations: {res['citations_total'] - res.get('citations_invalid', 0)} of {res['citations_total']} "
            "pointed to a passage the model was given.\n"
        )
    for stance, info in (res.get("stance_support") or {}).items():
        body = f"[italic]{info.get('example_reaction', '')}[/italic]\n"
        for p in info.get("top_passages", []):
            body += f"\n[dim]{p['ref']} (cited {p['times_cited']} times, {p['source_id']}):[/dim] {p['text'][:220]}"
        console.print(Panel(body, title=_STANCE_WORDS.get(stance, stance), border_style="magenta"))
    console.print(f"[dim italic]{res.get('interpretation')}[/dim italic]\n")


def simulate(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    scenario: str = typer.Option(..., "--scenario", "-s", help="Scenario to simulate"),
    monte_carlo: bool = typer.Option(False, "--monte-carlo", "-m", help="Ask several times, each with a different random sample of the person's passages, and count the stances"),
    iterations: int = typer.Option(25, "--iterations", "-n", min=1, max=500, help="How many times to ask in --monte-carlo mode (at most 20 are run)"),
) -> None:
    """How the person might react to a scenario, written by the AI provider from their own passages. Needs an AI provider."""
    dirs = resolve_existing_target(target)
    _require_provider("simulate --monte-carlo" if monte_carlo else "simulate")
    sim = Simulator(target, dirs)

    if monte_carlo:
        console.print(f"\n[bold cyan]Asking {min(iterations, 20)} times:[/bold cyan] {target}")
        console.print(f"[dim]Scenario: '{scenario}'[/dim]\n")
        res = sim.simulate_monte_carlo(scenario, iterations=iterations)
        _stop_without_answer(res)
        _render_ensemble_result(res)
        return

    res = sim.simulate_scenario(scenario)
    _stop_without_answer(res)
    console.print(f"\n[bold cyan]Scenario:[/bold cyan] {scenario}")
    if res.get("status") != "OK":
        console.print(Panel(str(res.get("message")), title=f"[bold yellow]{res.get('status')}[/bold yellow]", border_style="yellow"))
        return
    console.print(Panel(
        res.get("simulation_analysis", ""),
        title=f"[bold magenta]How {target} might react[/bold magenta]",
        subtitle="[dim]written by the AI model from the passages below[/dim]",
        border_style="magenta",
    ))
    _print_passages(res.get("evidence_pool") or [], res.get("cited_passages") or [])
    if res.get("invalid_citations"):
        console.print(f"[yellow]The answer cites passages it was not given: {', '.join(res['invalid_citations'])}[/yellow]\n")


def compose(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    goal: str = typer.Option(..., "--goal", "-g", help="Communication or outreach goal"),
    context: Optional[str] = typer.Option(None, "--context", help="Additional context"),
) -> None:
    """Write a message to the person, check it against their own words, and improve it. Needs an AI provider."""
    dirs = resolve_existing_target(target)
    _require_provider("compose")
    res = Composer(target, dirs).compose_outreach(goal, context=context)
    _stop_without_answer(res)

    console.print(f"\n[bold cyan]Goal:[/bold cyan] {goal}\n")
    console.print(Panel(res.get("initial_draft", ""), title="[dim]First draft[/dim]", border_style="blue"))
    console.print(Panel(res.get("adversarial_rejection_analysis", ""), title="[bold red]Why they might turn it down[/bold red]", border_style="red"))
    console.print(Panel(res.get("optimized_final_pitch", ""), title="[bold green]Final message[/bold green]", border_style="green"))
    used = len((res.get("grounding") or {}).get("evidence_passages") or [])
    console.print(f"[dim]{used} passage(s) of {target}'s own texts were given to the model.[/dim]\n")


def _show_sources(diagnostics: dict, target: str) -> None:
    """The sentences of the person that share the most words with the reply, each with the file it comes from."""
    if not diagnostics.get("referee_gate_passed"):
        return
    close = [e for e in diagnostics.get("evidence_ledger") or [] if e.get("match_weight", 0.0) >= 0.5]
    if not close:
        console.print(f"[dim]No sentence in {escape(target)}'s texts is close to this reply.[/dim]")
        return
    console.print(f"[dim]Closest sentences in {escape(target)}'s texts:[/dim]")
    for entry in close:
        console.print(f"[dim]  \"{escape(entry['quote_snippet'])}\" ({escape(entry['source_id'])})[/dim]")


def chat(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    mode: str = typer.Option("autodetect", "--mode", "-m", help="Tone mode: autodetect, formal, informal"),
) -> None:
    """Interactive CLI digital twin chat with tone toggling."""
    print_banner()
    mode = (mode or "").strip().lower()
    if mode not in ("autodetect", "formal", "informal"):
        console.print(f"[bold red]Error:[/bold red] Invalid --mode '{mode}'. Use autodetect, formal or informal.")
        raise typer.Exit(2)
    dirs = resolve_existing_target(target)
    twin = TwinChat(target, dirs, mode=mode)

    console.print(f"[bold green]Starting Digital Twin Interactive Session for:[/bold green] [bold cyan]{target}[/bold cyan]")
    console.print(f"[dim]Mode: {mode.upper()} • Type 'exit' or 'quit' to end session.[/dim]\n")

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]")
            if not user_input.strip():
                continue
            if user_input.lower().strip() in ("exit", "quit", "q"):
                console.print("[dim]Ending digital twin chat session.[/dim]")
                break

            response = twin.respond(user_input)
            console.print(Panel(escape(response), title=f"[bold cyan]{escape(target)}[/bold cyan]", border_style="cyan"))
            diagnostics = twin.last_turn_diagnostics or {}
            if not diagnostics.get("is_pure_social_turn"):
                _show_sources(diagnostics, target)
            console.print()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Session interrupted. Exiting.[/dim]")
            break


def arena(
    targets: str = typer.Option(..., "--targets", "-t", help="Comma-separated target participant names (e.g. 'Target X, Test Target')"),
    topic: str = typer.Option(..., "--topic", "-p", help="Debate question or topic"),
    rounds: int = typer.Option(2, "--rounds", "-r", help="Number of debate rounds (1-5)"),
) -> None:
    """Let two or more twins debate a topic, each from their own words. Needs an AI provider."""
    print_banner()
    participant_list = list(dict.fromkeys(p.strip() for p in targets.split(",") if p.strip()))
    if len(participant_list) < 2:
        console.print("[bold red]Error:[/bold red] The arena needs at least 2 different participants.")
        raise typer.Exit(1)
    if not 1 <= rounds <= 5:
        console.print("[bold red]Error:[/bold red] --rounds must be between 1 and 5.")
        raise typer.Exit(2)
    for participant in participant_list:
        resolve_existing_target(participant)
    _require_provider("arena")

    console.print(f"[bold magenta]Arena:[/bold magenta] [bold cyan]{' vs '.join(participant_list)}[/bold cyan]")
    console.print(f"[bold yellow]Topic:[/bold yellow] [italic]{topic}[/italic]\n")

    debate_res = SwarmArena(participant_names=participant_list, topic=topic, rounds=rounds).run_debate()
    _stop_without_answer(debate_res)

    for turn in debate_res.get("transcript", []):
        console.print(Panel(
            turn["statement"],
            title=f"[bold cyan]Round {turn['round']}: {turn['speaker']}[/bold cyan]",
            border_style="cyan"
        ))

    synth = debate_res.get("synthesis", {})
    parts = []
    if synth.get("common_ground_points"):
        parts.append("[bold yellow]Where they agree:[/bold yellow]\n" + "\n".join(f"- {c}" for c in synth["common_ground_points"]))
    if synth.get("irreconcilable_frictions"):
        parts.append("[bold red]Where they disagree:[/bold red]\n" + "\n".join(f"- {f}" for f in synth["irreconcilable_frictions"]))
    if synth.get("emergent_synthesis"):
        parts.append(f"[bold green]Outcome:[/bold green] {synth['emergent_synthesis']}")
    console.print(Panel(
        "\n\n".join(parts) or "(no summary)",
        title="[bold magenta]Summary (written by the AI model)[/bold magenta]",
        border_style="magenta"
    ))
