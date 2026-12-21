"""
Cognitive Digital Twin, Behavioral Simulation, Multi-Agent Arena, and Reasoning CLI Commands.
"""

from __future__ import annotations

from typing import Optional

import typer
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from who.cli.commands.common import resolve_existing_target
from who.engine.arena import SwarmArena
from who.engine.composer import Composer
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.psych_insights import PsychInsights
from who.engine.simulator import Simulator
from who.engine.twin_chat import TwinChat
from who.utils.logger import console, print_banner, print_probabilistic_claim
from who.vault.vector_embedder import incompatible_index_message, index_state


def evaluate_profile(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
) -> None:
    """Run empirical evaluation of retrieval quality, profile consistency, and Temporal Holdout Brier Score."""
    print_banner()
    dirs = resolve_existing_target(target)

    evaluator = ProfileEvaluator(target, dirs)
    results = evaluator.evaluate_profile()

    score_pct = results.get("overall_score_pct")
    metrics = results.get("metrics", {})
    bt = metrics.get("temporal_holdout_backtest", {})

    table = Table(title=f"Profile Scientific Evaluation Audit: {target}", header_style="bold cyan")
    table.add_column("Evaluation Dimension", style="bold white", width=28)
    table.add_column("Score", style="green", width=14)
    table.add_column("Audit Findings", style="dim")

    table.add_row(
        "Citation Validity",
        f"{int((metrics.get('citation_validity', {}).get('score') or 0) * 100)}%",
        f"Verified in corpus: {metrics.get('citation_validity', {}).get('verified_in_corpus')} / {metrics.get('citation_validity', {}).get('quotes_checked')}",
    )
    table.add_row(
        "Profile Consistency",
        f"{int((metrics.get('profile_consistency', {}).get('score') or 0) * 100)}%",
        "Cross-layer verification across skill, mindset, and graph",
    )
    ret_m = metrics.get("retrieval_quality", {})
    ret_status = ret_m.get("index_status", "UNKNOWN")
    table.add_row(
        "Retrieval Quality",
        f"{int((ret_m.get('score') or 0) * 100)}%",
        f"Valid chunks: {ret_m.get('chunks_indexed')} • Status: {ret_status} (Recall@3: {ret_m.get('self_retrieval_recall_at_3')})",
    )
    hall_score = metrics.get("hallucination_rate", {}).get("score")
    hall_display = f"{round(hall_score * 100, 1)}%" if hall_score is not None else "N/A"
    table.add_row(
        "Hallucination Rate",
        hall_display,
        f"Status: {metrics.get('hallucination_rate', {}).get('status')}",
    )
    if bt:
        brier_val = bt.get("brier_score")
        acc_val = bt.get("holdout_accuracy_pct")
        conf_val = bt.get("empirical_confidence_score")
        drift_val = bt.get("topic_drift_jaccard")
        brier_str = f"BS={brier_val}" if brier_val is not None else "N/A"
        acc_str = f"{acc_val}%" if acc_val is not None else "N/A"
        conf_str = f"{int(conf_val * 100)}%" if conf_val is not None else "N/A"
        drift_str = f" • TopicDrift={drift_val}" if drift_val is not None else ""
        table.add_row(
            "Linguistic Consistency",
            brier_str,
            f"Holdout Accuracy: {acc_str} • Confidence: {conf_str}{drift_str} ({bt.get('calibration_tier')})",
        )

    cap_v = results.get("capability_verdicts", {})
    if cap_v:
        dec_status = (cap_v.get("behavioral_decision_holdout") or {}).get("status", "NOT_EVALUATED_NO_DECISION_LABELS")
        table.add_row(
            "Decision Prediction",
            "N/A",
            dec_status,
        )

    console.print(table)
    console.print(f"\n[bold]Overall Scientific Integrity Rating:[/bold] [bold green]{score_pct}[/bold green] ([cyan]{results.get('evaluation_verdict')}[/cyan])\n")
    if ret_status == "INDEX_INCOMPATIBLE":
        state = index_state(dirs.chroma_dir)
        console.print(incompatible_index_message(target, dirs.chroma_dir, state["index_model"], state["active_model"]) + "\n", style="yellow", markup=False)


def explain(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    claim: str = typer.Option(..., "--claim", "-c", help="Claim to trace and verify"),
) -> None:
    """Trace any claim back to primary quotes, knowledge graph paths, and confidence scores."""
    dirs = resolve_existing_target(target)
    engine = ExplainabilityEngine(target, dirs)
    res = engine.explain_claim(claim)

    graph_path_str = [" -> ".join(p) for p in res.get("graph_trace_paths", [])]
    first_path = graph_path_str[0].split(" -> ") if graph_path_str else None

    print_probabilistic_claim(
        claim=res.get("calibrated_probabilistic_statement", claim),
        confidence_score=res.get("confidence_score", 0.0),
        sources=res.get("evidence_sources", []),
        quotes=res.get("primary_quotes", []),
        graph_path=first_path,
        status=res.get("evidence_alignment_status", "UNSUPPORTED"),
        statement=res.get("required_phrasing"),
    )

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
    """Generate behavioral report citing both target quotes AND academic paper DOIs."""
    print_banner()
    dirs = resolve_existing_target(target)
    reporter = PsychInsights(target, dirs)
    report = reporter.generate_report()

    console.print(Panel(report.get("report_markdown", ""), title=f"[bold cyan]Scientific Behavioral Report: {target}[/bold cyan]", border_style="cyan"))

    table = Table(title=f"🔬 Psychoinformatic & Epistemic Metrics: {target}", header_style="bold magenta")
    table.add_column("Capability / Analysis Dimension", style="bold white", width=34)
    table.add_column("Probabilistic Inference & Grounded Finding", style="cyan")

    table.add_row(
        "Cognitive Chronomics (Circadian)",
        report.get("chronomics_statement", "Circadian drift analysis completed across daytime and nocturnal corpus segments.")
    )
    table.add_row(
        "Graph Cognitive Dissonance",
        report.get("dissonance_statement", "Knowledge graph evaluated for opposing concept clusters and [CONTRADICTS] edges.")
    )
    table.add_row(
        "Epistemic Manipulation Index",
        report.get("manipulation_statement", "Dogmatic and unsubstantiated absolutist framing tendency evaluated.")
    )
    if report.get("public_vs_private_statement"):
        table.add_row(
            "Public vs. Private Persona",
            report["public_vs_private_statement"],
        )

    console.print(table)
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
            title="[bold cyan]Cultural & Showcase Context (Supporting Signals)[/bold cyan]",
            border_style="blue",
        ))
        console.print()

    weights = report.get("scientific_weights", [])
    if weights:
        w_table = Table(title=f"📚 Reference Literature & Extracted Effect Sizes ({target})", header_style="bold green")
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


def ask(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Question to ask about the target"),
) -> None:
    """Evidence-backed Q&A answering questions about the target using Graph + Vector memory."""
    dirs = resolve_existing_target(target)
    oracle = Oracle(target, dirs)
    res = oracle.ask(prompt)

    console.print(f"\n[bold cyan]Question:[/bold cyan] {prompt}")
    console.print(Panel(res.get("answer", ""), title=f"[bold green]Oracle Answer ({int(res.get('confidence_score', 0.8) * 100)}% Confidence)[/bold green]", border_style="green"))

    status = res.get("evidence_status")
    if status == "ANSWER_NOT_SUPPORTED":
        console.print("[bold yellow]The passages below do not show this answer. Do not rely on it.[/bold yellow]")
    if res.get("primary_quotes"):
        is_evidence = status not in ("NO_DIRECT_ANSWER", "ANSWER_NOT_SUPPORTED")
        console.print(f"[bold white]{'Supporting Primary Quotes' if is_evidence else 'Passages searched'}:[/bold white]")
        for q in res.get("primary_quotes", [])[:2]:
            console.print(f"  [dim]• \"{q}\"[/dim]")
    console.print()


def _render_ensemble_result(res: dict) -> None:
    """Render an evidence-bootstrap ensemble simulation result."""
    status = res.get("status")
    if status != "OK":
        console.print(Panel(str(res.get("message", status)), title=f"[bold yellow]{status}[/bold yellow]", border_style="yellow"))
        for p in res.get("evidence_pool", []) or []:
            console.print(f"  [dim]{p.get('ref')}[/dim] {p.get('text', '')[:160]}")
        return

    dist = res.get("stance_distribution", {})
    dom = res.get("dominant_stance")
    table = Table(
        title=f"Evidence-Bootstrap Ensemble (samples={res.get('samples_run')}, pool={res.get('evidence_pool_size')} passages)",
        header_style="bold magenta",
    )
    table.add_column("Stance", style="bold white", width=24)
    table.add_column("Share", style="bold green", width=14)
    table.add_column("Distribution", style="cyan", width=22)
    for stance, share in sorted(dist.items(), key=lambda x: x[1], reverse=True):
        if not share:
            continue
        bar_len = int(share * 16)
        mark = " ★" if stance == dom else ""
        table.add_row(stance, f"{int(round(share * 100))}%{mark}", "[" + "█" * bar_len + "░" * (16 - bar_len) + "]")
    console.print(table)

    cv = res.get("citation_validity")
    console.print(
        f"[bold white]Verdict:[/bold white] [bold cyan]{res.get('verdict')}[/bold cyan] • "
        f"valid samples={res.get('valid_samples')}/{res.get('samples_run')} • "
        f"agreement={res.get('agreement')} • entropy={res.get('normalized_entropy')} • "
        f"citation validity={'n/a' if cv is None else f'{int(cv * 100)}%'}\n"
    )
    for stance, info in (res.get("stance_support") or {}).items():
        body = f"[italic]{info.get('example_reaction', '')}[/italic]\n"
        for p in info.get("top_passages", []):
            body += f"\n[dim]{p['ref']} (cited {p['times_cited']}x, {p['source_id']}):[/dim] {p['text'][:220]}"
        console.print(Panel(body, title=f"{stance} ({int(info.get('share', 0) * 100)}%)", border_style="magenta"))
    console.print(f"[dim italic]{res.get('interpretation')}[/dim italic]\n")


def simulate(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    scenario: str = typer.Option(..., "--scenario", "-s", help="Scenario to simulate"),
    monte_carlo: bool = typer.Option(False, "--monte-carlo", "-m", help="Run an ensemble simulation (evidence-bootstrap with an LLM provider; heuristic sweep offline)"),
    iterations: int = typer.Option(25, "--iterations", "-n", min=1, max=500, help="Samples (ensemble mode uses at most 20) or heuristic iterations (1-500)"),
) -> None:
    """Simulate plausible reactions and counter-moves under explicit scenario assumptions."""
    if monte_carlo and iterations < 1:
        console.print(f"[bold red]Error:[/bold red] --iterations must be >= 1, got {iterations}.")
        raise typer.Exit(1)
    dirs = resolve_existing_target(target)
    sim = Simulator(target, dirs)

    if monte_carlo:
        console.print(f"\n[bold cyan]Executing Monte Carlo Game-Theoretic Simulation:[/bold cyan] {target}")
        console.print(f"[dim]Scenario: '{scenario}' • Perturbations: N={iterations}[/dim]\n")
        res = sim.simulate_monte_carlo(scenario, iterations=iterations)
        if res.get("method") == "evidence_bootstrap_ensemble":
            _render_ensemble_result(res)
            return

        console.print(
            "[yellow]Offline / heuristic mode: hand-tuned sensitivity sweep (experimental). "
            "Configure an LLM provider for the evidence-bootstrap ensemble.[/yellow]\n"
        )
        probs = res.get("branch_probabilities", {})
        dom = res.get("dominant_branch", "")

        table = Table(title=f"🎲 Monte Carlo Decision Space Distribution (N={iterations})", header_style="bold magenta")
        table.add_column("Decision Branch", style="bold white", width=28)
        table.add_column("Probability", style="bold green", width=14)
        table.add_column("Distribution Curve", style="cyan", width=22)
        table.add_column("Epistemic Posture", style="dim")

        branch_meta = {
            "REJECT_AND_COUNTER": ("Normative rejection of asymmetric terms; demands reciprocal veto/terms.", "red"),
            "STRATEGIC_CONCESSION": ("Yields on secondary terms in exchange for verified structural guarantees.", "yellow"),
            "SUBGAME_EQUILIBRIUM_ACCEPT": ("Pareto-optimal alignment satisfies participation constraints.", "green"),
            "DEADLOCK_WALKAWAY": ("Friction exceeds loss-aversion tolerance; unilateral walkaway.", "magenta"),
        }

        for branch, pct in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            bar_len = int(pct * 16)
            bar = "█" * bar_len + "░" * (16 - bar_len)
            is_dom = " ★ DOMINANT" if branch == dom else ""
            pct_str = f"{int(pct * 100)}%{is_dom}"
            desc, _ = branch_meta.get(branch, ("", "white"))
            table.add_row(branch, pct_str, f"[{bar}]", desc)

        console.print(table)
        console.print()

        bounds = res.get("payoff_bounds", {})
        sens = res.get("critical_sensitivity", {})
        caps = res.get("caps_situational_context", {})
        dual = res.get("dual_layer_prediction", {})
        cal = res.get("calibration_metrics", {})
        stat_mech = res.get("statistical_mechanics", {})
        transp = res.get("model_transparency", {})
        kg_anchors = ", ".join(transp.get("matched_knowledge_graph_anchors", [])[:4]) or "None"
        sources_str = ", ".join(transp.get("observed_sources_used", [])) or "Default priors (no corpus)"

        payoff_summary = (
            f"[bold white]Most Likely Branch:[/bold white] [bold cyan]{dom}[/bold cyan] ({int(probs.get(dom, 0)*100)}% likelihood)\n"
            f"[bold white]Expected Heuristic Payoff (E[U]):[/bold white] [bold green]{res.get('expected_nash_payoff')}[/bold green] "
            f"[dim](P10: {bounds.get('p10')} | Median: {bounds.get('median')} | P90: {bounds.get('p90')})[/dim]\n"
            f"[bold white]Softmax over heuristic scores:[/bold white] β={stat_mech.get('inverse_temperature_beta', 3.5)} "
            f"(T={stat_mech.get('cognitive_temperature_T', 0.28)}) • Entropy S={stat_mech.get('shannon_decision_entropy_S', 0.0)} "
            f"• Soft-max score -F={stat_mech.get('helmholtz_free_energy_F', 0.0)} [{stat_mech.get('phase_regime', 'ORDERED')}]\n"
            f"[bold white]Active CAPS Context:[/bold white] [bold yellow]{caps.get('if_then_signature', '')}[/bold yellow]\n"
            f"[bold white]Stated Public Reaction:[/bold white] {dual.get('stated_public_reaction', {}).get('posture', '')}\n"
            f"[bold white]Revealed Strategic Action:[/bold white] {dual.get('revealed_strategic_action', {}).get('operational_move', '')} "
            f"[dim](Divergence Δ={dual.get('preference_divergence_index', 0.0)})[/dim]\n"
            f"[bold white]Critical Sensitivity Variable:[/bold white] [bold yellow]{sens.get('key_variable')}[/bold yellow]\n"
            f"[dim]{sens.get('finding')}[/dim]\n"
            f"[bold white]Model Type:[/bold white] Corpus-Conditioned Scenario Model (Non-Predictive) • "
            f"[bold white]Grounded Sources:[/bold white] {sources_str}\n"
            f"[bold white]Matched KG Anchors:[/bold white] {kg_anchors}\n"
            f"[bold white]Empirical Calibration:[/bold white] Brier Score={cal.get('brier_score', 0.20)} • "
            f"Stylometric JSD={cal.get('stylometric_jsd', 0.05)} • Confidence={int(res.get('confidence_score', 0.78)*100)}%"
        )
        console.print(Panel(payoff_summary, title="[bold green]📊 Heuristic Action Distribution (softmax) & Dual-Layer Prediction[/bold green]", border_style="green"))

        if res.get("strategic_synthesis"):
            console.print(Panel(res.get("strategic_synthesis", ""), title="[bold magenta]Strategic Negotiation Guidance[/bold magenta]", border_style="magenta"))
        console.print(f"[dim italic]{res.get('epistemic_qualification')}[/dim italic]\n")
    else:
        res = sim.simulate_scenario(scenario)
        caps = res.get("caps_situational_context", {})
        dual = res.get("dual_layer_prediction", {})
        cal = res.get("calibration_metrics", {})
        transp = res.get("model_transparency", {})
        kg_anchors = ", ".join(transp.get("matched_knowledge_graph_anchors", [])[:4]) or "None"
        sources_str = ", ".join(transp.get("observed_sources_used", [])) or "Default priors (no corpus)"
        console.print(f"\n[bold cyan]Simulated Scenario:[/bold cyan] {scenario}")
        console.print(Panel(
            res.get("simulation_analysis", ""),
            title=f"[bold magenta]Plausible Reaction Simulation ({int(res.get('confidence_score', 0.75) * 100)}% Calibrated Confidence | Brier={cal.get('brier_score', 0.20)})[/bold magenta]",
            border_style="magenta",
        ))
        if dual:
            console.print(Panel(
                f"[bold yellow]CAPS Rule:[/bold yellow] {caps.get('if_then_signature', '')}\n"
                f"[bold cyan]Stated Public Reaction:[/bold cyan] {dual.get('stated_public_reaction', {}).get('posture', '')}\n"
                f"[bold green]Revealed Strategic Action:[/bold green] {dual.get('revealed_strategic_action', {}).get('operational_move', '')} "
                f"(Divergence Δ={dual.get('preference_divergence_index', 0.0)})\n"
                f"[bold white]Model Type:[/bold white] Corpus-Conditioned Scenario Model (Non-Predictive) • "
                f"[bold white]Grounded Sources:[/bold white] {sources_str}\n"
                f"[bold white]Matched KG Anchors:[/bold white] {kg_anchors}",
                title="[bold cyan]🎭 Stated vs. Revealed Preference & CAPS Analysis[/bold cyan]",
                border_style="cyan",
            ))
        console.print(f"[dim italic]{res.get('epistemic_qualification')}[/dim italic]\n")


def compose(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    goal: str = typer.Option(..., "--goal", "-g", help="Communication or outreach goal"),
    context: Optional[str] = typer.Option(None, "--context", help="Additional context"),
) -> None:
    """Generate hyper-tailored outreach letters with adversarial rejection stress-testing."""
    dirs = resolve_existing_target(target)
    composer = Composer(target, dirs)
    res = composer.compose_outreach(goal, context=context)

    console.print(f"\n[bold cyan]Outreach Goal:[/bold cyan] {goal}\n")
    console.print(Panel(res.get("initial_draft", ""), title="[dim]Initial Calibrated Draft[/dim]", border_style="blue"))
    console.print(Panel(res.get("adversarial_rejection_analysis", ""), title="[bold red]Adversarial Rejection Stress-Test[/bold red]", border_style="red"))
    console.print(Panel(res.get("optimized_final_pitch", ""), title="[bold green]Optimized Final Pitch[/bold green]", border_style="green"))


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
            diag = twin.last_turn_diagnostics
            subtitle = (
                f"[dim]CAPS: {diag.get('active_caps_context', 'DIALOGUE')} • "
                f"Stylometric JSD: {diag.get('stylometric_jsd', 0.05)} • "
                f"Fidelity: {int(diag.get('stylometric_fidelity_score', 0.85)*100)}%[/dim]"
                if diag
                else None
            )
            console.print(Panel(response, title=f"[bold cyan]{target}[/bold cyan]", subtitle=subtitle, border_style="cyan"))
            console.print()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Session interrupted. Exiting.[/dim]")
            break


def arena(
    targets: str = typer.Option(..., "--targets", "-t", help="Comma-separated target participant names (e.g. 'Target X, Test Target')"),
    topic: str = typer.Option(..., "--topic", "-p", help="Debate proposition, dilemma, or policy question"),
    rounds: int = typer.Option(2, "--rounds", "-r", help="Number of multi-agent debate rounds (1-5)"),
) -> None:
    """Convene multiple digital twins into an interactive debate arena tracking consensus divergence."""
    print_banner()
    participant_list = list(dict.fromkeys(p.strip() for p in targets.split(",") if p.strip()))
    if len(participant_list) < 2:
        console.print("[bold red]Error:[/bold red] Swarm Arena requires at least 2 distinct target participants.")
        raise typer.Exit(1)
    if not 1 <= rounds <= 5:
        console.print("[bold red]Error:[/bold red] --rounds must be between 1 and 5.")
        raise typer.Exit(2)
    for participant in participant_list:
        resolve_existing_target(participant)

    console.print(f"[bold magenta]⚔️ Initiating Swarm Arena Debate:[/bold magenta] [bold cyan]{' vs '.join(participant_list)}[/bold cyan]")
    console.print(f"[bold yellow]Proposition:[/bold yellow] [italic]{topic}[/italic]\n")

    swarm = SwarmArena(participant_names=participant_list, topic=topic, rounds=rounds)
    debate_res = swarm.run_debate()

    for turn in debate_res.get("transcript", []):
        console.print(Panel(
            turn["statement"],
            title=f"[bold cyan]Round {turn['round']}: {turn['speaker']}[/bold cyan]",
            border_style="cyan"
        ))

    synth = debate_res.get("synthesis", {})
    ising = debate_res.get("coupled_ising_physics", {})
    common_pts = "\n".join(f"- {c}" for c in synth.get("common_ground_points", []))
    friction_pts = "\n".join(f"- {f}" for f in synth.get("irreconcilable_frictions", []))

    console.print(Panel(
        f"[bold]Consensus Score:[/bold] [green]{synth.get('consensus_score_pct', 55)}%[/green] | "
        f"[bold]Divergence / Friction:[/bold] [red]{synth.get('consensus_divergence_pct', 45)}%[/red]\n"
        f"[bold]Weighted Disagreement Score (H_AB):[/bold] [cyan]{ising.get('final_hamiltonian_H_AB', 0.0)}[/cyan] "
        f"(ΔH={ising.get('hamiltonian_energy_shift_delta_H', 0.0)}) • "
        f"[bold]Mean Agreement (q_AB):[/bold] {ising.get('edwards_anderson_overlap_q_AB', 0.0)} • "
        f"[bold]Discourse JSD:[/bold] {ising.get('inter_agent_discourse_jsd', 0.0)} "
        f"[dim][{ising.get('phase_equilibrium_verdict', 'METASTABLE')}][/dim]\n\n"
        f"[bold yellow]Common Ground:[/bold yellow]\n{common_pts}\n\n"
        f"[bold red]Key Frictions:[/bold red]\n{friction_pts}\n\n"
        f"[bold green]Emergent Synthesis:[/bold green] {synth.get('emergent_synthesis', '')}",
        title="[bold magenta]📊 Swarm Arena Consensus & Heuristic Agreement Report[/bold magenta]",
        border_style="magenta"
    ))
