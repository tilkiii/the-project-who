"""
Vault, Knowledge Graph, Vector Embedding, and Autonomous Learning CLI Commands.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

import typer
from rich.panel import Panel
from rich.table import Table

from who.cli.commands.common import resolve_existing_target
from who.config import ProfileSlugCollisionError, _is_tracked_demo_profile, settings
from who.learn.academic_researcher import AcademicResearcher
from who.learn.feature_extractor import FeatureExtractor
from who.learn.prompt_optimizer import PromptOptimizer
from who.learn.skill_synthesizer import SkillSynthesizer
from who.learn.topic_mapper import TopicMapper
from who.utils.logger import console, print_banner
from who.utils.provenance import (
    extract_target_primary_passages,
    inventory_legacy_raw_files,
    is_excluded_non_primary_corpus_file,
    parse_yaml_frontmatter_and_body,
)
from who.utils.text_cleaner import is_boilerplate_or_junk
from who.vault.graph_analytics import GraphAnalytics
from who.vault.graph_builder import GraphBuilder
from who.vault.graph_store import GraphStore
from who.vault.mindset_profiler import MindsetProfiler
from who.vault.vector_embedder import VectorEmbedder, embeddings_leave_this_computer, index_state


def _parse_doc_metadata(fpath: Path, content: str) -> dict:
    """Extract visibility and source_type from YAML frontmatter or filename conventions."""
    vis = ""
    src_type = ""
    fm_match = re.match(r"^---\s*\n(.*?)\n---", content, re.DOTALL)
    if fm_match:
        for raw_ln in fm_match.group(1).splitlines():
            if ":" not in raw_ln:
                continue
            k, v = raw_ln.split(":", 1)
            k_low = k.strip().lower()
            if k_low == "visibility":
                vis = v.strip().lower()
            elif k_low == "source_type":
                src_type = v.strip().lower()

    if not vis:
        if fpath.name.startswith("dialogue_"):
            vis = "private_dialogue"
        elif fpath.name.startswith(("social_", "web_")) or src_type in (
            "web_article",
            "rss_entry",
            "social_public_text",
            "social_visual_caption",
        ):
            vis = "public_persona"
        else:
            vis = "unspecified"
    return {"visibility": vis, "source_type": src_type or "document"}


def learn(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    research: Optional[bool] = typer.Option(
        None,
        "--research/--no-research",
        help=(
            "Query public literature APIs (arXiv, PubMed, Semantic Scholar, Crossref); queries may include up to two "
            "top topic keywords from the corpus. "
            "Default: on with an LLM provider, OFF when WHO_PROVIDER=offline (no network)."
        ),
    ),
) -> None:
    """Analyze target features, model topic trajectories, and synthesize scientific skills."""
    print_banner()
    try:
        dirs = settings.get_target_dirs(target, create=False)
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)
    doc_files = (
        sorted(
            list(dirs.raw_data_dir.glob("*.md")) + list(dirs.raw_data_dir.glob("*.txt")),
            key=lambda p: p.name,
        )
        if dirs.raw_data_dir.exists()
        else []
    )
    if not doc_files:
        console.print("[bold red]No raw data found in profile.[/bold red] Run [cyan]who-twin harvest[/cyan] first.")
        raise typer.Exit(1)
    try:
        dirs.ensure_exists()
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)
    console.print(f"[bold green]Executing Autonomous Learning & Optimization for:[/bold green] [bold cyan]{target}[/bold cyan]\n")

    legacy_inv = inventory_legacy_raw_files(dirs)
    if legacy_inv.get("legacy_excluded_files"):
        n_excl = len(legacy_inv["legacy_excluded_files"])
        console.print(
            f"[yellow]Notice:[/yellow] {n_excl} legacy/non-primary file(s) excluded from TARGET_PRIMARY learning "
            f"(preserved on disk; see [cyan]{dirs.vault_dir / 'legacy_corpus_inventory.json'}[/cyan]).\n"
        )

    docs = []
    texts = []
    for df in doc_files:
        try:
            content = df.read_text(encoding="utf-8")
            fm, _, _ = parse_yaml_frontmatter_and_body(content)
            is_excl, _ = is_excluded_non_primary_corpus_file(df.name, fm)
            if is_excl:
                continue
            meta = _parse_doc_metadata(df, content)
            clean_target_text = FeatureExtractor._extract_target_body(content, source_id=df.name)
            if clean_target_text.strip():
                docs.append({
                    "content": clean_target_text,
                    "raw_content": content,
                    "target_content": clean_target_text,
                    "file_name": df.name,
                    "source_id": df.name,
                    "visibility": meta["visibility"],
                    "source_type": meta["source_type"],
                })
                texts.append(clean_target_text)
        except Exception:
            pass

    if not texts:
        console.print(
            "[bold red]EMPTY_CORPUS:[/bold red] 0 passages attributed to the target in raw_data/. "
            "No profile is generated from an empty corpus (it would only contain built-in defaults). "
            "Re-run [cyan]who-twin harvest[/cyan] with --authorship self|interview or --chat-logs --target-alias."
        )
        raise typer.Exit(1)

    # 1. Feature Extraction
    console.print("[*] Extracting negation-aware psychometrics, Bayesian 95% credible intervals, CAPS matrix, and chronomics...")
    fe = FeatureExtractor(output_dir=dirs.learned_skills_dir)
    features = fe.extract_features(texts, documents=docs)

    # 2. Topic Modeling & Evolution
    console.print("[*] Modeling topic clusters and temporal trajectories...")
    tm = TopicMapper(output_dir=dirs.learned_skills_dir)
    topic_res = tm.extract_topics(docs, nr_topics=5)
    topics = topic_res.get("topics", [])
    topic_method = topic_res.get("method", "unknown")
    console.print(
        "[dim]    Topic model: "
        + ("BERTopic" if topic_method == "bertopic" else "TF-IDF co-occurrence fallback (BERTopic not installed or failed)")
        + "[/dim]"
    )

    # 3. Autonomous Academic Literature Research
    do_research = research if research is not None else settings.active_provider != "offline"
    if do_research:
        console.print(
            "[*] Querying public scientific repositories (arXiv, PubMed, Semantic Scholar, Crossref) "
            "with research terms (may include up to two top topic keywords from the corpus; no passages are sent)..."
        )
        ar = AcademicResearcher(output_dir=dirs.learned_skills_dir)
        lit = ar.research_markers(features, topics, max_papers_per_query=2)
    else:
        console.print(
            "[*] Literature research skipped (offline mode: no network calls). "
            "Pass [cyan]--research[/cyan] to allow it."
        )
        lit = []

    # 4. Skill Synthesis
    console.print("[*] Compiling evidence-backed behavioral mapping skill...")
    ss = SkillSynthesizer(output_dir=dirs.learned_skills_dir)
    skill = ss.synthesize_mapping_skill(target, features, topics, lit)

    # 5. Prompt Template Compilation
    console.print("[*] Compiling target prompt templates and evaluation thresholds...")
    po = PromptOptimizer(output_dir=dirs.learned_skills_dir)
    po.optimize_prompts(target, skill)

    # Display Results Table
    table = Table(title=f"Learned Behavioral Architecture: {target}", header_style="bold cyan")
    table.add_column("Category", style="bold white", width=28)
    table.add_column("Observed Empirical Value", style="white")

    cog_style = skill.get("behavioral_profile", {}).get("cognitive_style", "Empirical")
    social_orient = skill.get("behavioral_profile", {}).get("social_orientation", "Balanced")
    cal_ratio = skill.get("behavioral_profile", {}).get("calibration_ratio", 1.0)
    top_terms = ", ".join(features.get("top_characteristic_terms", [])[:6])

    manip = features.get("epistemic_manipulation_index", {})
    manip_ci = manip.get("credible_interval_95", [0.0, 1.0])
    loss_av = features.get("loss_aversion_index", {})
    loss_ci = loss_av.get("credible_interval_95", [1.0, 2.5])
    pref = features.get("stated_vs_revealed_preference", {})
    caps = features.get("caps_contextual_matrix", {})
    chron = features.get("chronomics", {}).get("circadian_drift_summary", {})

    table.add_row("Cognitive Style", f"[bold green]{cog_style}[/bold green]")
    table.add_row("Social Orientation", social_orient)
    table.add_row("Epistemic Calibration", f"{cal_ratio} (tentative/certainty marker ratio)")
    table.add_row(
        "Manipulation Index (95% CI)",
        f"{manip.get('score_pct', '0%')} [95% CI: {manip_ci[0]}–{manip_ci[1]}] ({manip.get('risk_tier', 'EMPIRICALLY_CALIBRATED')})"
    )
    table.add_row(
        "Loss Aversion β (95% CI)",
        f"β={loss_av.get('estimated_score', 1.5)} [95% CI: {loss_ci[0]}–{loss_ci[1]}] ({loss_av.get('evidence_density_tier', 'MODERATE')})"
    )
    if pref:
        table.add_row(
            "Stated vs. Revealed Pref.",
            f"Δ={pref.get('preference_divergence_index', 0.0)} ({pref.get('verdict', 'CONGRUENT_ACTION_AND_RHETORIC')})"
        )
    if caps:
        table.add_row(
            "CAPS Contextual Plasticity",
            f"Plasticity={caps.get('contextual_plasticity_index', 0.0)} across {len(caps.get('if_then_signatures', []))} IF-THEN domains"
        )
    pub_priv = features.get("public_vs_private_divergence", {})
    if pub_priv.get("available"):
        table.add_row(
            "Public vs. Private Persona",
            f"Δ={pub_priv.get('divergence_index')} ({pub_priv.get('verdict')})"
        )
    if chron:
        table.add_row(
            "Circadian Epistemic Drift",
            f"Night epistemic filter shift: {chron.get('epistemic_filter_decay_pct', 0)}%, TTR shift: {chron.get('lexical_diversity_decay_pct', 0)}%"
        )
    table.add_row("Characteristic Terms", top_terms or "empirical analysis")
    table.add_row(
        "Academic Research Agent",
        f"{len(lit)} papers parsed" if do_research else "skipped (offline mode, no network)",
    )

    console.print(table)
    console.print(f"[bold green]Learning phase completed.[/bold green] Next step: [cyan]who-twin build-vault --target \"{target}\"[/cyan]\n")


def topics(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
) -> None:
    """Display topic evolution, emergence, persistence, and abandonment trajectory."""
    print_banner()
    dirs = resolve_existing_target(target)
    topics_file = dirs.learned_skills_dir / "topics.json"
    evo_file = dirs.learned_skills_dir / "topic_evolution.json"

    if not topics_file.exists() or not evo_file.exists():
        console.print("[bold red]Topic models not found.[/bold red] Run [cyan]who-twin learn[/cyan] first.")
        if _is_tracked_demo_profile(dirs.target_slug, dirs.raw_data_dir):
            console.print(
                "[dim]The bundled Target X demo ships without a topic model and is read-only, so `learn` is refused. "
                "Copy profiles/target_x under another name, or set WHO_ALLOW_DEMO_WRITE=1, then run learn.[/dim]"
            )
        raise typer.Exit(1)

    with open(topics_file, "r", encoding="utf-8") as f:
        t_data = json.load(f)
    with open(evo_file, "r", encoding="utf-8") as f:
        e_data = json.load(f)

    # Table of Core Topics
    method_label = {
        "bertopic": "BERTopic",
        "tfidf_cooccurrence_fallback": "TF-IDF Fallback",
    }.get(str(t_data.get("method", "")), "Topic")
    table = Table(title=f"{method_label} Clusters & Evolution: {target}", header_style="bold cyan")
    table.add_column("Topic ID", width=10)
    table.add_column("Topic Theme", style="bold white")
    table.add_column("Keywords", style="dim")
    table.add_column("Trajectory", style="cyan")

    persistent_names = {p["topic"] for p in e_data.get("persistent_core_topics", [])}
    emerging_names = {p["topic"] for p in e_data.get("emerging_topics", [])}
    abandoned_names = {p["topic"] for p in e_data.get("abandoned_topics", [])}

    for t in t_data.get("topics", []):
        t_name = t.get("name")
        traj = "Persistent Core" if t_name in persistent_names else (
            "Emerging Focus" if t_name in emerging_names else (
                "Abandoned" if t_name in abandoned_names else "Stable"
            )
        )
        color = "green" if "Persistent" in traj else ("cyan" if "Emerging" in traj else "yellow")
        table.add_row(
            str(t.get("topic_id")),
            t_name,
            ", ".join(t.get("keywords", [])[:5]),
            f"[{color}]{traj}[/{color}]",
        )

    console.print(table)
    console.print(f"\n[italic cyan]Evolution Summary:[/italic cyan] {e_data.get('summary', '')}\n")

    # 2. Render Cognitive Chronomics (Circadian Drift)
    chron_file = dirs.learned_skills_dir / "chronomics.json"
    chron_data = {}
    if chron_file.exists():
        try:
            with open(chron_file, "r", encoding="utf-8") as f:
                chron_data = json.load(f)
        except Exception:
            pass
    elif (dirs.learned_skills_dir / "features.json").exists():
        try:
            with open(dirs.learned_skills_dir / "features.json", "r", encoding="utf-8") as f:
                chron_data = json.load(f).get("chronomics", {})
        except Exception:
            pass

    if chron_data and chron_data.get("metrics_by_window"):
        c_table = Table(title=f"⏰ Cognitive Chronomics: Circadian Drift Analysis ({target})", header_style="bold yellow")
        c_table.add_column("Circadian Window", style="bold white", width=18)
        c_table.add_column("Time Range", style="dim", width=16)
        c_table.add_column("Lexical Diversity (TTR)", style="green", width=22)
        c_table.add_column("Epistemic Calibration", style="cyan", width=22)
        c_table.add_column("Certainty / 1k", style="magenta", width=16)
        c_table.add_column("Critical Tone / 1k", style="red", width=18)

        hour_labels = {
            "NIGHT": "00:00 - 05:00",
            "MORNING": "05:00 - 09:00",
            "DAY": "09:00 - 18:00",
            "EVENING": "18:00 - 24:00",
        }
        for win, metrics in chron_data.get("metrics_by_window", {}).items():
            if metrics.get("total_words", 0) > 0:
                c_table.add_row(
                    win,
                    hour_labels.get(win, ""),
                    str(metrics.get("type_token_ratio", 0.0)),
                    str(metrics.get("epistemic_calibration_ratio", 1.0)),
                    str(metrics.get("certainty_density", 0.0)),
                    str(metrics.get("critical_density", 0.0)),
                )
        console.print(c_table)

        if chron_data.get("probabilistic_statement"):
            console.print(Panel(
                f"[yellow]{chron_data.get('probabilistic_statement')}[/yellow]",
                title="[bold yellow]Circadian Cognitive Drift Report[/bold yellow]",
                border_style="yellow"
            ))
        console.print()


def _load_target_documents(doc_files: List[Path], target: str) -> Tuple[List[dict], List[List[str]]]:
    """Read the target's own passages (for the index and the graph) and candidate quotes per document."""
    documents = []
    quotes_by_doc: List[List[str]] = []
    for df in doc_files:
        try:
            content = df.read_text(encoding="utf-8")
            fm, _, _ = parse_yaml_frontmatter_and_body(content)
            is_excl, _ = is_excluded_non_primary_corpus_file(df.name, fm)
            if is_excl:
                continue
            meta = _parse_doc_metadata(df, content)
            target_passages = extract_target_primary_passages(
                content, target_name=target, source_id=df.name
            )
            clean_body = "\n".join(p["text"] for p in target_passages if p.get("text"))
            if clean_body.strip():
                documents.append({
                    "content": clean_body,
                    "file_name": df.name,
                    "source_id": df.name,
                    "visibility": meta["visibility"],
                    "source_type": meta["source_type"],
                    "speaker": "TARGET_PRIMARY",
                    "passages": target_passages,
                })
            doc_quotes: List[str] = []
            seen_doc_q: set[str] = set()
            for p in target_passages:
                line = str(p.get("text") or "").strip()
                if len(line) > 30 and not is_boilerplate_or_junk(line) and line not in seen_doc_q:
                    seen_doc_q.add(line)
                    doc_quotes.append(line)
            if doc_quotes:
                # Spread picks across early, middle, and late positions within each file
                if len(doc_quotes) > 5:
                    step_q = len(doc_quotes) / 5.0
                    doc_quotes = [doc_quotes[int(k * step_q)] for k in range(5)]
                quotes_by_doc.append(doc_quotes)
        except Exception:
            pass
    return documents, quotes_by_doc


def _print_empty_corpus(what: str) -> None:
    console.print(
        "[bold red]EMPTY_CORPUS:[/bold red] 0 passages attributed to the target in raw_data/. "
        f"The {what} is not built from an empty corpus. Re-run [cyan]who-twin harvest[/cyan] with "
        "--authorship self|interview or --chat-logs --target-alias."
    )


def build_vault(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
) -> None:
    """Construct Knowledge Graph, execute graph analytics, embed vectors, and synthesize mindset."""
    print_banner()
    try:
        dirs = settings.get_target_dirs(target, create=False)
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    # Read documents before creating target directories on missing profiles
    doc_files = (
        sorted(
            list(dirs.raw_data_dir.glob("*.md")) + list(dirs.raw_data_dir.glob("*.txt")),
            key=lambda p: p.name,
        )
        if dirs.raw_data_dir.exists()
        else []
    )
    if not doc_files:
        console.print("[bold red]No raw documents found.[/bold red] Run [cyan]who-twin harvest[/cyan] first.")
        raise typer.Exit(1)
    try:
        dirs.ensure_exists()
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)
    console.print(f"[bold green]Constructing Multilayer Vault for:[/bold green] [bold cyan]{target}[/bold cyan]\n")

    legacy_inv = inventory_legacy_raw_files(dirs)
    if legacy_inv.get("legacy_excluded_files"):
        n_excl = len(legacy_inv["legacy_excluded_files"])
        console.print(
            f"[yellow]Notice:[/yellow] {n_excl} legacy/non-primary file(s) excluded from Vault indexing "
            f"(preserved on disk; see [cyan]{dirs.vault_dir / 'legacy_corpus_inventory.json'}[/cyan]).\n"
        )

    documents, quotes_by_doc = _load_target_documents(doc_files, target)

    if not documents:
        _print_empty_corpus("vault")
        raise typer.Exit(1)

    # Round-robin stratified quote selection across all documents in chronological/filename order
    sample_quotes: List[str] = []
    q_round = 0
    while len(sample_quotes) < 15 and quotes_by_doc:
        added_this_round = False
        for dq in quotes_by_doc:
            if q_round < len(dq):
                cand_q = dq[q_round]
                if cand_q not in sample_quotes:
                    sample_quotes.append(cand_q)
                    added_this_round = True
                    if len(sample_quotes) >= 15:
                        break
        if not added_this_round:
            break
        q_round += 1

    # 1. Build Knowledge Graph
    console.print("[*] Extracting LightRAG entities and conceptual relationships...")
    gb = GraphBuilder(target)
    graph_elements = gb.extract_from_corpus(documents)

    # 2. Persist in Graph Store (Neo4j or Local NetworkX)
    gs = GraphStore(target, vault_dir=dirs.vault_dir)
    graph_backend = "Neo4j Graph Store" if gs.connected_to_neo4j else "Local NetworkX Graph Store"
    console.print(f"[*] Persisting and indexing nodes in {graph_backend}...")
    gs.store_graph(graph_elements.get("entities", []), graph_elements.get("relationships", []), replace=True)

    # 3. Graph Data Science (GDS) Analytics
    console.print("[*] Running PageRank, centrality, community detection, and signed-graph balance analytics...")
    ga = GraphAnalytics(gs, vault_dir=dirs.vault_dir)
    graph_metrics = ga.run_analytics()

    # 4. Embed into Vector Memory (ChromaDB or Local Cosine Fallback)
    ve = VectorEmbedder(target, chroma_dir=dirs.chroma_dir)
    total_chunks = ve.add_documents(documents, replace=True)
    vector_backend = "ChromaDB" if ve.collection is not None else "Local Cosine Vector Index"
    console.print(f"[*] Embedded {total_chunks} text chunks into {vector_backend}...")

    # 5. Synthesize Mindset Profile & ElizaOS character.json
    console.print("[*] Synthesizing character.json (ElizaOS standard) and mindset profile...")
    skill_file = dirs.learned_skills_dir / "generated_mapping_skill.json"
    skill_data = {}
    if skill_file.exists():
        with open(skill_file, "r", encoding="utf-8") as f:
            skill_data = json.load(f)

    fe_file = dirs.learned_skills_dir / "features.json"
    features_data = {}
    if fe_file.exists():
        try:
            with open(fe_file, "r", encoding="utf-8") as f:
                features_data = json.load(f)
        except Exception:
            pass

    mp = MindsetProfiler(target, vault_dir=dirs.vault_dir)
    mp.build_profile(
        mapping_skill=skill_data,
        graph_metrics=graph_metrics,
        sample_quotes=sample_quotes,
        features=features_data,
        preserve_existing_quotes=False,
    )

    gs.close()

    # Summary Panel
    console.print(
        Panel(
            f"[bold green]Vault Built Successfully for {target}![/bold green]\n\n"
            f"• Knowledge Graph ({graph_backend}): [cyan]{graph_metrics.get('total_nodes')} nodes[/cyan], [cyan]{graph_metrics.get('total_relationships')} relationships[/cyan]\n"
            f"• Vector Chunks ({vector_backend}): [cyan]{total_chunks} chunks indexed[/cyan]\n"
            f"• Artifacts Generated: character.json, mindset_summary.md, graph_metrics.json, cognitive_evidence_report.md\n"
            f"• Location: [dim]{dirs.vault_dir}[/dim]",
            border_style="green",
        )
    )


def reindex(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
) -> None:
    """Rebuild only the search index with the active AI provider (after switching providers, for example)."""
    dirs = resolve_existing_target(target)
    doc_files = sorted([*dirs.raw_data_dir.glob("*.md"), *dirs.raw_data_dir.glob("*.txt")], key=lambda p: p.name)
    documents, _ = _load_target_documents(doc_files, target)
    if not documents:
        _print_empty_corpus("search index")
        raise typer.Exit(1)
    dirs.ensure_exists()  # refuses to change the bundled demo profile

    before = index_state(dirs.chroma_dir)
    if embeddings_leave_this_computer():
        console.print(
            f"[yellow]Note:[/yellow] {target}'s own passages are sent to {settings.active_provider_name} to build the index."
        )
    console.print(f"Building the search index for [bold cyan]{target}[/bold cyan] with {before['active_model']}...")
    try:
        ve = VectorEmbedder(target, chroma_dir=dirs.chroma_dir)
        total = ve.add_documents(documents, replace=True, strict_backend=True, require_provider_embeddings=True)
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc} The previous search index was kept.")
        raise typer.Exit(1) from exc

    # Read the files again: success is reported only for what is really on disk.
    try:
        meta = json.loads((dirs.chroma_dir / "vector_index_meta.json").read_text(encoding="utf-8"))
        chunks = json.loads((dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8"))
        saved = len(chunks) == total and all(len(c["embedding"]) == meta["dimension"] for c in chunks)
        saved = saved and (ve.collection is None or ve.collection.count() == total)
    except (OSError, ValueError, KeyError, TypeError):
        saved = False
    if not saved:
        console.print(f"[bold red]Error:[/bold red] The search index could not be saved completely in {dirs.chroma_dir}. Run reindex again.")
        raise typer.Exit(1)
    console.print(
        f"[bold green]Search index rebuilt:[/bold green] {total} passage(s), "
        f"{before['index_model'] or 'no index'} -> {meta.get('embedding_model')}."
    )


def graph(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
) -> None:
    """Inspect knowledge graph metrics, influential concepts, and community clusters."""
    print_banner()
    dirs = resolve_existing_target(target)
    metrics_file = dirs.vault_dir / "graph_metrics.json"

    if not metrics_file.exists():
        console.print("[bold red]Graph metrics not found.[/bold red] Run [cyan]who-twin build-vault[/cyan] first.")
        raise typer.Exit(1)

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Render top influential concepts
    table = Table(title=f"Knowledge Graph Analytics (GDS): {target}", header_style="bold cyan")
    table.add_column("Concept / Entity", style="bold white")
    table.add_column("Type", style="dim")
    table.add_column("PageRank", style="green")
    table.add_column("Betweenness", style="cyan")
    table.add_column("Degree Centrality", style="yellow")

    top_nodes = metrics.get("top_influential_concepts") or []
    legacy_schema = False
    if not top_nodes and metrics.get("top_influencers"):
        # Legacy graph_metrics.json (e.g. the bundled demo): [{"name", "score"}] instead of full GDS metrics
        legacy_schema = True
        top_nodes = [
            {"node": n.get("name"), "type": n.get("type", "Concept"), "pagerank": n.get("score")}
            for n in metrics.get("top_influencers", [])
            if isinstance(n, dict)
        ]

    def _fmt(value: object) -> str:
        return "–" if value is None else str(value)

    for node in top_nodes[:8]:
        table.add_row(
            _fmt(node.get("node")),
            _fmt(node.get("type")),
            _fmt(node.get("pagerank")),
            _fmt(node.get("betweenness_centrality")),
            _fmt(node.get("degree_centrality")),
        )

    console.print(table)
    if legacy_schema:
        console.print(
            f"[dim]Legacy graph metrics file: {metrics.get('total_nodes', '?')} nodes, "
            f"{metrics.get('total_relationships', '?')} relationships, density {metrics.get('density', '?')}. "
            "Only influence scores are stored; rebuild with who-twin build-vault for full centrality metrics.[/dim]"
        )
    elif not top_nodes:
        console.print("[yellow]No concept metrics stored in graph_metrics.json.[/yellow] Run [cyan]who-twin build-vault[/cyan].")

    # Render community clusters
    clusters = metrics.get("community_clusters", [])
    if clusters:
        c_table = Table(title="Concept Community Clusters (Louvain / Modularity)", header_style="bold magenta")
        c_table.add_column("Cluster ID", width=12)
        c_table.add_column("Size", width=8)
        c_table.add_column("Core Members", style="white")

        for cl in clusters[:5]:
            c_table.add_row(str(cl.get("cluster_id")), str(cl.get("size")), ", ".join(cl.get("members", [])[:6]))
        console.print(c_table)

    # Render Cognitive Dissonance Clusters ([CONTRADICTS])
    cog_diss = metrics.get("cognitive_dissonance", {})
    diss_clusters = cog_diss.get("dissonance_clusters", [])
    if diss_clusters:
        d_table = Table(title=f"⚡ Graph-Driven Cognitive Dissonance Tensions ([CONTRADICTS]): {target}", header_style="bold red")
        d_table.add_column("Cluster ID", width=10)
        d_table.add_column("Conflicting Concepts / Nodes", style="bold white", width=34)
        d_table.add_column("Dissonance Score", style="red", width=16)
        d_table.add_column("Conflict Summary", style="dim")

        for cl in diss_clusters:
            d_table.add_row(
                str(cl.get("cluster_id")),
                " ⚡ ".join(cl.get("concepts", [])[:3]),
                f"{int(cl.get('mean_dissonance_score', 0) * 100)}%",
                cl.get("primary_conflict", ""),
            )
        console.print(d_table)

    if cog_diss.get("probabilistic_statement"):
        console.print(Panel(
            f"[bold red]{cog_diss.get('probabilistic_statement')}[/bold red]",
            title="[bold red]Cognitive Dissonance Clusters & Tension Summary[/bold red]",
            border_style="red"
        ))

    net_phys = metrics.get("network_physics", {})
    if net_phys:
        ising = net_phys.get("ising_spin_glass", {})
        spec = net_phys.get("spectral_laplacian", {})
        console.print(Panel(
            f"[bold white]Signed-Graph Balance Energy (Ising-style, H):[/bold white] [cyan]{ising.get('hamiltonian_ground_energy_H', 0.0)}[/cyan] • "
            f"[bold white]Frustrated Bonds:[/bold white] [red]{ising.get('frustrated_bonds_count', 0)}[/red] • "
            f"[bold white]Structural Frustration (Φ):[/bold white] [yellow]{ising.get('structural_frustration_index', 0.0)}[/yellow]\n"
            f"[bold white]Spectral Algebraic Connectivity (Fiedler λ₂):[/bold white] [green]{spec.get('algebraic_connectivity_lambda2', 0.0)}[/green] • "
            f"[bold white]Spectral Radius (λ_max):[/bold white] {spec.get('spectral_radius_lambda_max', 0.0)} "
            f"[dim]({spec.get('topology_regime', 'MODULAR')})[/dim]",
            title="[bold cyan]🔗 Signed-Graph Structural Balance (Ising-style energy & Spectral Laplacian)[/bold cyan]",
            border_style="cyan",
        ))
    console.print()


def graph_export(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Target JSON output path"),
) -> None:
    """Export the complete Knowledge Graph to a JSON file."""
    dirs = resolve_existing_target(target)
    gs = GraphStore(target, vault_dir=dirs.vault_dir)
    if not dirs.vault_dir.exists() and len(gs.get_all_nodes()) == 0:
        gs.close()
        console.print(f"[bold red]Knowledge Graph not found for '{target}'.[/bold red] Run [cyan]who-twin build-vault[/cyan] first.")
        raise typer.Exit(1)

    data = gs.export_graph_json(write_to_vault=(output is None))
    gs.close()

    dest = Path(output) if output else dirs.vault_dir / "concept_network.json"
    if output:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    console.print(f"[bold green]Knowledge Graph exported to:[/bold green] {dest} ({len(data.get('nodes', []))} nodes, {len(data.get('relationships', []))} edges)")


def research(
    topic: Optional[str] = typer.Option(None, "--topic", "-q", help="Academic topic, query, or proposition to research"),
    target: Optional[str] = typer.Option(None, "--target", "-t", help="Target individual to ground with empirical literature"),
    sources: str = typer.Option("arxiv,pubmed,semantic_scholar", "--sources", "-s", help="Comma-separated repositories: arxiv, pubmed, semantic_scholar, crossref"),
    limit: int = typer.Option(3, "--limit", "-n", help="Max papers per repository"),
    ingest: bool = typer.Option(False, "--ingest", help="Ingest retrieved papers into target's raw_data corpus for Knowledge Graph"),
    export: Optional[str] = typer.Option(None, "--export", "-o", help="Path to export formatted literature review markdown"),
) -> None:
    """Autonomously research scientific literature from arXiv, PubMed, and Semantic Scholar."""
    print_banner()

    if not topic and not target:
        console.print("[bold red]Error:[/bold red] Please provide either --topic / -q or --target / -t.")
        raise typer.Exit(1)

    if ingest and not target:
        console.print("[bold red]Error:[/bold red] --ingest needs --target / -t (the profile to ingest the papers into).")
        raise typer.Exit(2)
    if ingest and not (topic and topic.strip()):
        # Topic-model labels are not meaningful search queries; ingesting their results would
        # pollute the target corpus with unrelated third-party papers.
        console.print(
            "[bold red]Error:[/bold red] --ingest requires an explicit --topic / -q. "
            "Papers are only ingested for a query you chose."
        )
        raise typer.Exit(2)

    query_topic = topic.strip() if topic else None
    output_dir = None
    target_dirs = None

    if target:
        resolve_existing_target(target)
        # Research results are saved into the profile, so the write guard applies
        # (clean error for the read-only demo profile).
        target_dirs = settings.get_target_dirs(target)
        output_dir = target_dirs.learned_skills_dir

        if not query_topic:
            t_file = target_dirs.learned_skills_dir / "topics.json"
            if t_file.exists():
                try:
                    with open(t_file, "r", encoding="utf-8") as f:
                        t_data = json.load(f)
                    first_topic = t_data.get("topics", [{}])[0].get("name")
                    if first_topic:
                        query_topic = first_topic
                        console.print(
                            f"[dim]No --topic given: using the profile's first topic label '{first_topic}' as the query. "
                            "Pass --topic for a precise search.[/dim]"
                        )
                except Exception:
                    pass
            if not query_topic:
                console.print(
                    "[bold red]Error:[/bold red] No --topic given and the profile has no topic model to derive one from. "
                    "Pass --topic / -q."
                )
                raise typer.Exit(2)

    console.print(f"[bold green]Initiating Autonomous Academic Research for:[/bold green] [bold cyan]{query_topic}[/bold cyan]")
    source_list = [s.strip() for s in sources.split(",") if s.strip()]
    console.print(f"[dim]Repositories: {', '.join(source_list).upper()} • Limit per source: {limit}[/dim]\n")

    ar = AcademicResearcher(output_dir=output_dir)
    res = ar.research_topic(query_topic, sources=source_list, limit=limit)
    papers = res.get("papers", [])
    status = str(res.get("status") or ("COMPLETED" if papers else "NO_RESULTS"))
    source_errors = res.get("source_errors") or []

    if source_errors:
        console.print("[bold yellow]Some repositories could not be searched:[/bold yellow]")
        for err in source_errors:
            if isinstance(err, dict):
                console.print(f"  [yellow]- {err.get('repository', '?')}: {err.get('error', err)}[/yellow]")
            else:
                console.print(f"  [yellow]- {err}[/yellow]")
        console.print()

    if not papers:
        if status == "FAILED":
            console.print(f"[bold red]Research FAILED:[/bold red] no repository returned results for '{query_topic}'. No papers were saved.\n")
            raise typer.Exit(1)
        console.print(f"[yellow]Status: {status}. No academic literature found for '{query_topic}'.[/yellow]\n")
        return

    console.print(f"[dim]Status: {status} • {len(papers)} paper(s) retrieved[/dim]")

    # Render results table (responsive ratio widths so 80-col terminals never clip right columns)
    table = Table(title=f"📚 Peer-Reviewed Literature & Statistical Findings: {query_topic}", header_style="bold green")
    table.add_column("#", width=3)
    table.add_column("Study Title", style="bold white", ratio=3)
    table.add_column("Source", style="cyan", ratio=1)
    table.add_column("DOI / ID", style="magenta", ratio=2)
    table.add_column("Evidence Tier", style="blue", ratio=2)
    table.add_column("Effect (r)", style="green", ratio=2)
    table.add_column("Reasoning", style="dim", ratio=3)

    for idx, p in enumerate(papers, 1):
        metrics = p.get("statistical_metrics", {})
        ev_tier = (
            p.get("evidence_type")
            or metrics.get("evidence_type")
            or ("THEORETICAL_BACKGROUND_NO_EFFECT_SIZE" if p.get("is_reference_prior") else "QUALITATIVE_ABSTRACT_MATCH")
        )
        r_val = metrics.get("correlation_coefficient_r")
        if r_val is not None:
            r_str = f"r={r_val}"
        elif ev_tier in ("THEORETICAL_BACKGROUND_NO_EFFECT_SIZE", "REFERENCE_BASELINE_PRIOR"):
            r_str = "No effect size"
        else:
            r_str = "Qual. N/A"
        source_lbl = f"{p.get('repository', '')} ({p.get('year', '2024')})"
        table.add_row(
            str(idx),
            p.get("title", "")[:42] + ("..." if len(p.get("title", "")) > 42 else ""),
            source_lbl,
            p.get("doi", "")[:22],
            ev_tier,
            r_str,
            p.get("agent_reasoning_note", "")[:60] + "...",
        )

    console.print(table)
    console.print()

    if target and ingest:
        ingested = ar.ingest_academic_corpus(target, papers, query=query_topic)
        console.print(Panel(
            f"[bold green]✔ Ingested {len(ingested)} scientific papers as third-party bibliographic context (not the target's own words):[/bold green]\n"
            f"[dim]Location: {target_dirs.raw_data_dir}[/dim]\n\n"
            f"[cyan]Next step to integrate into Knowledge Graph: [bold]who-twin build-vault --target \"{target}\"[/bold][/cyan]",
            title="[bold green]Corpus Scientific Grounding Complete[/bold green]",
            border_style="green",
        ))

    if export:
        out_path = Path(export)
        out_path.write_text(res.get("literature_review_markdown", ""), encoding="utf-8")
        console.print(f"[bold green]✔ Structured Academic Literature Review exported to:[/bold green] [cyan]{out_path}[/cyan]\n")
