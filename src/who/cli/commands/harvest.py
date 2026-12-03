"""
Harvest and OSINT Reconnaissance CLI Commands.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Optional
import typer
from rich.panel import Panel
from rich.table import Table

from who.config import ProfileSlugCollisionError, settings
from who.harvest.academic_harvester import AcademicHarvester
from who.harvest.dialogue_harvester import DialogueHarvester
from who.harvest.document_ingestor import DocumentIngestor
from who.harvest.media_harvester import MediaHarvester
from who.harvest.ocr_processor import OCRProcessor
from who.harvest.web_harvester import WebHarvester
from who.harvest.live_monitor import LiveMonitor
from who.harvest.social_context_ingestor import SocialContextIngestor
from who.harvest.social_osint import SocialOSINTHunter
from who.utils.logger import console, print_banner
from who.utils.provenance import normalize_authorship_mode
from who.utils.text_cleaner import sanitize_slug


def harvest(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    urls: Optional[str] = typer.Option(None, "--urls", "-u", help="Comma-separated URLs to scrape (articles, RSS, media)"),
    docs_dir: Optional[str] = typer.Option(None, "--docs-dir", "-d", help="Directory containing PDFs, DOCX, PPTX, or images"),
    chat_logs: Optional[str] = typer.Option(None, "--chat-logs", "-c", help="Path to chat export (.txt, .json, .vtt)"),
    target_alias: Optional[str] = typer.Option(None, "--target-alias", "-a", help="Target alias for dialogue attribution"),
    social_dir: Optional[str] = typer.Option(
        None,
        "--social-dir",
        "-s",
        help="Directory containing manual social exports (Instagram/X JSON/text/screenshots, Spotify CSV/text)",
    ),
    spotify_urls: Optional[str] = typer.Option(
        None,
        "--spotify-urls",
        help="Comma-separated public Spotify playlist URLs (stored isolated in vault/cultural_signals.json)",
    ),
    author_papers: bool = typer.Option(
        False,
        "--author-papers",
        help="Opt-in: search Google Scholar, Semantic Scholar, and arXiv for publications authored by the target (academic targets only)",
    ),
    authorship: str = typer.Option(
        "auto",
        "--authorship",
        help="Provenance authorship mode for docs/URLs: auto, self, interview, or third_party",
    ),
) -> None:
    """Harvest public footprint, documents, media, and dialogue records."""
    print_banner()
    try:
        authorship_mode = normalize_authorship_mode(authorship)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)
    try:
        dirs = settings.get_target_dirs(target)
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    console.print(f"[bold green]Starting Multimodal Harvest for:[/bold green] [bold cyan]{target}[/bold cyan]")
    console.print(f"[dim]Profile storage directory: {dirs.base_dir}[/dim]\n")

    harvested_records: List[tuple] = []
    ingested_count = 0
    failed_count = 0
    unavailable_count = 0

    # 1. Harvest URLs
    if urls:
        url_list = [u.strip() for u in urls.split(",") if u.strip()]
        console.print(f"[*] Processing {len(url_list)} URL resource(s)...")
        web_harvester = WebHarvester(output_dir=dirs.raw_data_dir, target_name=target, authorship=authorship_mode)
        media_harvester = MediaHarvester(output_dir=dirs.raw_data_dir / "media")

        for u in url_list:
            if any(vid in u.lower() for vid in ["youtube.com", "youtu.be", "vimeo.com", "spotify.com"]):
                media_res = media_harvester.download_audio(u)
                if media_res.get("audio_file_path"):
                    harvested_records.append((f"Media Audio (metadata only; transcription in v2.0): {media_res.get('title', u)}", "[green]✓ DOWNLOADED[/green]"))
                    ingested_count += 1
                else:
                    harvested_records.append((f"Media Audio: {u}", "[red]✗ FAILED[/red]"))
                    failed_count += 1
            else:
                web_res = web_harvester.harvest_urls([u])
                for wr in web_res:
                    if wr.get("status") == "FAILED" or not (wr.get("content") or "").strip():
                        harvested_records.append((f"Web/Article: {wr.get('source_url', u)}", "[red]✗ FAILED[/red]"))
                        failed_count += 1
                    else:
                        harvested_records.append((f"Web/Article: {wr.get('title', u)}", "[green]✓ INGESTED[/green]"))
                        ingested_count += 1

    # 2. Ingest Documents & OCR
    if docs_dir:
        d_path = Path(docs_dir)
        console.print(f"[*] Ingesting documents from: {d_path}...")
        doc_ingestor = DocumentIngestor(output_dir=dirs.raw_data_dir, target_name=target, authorship=authorship_mode)
        ocr_processor = OCRProcessor(output_dir=dirs.raw_data_dir)

        doc_res = doc_ingestor.ingest_directory(d_path)
        for dr in doc_res:
            label = dr.get("source_key") or dr.get("file_name")
            if dr.get("status") == "EXTRACTION_FAILED" or not (dr.get("content") or "").strip():
                harvested_records.append((f"Document ({dr.get('doc_type')}): {label}", "[red]✗ FAILED[/red]"))
                failed_count += 1
            else:
                harvested_records.append((f"Document ({dr.get('doc_type')}): {label}", "[green]✓ INGESTED[/green]"))
                ingested_count += 1

        ocr_res = ocr_processor.process_directory(d_path)
        for orc in ocr_res:
            if orc.get("ocr_available") and orc.get("content"):
                harvested_records.append((f"OCR Scan: {orc.get('image_name')}", "[green]✓ INGESTED[/green]"))
                ingested_count += 1
            elif orc.get("status") == "OCR_ENGINE_UNAVAILABLE":
                console.print(f"[dim]Skipped image OCR for '{orc.get('image_name')}' (no OCR engine installed).[/dim]")

    # 3. Harvest Dialogue Logs
    if chat_logs:
        c_path = Path(chat_logs)
        if not c_path.exists() or not c_path.is_file():
            console.print(f"[bold red]Error:[/bold red] Chat log file not found: [cyan]{c_path}[/cyan]")
            raise typer.Exit(1)
        console.print(f"[*] Parsing direct dialogue logs from: {c_path}...")
        dialogue_harvester = DialogueHarvester(output_dir=dirs.raw_data_dir, target_alias=target_alias or target)
        pairs = dialogue_harvester.parse_file(c_path)
        dialogue_md_exists = (dirs.raw_data_dir / f"dialogue_{c_path.stem}.md").exists()
        if pairs:
            harvested_records.append((f"Dialogue Logs: {len(pairs)} target-response turns from {c_path.name}", "[green]✓ INGESTED[/green]"))
            ingested_count += 1
        elif dialogue_md_exists:
            harvested_records.append((f"Dialogue Logs: 0 cross-speaker pairs (turns saved) from {c_path.name}", "[yellow]! 0 PAIRS[/yellow]"))
            ingested_count += 1
        else:
            harvested_records.append((f"Dialogue Logs: 0 turns extracted from {c_path.name}", "[red]✗ FAILED[/red]"))
            failed_count += 1

    # 4. Optional Academic Author Footprint (opt-in via --author-papers for academic targets only)
    if author_papers:
        console.print(f"[*] Searching authored academic publications for: {target}...")
        academic_harvester = AcademicHarvester(output_dir=dirs.raw_data_dir)
        pubs = academic_harvester.search_author_publications(target, max_results=5)
        for p in pubs:
            harvested_records.append((f"Academic Publication: {p.get('title')}", "[green]✓ INGESTED[/green]"))
            ingested_count += 1

    # 5. Manual Social Context & Spotify Cultural Signals (v1.1.0 - Zero Scraping)
    if social_dir or spotify_urls:
        social_ingestor = SocialContextIngestor(target, dirs)

        if social_dir:
            s_path = Path(social_dir)
            if not s_path.exists() or not s_path.is_dir():
                console.print(f"[bold red]Error:[/bold red] Social context directory not found: [cyan]{s_path}[/cyan]")
                raise typer.Exit(1)
            console.print(f"[*] Ingesting manual social artifacts from: {s_path}...")
            s_results = social_ingestor.ingest_social_directory(s_path)
            for sr in s_results:
                status = sr.get("status", "FAILED")
                label = sr.get("title") or sr.get("file_name") or sr.get("source") or "Social Asset"
                kind = sr.get("source_type") or sr.get("platform") or "social"
                if status == "OK":
                    harvested_records.append((f"Social ({kind}): {label}", "[green]✓ INGESTED[/green]"))
                    ingested_count += 1
                elif status == "VISION_UNAVAILABLE":
                    harvested_records.append((f"Social Visual ({kind}): {label}", "[yellow]! VISION_UNAVAILABLE[/yellow]"))
                    unavailable_count += 1
                else:
                    harvested_records.append((f"Social ({kind}): {label}", "[red]✗ FAILED[/red]"))
                    failed_count += 1

        if spotify_urls:
            sp_list = [u.strip() for u in spotify_urls.split(",") if u.strip()]
            console.print(f"[*] Fetching {len(sp_list)} public Spotify playlist(s) (isolated to cultural_signals.json)...")
            for sp_u in sp_list:
                sp_res = social_ingestor.ingest_spotify_url(sp_u)
                if sp_res.get("status") == "OK":
                    title = sp_res.get("title") or sp_u
                    count = sp_res.get("track_count", 0)
                    harvested_records.append((f"Spotify Playlist ({count} tracks): {title}", "[green]✓ INGESTED[/green]"))
                    ingested_count += 1
                else:
                    harvested_records.append((f"Spotify Playlist: {sp_u}", "[red]✗ FAILED[/red]"))
                    failed_count += 1

    if not harvested_records and not list(dirs.raw_data_dir.glob("*.md")) and not (dirs.vault_dir / "cultural_signals.json").exists():
        console.print("[yellow]No primary corpus documents were ingested. Provide --docs-dir, --urls, --chat-logs, --social-dir, --spotify-urls, or --author-papers.[/yellow]\n")
        return

    # Render summary table
    table = Table(title=f"Harvest Results: {target}", show_header=True, header_style="bold cyan")
    table.add_column("Index", width=6)
    table.add_column("Asset Harvested", style="white")
    table.add_column("Status", style="white")

    for idx, (rec, status_label) in enumerate(harvested_records, 1):
        table.add_row(str(idx), rec, status_label)

    console.print(table)
    has_speech_corpus = bool(list(dirs.raw_data_dir.glob("*.md")) or list(dirs.raw_data_dir.glob("*.txt")))

    if harvested_records and ingested_count == 0:
        console.print(
            f"[bold red]Harvest failed: 0 assets were ingested[/bold red] "
            f"(failed={failed_count}, vision_unavailable={unavailable_count}).\n"
        )
        raise typer.Exit(1)
    elif failed_count > 0 or unavailable_count > 0:
        console.print(
            f"[yellow]Harvest partially completed:[/yellow] {ingested_count} ingested, "
            f"{failed_count} failed, {unavailable_count} unavailable."
        )
    else:
        console.print("[bold green]Harvest completed successfully.[/bold green]")

    if has_speech_corpus:
        console.print(f"Next step: [cyan]who learn --target \"{target}\"[/cyan]\n")
    else:
        console.print(
            f"[yellow]Only cultural signals are present (no speech corpus in raw_data/). "
            f"Add --chat-logs, --docs-dir, --urls, or social text before running[/yellow] "
            f"[cyan]who learn --target \"{target}\"[/cyan].\n"
        )


def hunt(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    username: str = typer.Option(..., "--username", "-u", help="Username / handle to hunt across platforms"),
) -> None:
    """Probe 15+ major platforms for username existence and ingest public dossiers."""
    print_banner()
    dirs = settings.get_target_dirs(target)
    console.print(f"[bold green]Initiating Multi-Platform Username Hunt for:[/bold green] [bold cyan]{target}[/bold cyan] ([yellow]@{username}[/yellow])\n")

    hunter = SocialOSINTHunter(target, dirs)
    profiles = hunter.hunt_username(username)

    if profiles:
        table = Table(title=f"🌐 Discovered Digital Footprints: @{username}", header_style="bold cyan")
        table.add_column("Platform", style="bold white", width=18)
        table.add_column("Category", style="yellow", width=22)
        table.add_column("Profile Link", style="blue")
        table.add_column("Snippet / Bio", style="dim")

        for p in profiles:
            table.add_row(
                f"{p['icon']} {p['platform']}",
                p["category"],
                p["url"],
                p.get("bio_snippet", "")[:45] + ("..." if len(p.get("bio_snippet", "")) > 45 else ""),
            )
        console.print(table)
        safe_user = sanitize_slug(username) or "unknown"
        console.print(f"\n[green]Dossier ingested to:[/green] [cyan]{dirs.raw_data_dir / f'social_osint_dossier_{safe_user}.md'}[/cyan]\n")
    else:
        console.print(f"[yellow]No active profiles discovered for @{username} across queried platforms.[/yellow]\n")


def monitor(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    sources: Optional[str] = typer.Option(None, "--sources", "-s", help="Comma-separated RSS feeds or URLs to monitor"),
    simulate_feed: bool = typer.Option(False, "--simulate-feed", help="Simulate a live feed item to test anomaly triggers"),
    drift: bool = typer.Option(False, "--drift", "-d", help="Quantify longitudinal cognitive & epistemic drift against baseline profile"),
) -> None:
    """Scan live external feeds and detect real-time circadian, dogmatic, or cognitive anomalies."""
    print_banner()
    dirs = settings.get_target_dirs(target, create=False)
    url_list = [u.strip() for u in sources.split(",") if u.strip()] if sources else []
    if drift and not dirs.base_dir.exists() and not url_list:
        console.print(f"[bold red]Error:[/bold red] Target profile '{target}' not found. Run [cyan]who harvest[/cyan] or provide --sources.")
        raise typer.Exit(1)
    if url_list or simulate_feed:
        dirs.ensure_exists()

    console.print(f"[bold green]Starting Live OSINT Monitor for:[/bold green] [bold cyan]{target}[/bold cyan]\n")

    monitor_engine = LiveMonitor(target, dirs)

    feed_items = []
    if url_list:
        feed_items.extend(monitor_engine.fetch_live_feed(url_list))

    if drift:
        console.print(f"[bold cyan]🔬 Quantifying Longitudinal Cognitive Drift for:[/bold cyan] [bold white]{target}[/bold white]\n")
        drift_res = monitor_engine.analyze_temporal_drift(items=feed_items if feed_items else None)

        verdict = drift_res.get("verdict", "STABLE_EQUILIBRIUM")
        v_color = "green" if verdict == "STABLE_EQUILIBRIUM" else ("yellow" if verdict == "EPISTEMIC_DIFFUSION" else "red")

        console.print(Panel(
            f"[bold {v_color}]Phase Shift Classification: {verdict}[/bold {v_color}]\n"
            f"[white]{drift_res.get('verdict_description')}[/white]\n"
            f"[dim]Concept Stability Index: {drift_res.get('concept_stability_pct')}%[/dim]",
            title="[bold magenta]📈 Epistemic Drift Diagnostic[/bold magenta]",
            border_style=v_color,
        ))

        # Render Metrics Delta Table
        table = Table(title=f"📊 Mathematical Drift Deltas (Δ) vs Baseline: {target}", header_style="bold cyan")
        table.add_column("Psycholinguistic Dimension", style="bold white", width=26)
        table.add_column("Baseline", style="dim", width=12)
        table.add_column("Observed", style="white", width=12)
        table.add_column("Delta (Δ)", style="bold yellow", width=12)
        table.add_column("Longitudinal Trend", style="bold", width=16)

        deltas = drift_res.get("metrics_delta", {})
        for metric_name, m_val in deltas.items():
            trend = m_val.get("trend", "● STABLE")
            t_color = "red" if "SURGING" in trend else ("cyan" if "DECAYING" in trend else "green")
            table.add_row(
                metric_name.replace("_", " ").title(),
                f"{m_val.get('baseline', 0.0):.2f}",
                f"{m_val.get('observed', 0.0):.2f}",
                f"{m_val.get('delta', 0.0):+.2f}",
                f"[{t_color}]{trend}[/{t_color}]",
            )
        console.print(table)
        console.print()

        # Concepts shift
        shifts = drift_res.get("conceptual_shifts", {})
        if shifts.get("surging_concepts"):
            console.print(f"[bold yellow]Newly Surging Concepts:[/bold yellow] {', '.join(shifts.get('surging_concepts', []))}")
        if shifts.get("retained_concepts"):
            console.print(f"[bold green]Retained Baseline Concepts:[/bold green] {', '.join(shifts.get('retained_concepts', []))}\n")

        # Synthesis
        if drift_res.get("drift_synthesis"):
            console.print(Panel(drift_res.get("drift_synthesis"), title="[bold cyan]Longitudinal Strategic Synthesis[/bold cyan]", border_style="cyan"))
        console.print(f"[dim italic]{drift_res.get('epistemic_qualification')}[/dim italic]\n")
        return

    if simulate_feed:
        sim_dt = datetime.now()
        feed_items.append({
            "title": f"Live Capture: {target} nocturnal discourse",
            "content": "Certainly everyone knows that the legacy system has completely failed. Undoubtedly no alternative can ever be accepted, and there is no other way forward.",
            "url": "https://example.org/simulated_stream",
            "timestamp": sim_dt.replace(hour=2, minute=15).isoformat(),
            "source_type": "simulated_live_feed",
        })
        console.print("[dim]Analyzing simulated live stream candidate...[/dim]\n")

    if not feed_items:
        console.print("[yellow]No live feed items retrieved. Provide --sources <url> or --simulate-feed for a dry-run check.[/yellow]\n")
        return

    anomalies = monitor_engine.detect_anomalies(feed_items)

    if anomalies:
        console.print(f"[bold red]⚠️ {len(anomalies)} Cognitive / Behavioral Anomaly Alert(s) Detected![/bold red]\n")
        table = Table(title=f"🚨 Live Monitoring Anomaly Alerts: {target}", header_style="bold red")
        table.add_column("Anomaly Type", style="bold yellow", width=26)
        table.add_column("Severity", style="bold red", width=12)
        table.add_column("Observed Detail", style="white")
        table.add_column("Source", style="dim", width=22)

        for anom in anomalies:
            for trig in anom.get("triggers", []):
                sev_color = "red" if trig.get("severity") == "HIGH" else "yellow"
                table.add_row(
                    trig.get("type", "UNKNOWN"),
                    f"[{sev_color}]{trig.get('severity', 'MED')}[/{sev_color}]",
                    trig.get("detail", ""),
                    anom.get("item_title", "")[:22],
                )
        console.print(table)
        console.print(f"\n[green]Alerts saved to:[/green] [cyan]{dirs.vault_dir / 'monitoring_alerts.json'}[/cyan]\n")
    else:
        console.print("[bold green]✔ No cognitive or circadian anomalies detected. Footprint matches baseline within normal boundaries.[/bold green]\n")
