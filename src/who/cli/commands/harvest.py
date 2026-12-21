"""
Harvest and OSINT Reconnaissance CLI Commands.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import typer
from rich.panel import Panel
from rich.table import Table

from who.cli.commands.common import resolve_existing_target
from who.config import ProfileSlugCollisionError, settings
from who.harvest.academic_harvester import AcademicHarvester
from who.harvest.account_registry import AccountRegistry
from who.harvest.dialogue_harvester import DialogueHarvester
from who.harvest.document_ingestor import DocumentIngestor
from who.harvest.live_monitor import LiveMonitor
from who.harvest.media_harvester import MediaHarvester
from who.harvest.ocr_processor import OCRProcessor
from who.harvest.social_context_ingestor import SocialContextIngestor
from who.harvest.social_osint import SocialOSINTHunter
from who.harvest.source_adapters import BlogFeedAdapter, MultiPlatformAdapterHub, YouTubeAdapter
from who.harvest.web_harvester import WebHarvester
from who.utils.logger import console, print_banner
from who.utils.provenance import (
    extract_target_primary_passages,
    inventory_legacy_raw_files,
    normalize_authorship_mode,
)
from who.vault.source_lifecycle import SourceLifecycleManager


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
    export_path: Optional[str] = typer.Option(
        None,
        "--export-path",
        help="Path to official social/YouTube/Spotify export file or folder (tweets.js, posts_1.json, Shares.csv, StreamingHistory*.json, .vtt/.srt)",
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

    has_explicit_authorship_flag = any(
        arg == "--authorship" or arg.startswith("--authorship=")
        for arg in sys.argv[1:]
    )
    if (
        (urls or docs_dir)
        and authorship_mode == "auto"
        and not has_explicit_authorship_flag
        and sys.stdin is not None
        and sys.stdin.isatty()
        and os.getenv("WHO_NON_INTERACTIVE", "").strip() != "1"
    ):
        console.print(
            "[yellow]Yüklenen belge/URL'lerin yazarı kim?[/yellow] "
            "[1] Tamamı hedefin kendi yazısı (`self`)  "
            "[2] Röportaj/Diyalog (`interview`)  "
            "[3] Başkasının yazısı / Karışık — sadece bağlam olarak tut (`unknown`) [varsayılan: 3]"
        )
        choice = typer.prompt("Seçiminiz [1/2/3]", default="3", show_default=False).strip()
        if choice == "1":
            authorship_mode = "self"
        elif choice == "2":
            authorship_mode = "interview"
        else:
            authorship_mode = "unknown"

    harvested_records: List[tuple] = []
    ingested_count = 0
    failed_count = 0
    unavailable_count = 0
    docs_read_count = 0
    target_passages_total = 0
    context_passages_total = 0

    # 1. Harvest URLs
    adapter_manifest_records: List[dict] = []
    registry = AccountRegistry(target, dirs)
    adapter_hub = MultiPlatformAdapterHub(target, dirs)

    if urls:
        url_list = [u.strip() for u in urls.split(",") if u.strip()]
        console.print(f"[*] Processing {len(url_list)} URL resource(s)...")
        web_harvester = WebHarvester(output_dir=dirs.raw_data_dir, target_name=target, authorship=authorship_mode)
        media_harvester = MediaHarvester(output_dir=dirs.raw_data_dir / "media")

        for u in url_list:
            u_low = u.lower()
            is_linked, linked_acc = registry.is_verified_target_account(u)
            eff_url_authorship = (
                "self"
                if (is_linked and authorship_mode in ("auto", "unknown") and not has_explicit_authorship_flag)
                else authorship_mode
            )
            acc_id = str(linked_acc.get("account_id")) if isinstance(linked_acc, dict) and linked_acc.get("account_id") else None

            if any(k in u_low for k in ("youtube.com", "youtu.be", "open.spotify.com", "spotify:", "reddit.com")):
                ad_recs = adapter_hub.ingest_url(
                    u,
                    account_id=acc_id,
                    authorship="self" if eff_url_authorship == "auto" and is_linked else eff_url_authorship,
                )
                if ad_recs:
                    for ar in ad_recs:
                        if ar.get("status") in ("OK", "active"):
                            adapter_manifest_records.append(ar)
                            harvested_records.append((f"{ar.get('platform', 'Adapter').title()}: {ar.get('title', u)}", "[green]✓ INGESTED[/green]"))
                            ingested_count += 1
                            if ar.get("artifact_kind") == "raw_document":
                                docs_read_count += 1
                                target_passages_total += int(ar.get("target_passages_count", 0))
                        else:
                            harvested_records.append((f"Adapter URL: {u}", "[red]✗ FAILED[/red]"))
                            failed_count += 1
                else:
                    harvested_records.append((f"Adapter URL: {u}", "[red]✗ FAILED[/red]"))
                    failed_count += 1
            elif "vimeo.com" in u_low:
                media_res = media_harvester.download_audio(u)
                if media_res.get("audio_file_path"):
                    harvested_records.append((f"Media Audio (metadata only): {media_res.get('title', u)}", "[green]✓ DOWNLOADED[/green]"))
                    ingested_count += 1
                else:
                    harvested_records.append((f"Media Audio: {u}", "[red]✗ FAILED[/red]"))
                    failed_count += 1
            else:
                web_res = web_harvester.harvest_urls([u], authorship=eff_url_authorship) if "authorship" in WebHarvester.harvest_urls.__code__.co_varnames else WebHarvester(output_dir=dirs.raw_data_dir, target_name=target, authorship=eff_url_authorship).harvest_urls([u])
                for wr in web_res:
                    if wr.get("status") == "FAILED" or not (wr.get("content") or "").strip():
                        harvested_records.append((f"Web/Article: {wr.get('source_url', u)}", "[red]✗ FAILED[/red]"))
                        failed_count += 1
                    else:
                        harvested_records.append((f"Web/Article: {wr.get('title', u)}", "[green]✓ INGESTED[/green]"))
                        ingested_count += 1
                        docs_read_count += 1
                        target_passages_total += int(
                            wr.get("target_passages_count", len(wr.get("target_passages") or []))
                        )
                        context_passages_total += int(
                            wr.get("context_passages_count", len(wr.get("excluded_passages") or []))
                        )

    # 2. Ingest Documents & OCR
    if docs_dir:
        d_path = Path(docs_dir)
        console.print(f"[*] Ingesting documents from: {d_path}...")
        doc_ingestor = DocumentIngestor(output_dir=dirs.raw_data_dir, target_name=target, authorship=authorship_mode)
        ocr_processor = OCRProcessor(output_dir=dirs.raw_data_dir, authorship=authorship_mode)

        doc_res = doc_ingestor.ingest_directory(d_path)
        for dr in doc_res:
            label = dr.get("source_key") or dr.get("file_name")
            if dr.get("status") == "EXTRACTION_FAILED" or not (dr.get("content") or "").strip():
                harvested_records.append((f"Document ({dr.get('doc_type')}): {label}", "[red]✗ FAILED[/red]"))
                failed_count += 1
            else:
                harvested_records.append((f"Document ({dr.get('doc_type')}): {label}", "[green]✓ INGESTED[/green]"))
                ingested_count += 1
                docs_read_count += 1
                target_passages_total += int(
                    dr.get("target_passages_count", len(dr.get("target_passages") or []))
                )
                context_passages_total += int(
                    dr.get("context_passages_count", len(dr.get("excluded_passages") or []))
                )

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

    # 4. Optional Academic Author Footprint (opt-in via --author-papers for bibliographic context only)
    if author_papers:
        console.print(f"[*] Searching bibliographic publications for: {target}...")
        academic_harvester = AcademicHarvester(output_dir=dirs.raw_data_dir)
        pubs = academic_harvester.search_author_publications(target, max_results=5)
        for p in pubs:
            harvested_records.append((f"Academic Bibliography (context only): {p.get('title')}", "[cyan]✓ CONTEXT[/cyan]"))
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

    # 6. Official Multi-Platform Export Files/Folders (tweets.js, posts_1.json, Shares.csv, StreamingHistory, VTT/SRT)
    if export_path:
        e_path = Path(export_path)
        if not e_path.exists():
            console.print(f"[bold red]Error:[/bold red] Export path not found: [cyan]{e_path}[/cyan]")
            raise typer.Exit(1)
        console.print(f"[*] Ingesting official export artifacts from: {e_path}...")
        exp_recs = adapter_hub.ingest_export_path(
            e_path,
            authorship="self" if authorship_mode == "auto" else authorship_mode,
        )
        for er in exp_recs:
            if er.get("status") in ("OK", "active"):
                adapter_manifest_records.append(er)
                harvested_records.append((f"Export ({er.get('platform')}): {er.get('title', e_path.name)}", "[green]✓ INGESTED[/green]"))
                ingested_count += 1
                if er.get("artifact_kind") == "raw_document":
                    docs_read_count += 1
                    target_passages_total += int(er.get("target_passages_count", 0))
            else:
                harvested_records.append((f"Export: {er.get('title', e_path.name)}", "[red]✗ FAILED[/red]"))
                failed_count += 1

    # Sync provenance source manifest on disk
    lifecycle = SourceLifecycleManager(target, dirs)
    if adapter_manifest_records:
        lifecycle.record_ingested_sources(adapter_manifest_records)
    if dirs.base_dir.exists():
        lifecycle.sync_manifest_with_disk()

    if (
        not harvested_records
        and not list(dirs.raw_data_dir.glob("*.md"))
        and not (dirs.vault_dir / "cultural_signals.json").exists()
        and not (dirs.vault_dir / "bibliographic_context.json").exists()
    ):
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
    has_speech_corpus = False
    if dirs.raw_data_dir.exists():
        for raw_p in list(dirs.raw_data_dir.glob("*.md")) + list(dirs.raw_data_dir.glob("*.txt")):
            try:
                raw_txt = raw_p.read_text(encoding="utf-8", errors="replace")
                if extract_target_primary_passages(raw_txt, target_name=target, source_id=raw_p.name):
                    has_speech_corpus = True
                    break
            except Exception:
                pass

    legacy_inv = inventory_legacy_raw_files(dirs)
    if legacy_inv.get("legacy_excluded_files"):
        n_legacy = len(legacy_inv["legacy_excluded_files"])
        console.print(
            f"[yellow]Notice:[/yellow] {n_legacy} legacy/non-primary file(s) in raw_data/ excluded from TARGET_PRIMARY learning "
            f"(preserved on disk; see [cyan]{dirs.vault_dir / 'legacy_corpus_inventory.json'}[/cyan])."
        )
        if legacy_inv.get("rebuild_recommended"):
            console.print(
                f"[dim]Previously compiled profile artifacts detected; run [cyan]who-twin learn --target \"{target}\"[/cyan] "
                f"and [cyan]who-twin build-vault --target \"{target}\"[/cyan] to rebuild without legacy contamination.[/dim]"
            )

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

    if docs_read_count > 0:
        console.print(
            f"[dim]{docs_read_count} source(s) read: {target_passages_total} passage(s) attributed to target; "
            f"{context_passages_total} passage(s) stored as context.[/dim]"
        )
        if target_passages_total == 0 and context_passages_total > 0 and authorship_mode in ("auto", "unknown"):
            console.print(
                "[dim]If all of those sources are the target's own writing, pass --authorship self; "
                "for mixed sources set authorship per document.[/dim]"
            )

    if has_speech_corpus:
        console.print(f"Next step: [cyan]who-twin learn --target \"{target}\"[/cyan]\n")
    elif (dirs.vault_dir / "cultural_signals.json").exists():
        console.print(
            f"[yellow]Only cultural signals are present (no speech corpus in raw_data/). "
            f"Add --chat-logs, --docs-dir, --urls, or social text before running[/yellow] "
            f"[cyan]who-twin learn --target \"{target}\"[/cyan].\n"
        )
    else:
        console.print(
            f"[yellow]0 TARGET_PRIMARY passages in raw_data/ (context/bibliography stored cleanly). "
            f"Add --chat-logs or --authorship self|interview sources before running[/yellow] "
            f"[cyan]who-twin learn --target \"{target}\"[/cyan].\n"
        )
        if authorship_mode == "interview":
            console.print(
                f"[yellow]An interview needs speaker labels: start each answer with \"{target}:\" and each question "
                f"with \"Interviewer:\". Text without a label is not taken as {target}'s own words.[/yellow]\n"
            )


def hunt(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    username: str = typer.Option(..., "--username", "-u", help="Username / handle to discover candidate accounts via documented JSON APIs"),
) -> None:
    """Query documented public JSON APIs for username candidates and quarantine them in vault/osint_candidates.json."""
    print_banner()
    dirs = settings.get_target_dirs(target)
    console.print(f"[bold green]Initiating Candidate Username Hunt for:[/bold green] [bold cyan]{target}[/bold cyan] ([yellow]@{username}[/yellow])\n")

    hunter = SocialOSINTHunter(target, dirs)
    profiles = hunter.hunt_username(username)

    if profiles:
        table = Table(title=f"🌐 OSINT Candidate Accounts (Quarantined): @{username}", header_style="bold cyan")
        table.add_column("Platform", style="bold white", width=18)
        table.add_column("Status", style="yellow", width=18)
        table.add_column("Profile Link", style="blue")
        table.add_column("Bio / Snippet", style="dim")

        for p in profiles:
            table.add_row(
                f"{p['icon']} {p['platform']}",
                str(p.get("identity_status", "candidate")),
                p["url"],
                p.get("bio_snippet", "")[:45] + ("..." if len(p.get("bio_snippet", "")) > 45 else ""),
            )
        console.print(table)
        console.print(
            f"\n[green]Candidates quarantined in:[/green] [cyan]{dirs.vault_dir / 'osint_candidates.json'}[/cyan] "
            "[dim](0 primary speech passages written to raw_data/)[/dim]\n"
        )
    else:
        console.print(f"[yellow]No matching candidates found for @{username} across documented JSON APIs.[/yellow]\n")


def monitor(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    sources: Optional[str] = typer.Option(None, "--sources", "-s", help="Comma-separated RSS feeds or URLs to monitor"),
    simulate_feed: bool = typer.Option(False, "--simulate-feed", help="Simulate a live feed item to test anomaly triggers"),
    drift: bool = typer.Option(False, "--drift", "-d", help="Quantify longitudinal cognitive & epistemic drift against baseline profile"),
) -> None:
    """Scan live external feeds and detect real-time circadian, dogmatic, or cognitive anomalies."""
    print_banner()
    url_list = [u.strip() for u in sources.split(",") if u.strip()] if sources else []
    # Without explicit --sources there is nothing to monitor unless the profile already exists.
    dirs = settings.get_target_dirs(target, create=False) if url_list else resolve_existing_target(target)
    if url_list or simulate_feed:
        dirs.ensure_exists()

    console.print(f"[bold green]Starting Live OSINT Monitor for:[/bold green] [bold cyan]{target}[/bold cyan]\n")

    monitor_engine = LiveMonitor(target, dirs)

    feed_items = []
    if url_list:
        feed_items.extend(monitor_engine.fetch_live_feed(url_list))
    elif not simulate_feed and dirs.base_dir.exists():
        linked_accounts = AccountRegistry(target, dirs).list_accounts(include_revoked=False)
        for acc in linked_accounts:
            plat = str(acc.get("platform") or "")
            acc_url = str(acc.get("url") or "").strip()
            acc_auth = str(acc.get("authorship") or "self")
            resolved_feed: Optional[str] = None
            if plat in ("blog", "rss", "substack", "medium", "devto") and acc_url:
                resolved_feed = BlogFeedAdapter.discover_feed_url(acc_url) or acc_url
            elif plat == "youtube" and acc_url:
                resolved_feed = YouTubeAdapter.extract_channel_feed_url(acc_url)
            elif plat == "reddit":
                handle = str(acc.get("handle") or acc_url).lstrip("@").strip("/").split("/")[-1]
                if handle:
                    resolved_feed = f"https://www.reddit.com/user/{handle}/submitted.rss"
            if resolved_feed:
                feed_items.extend(monitor_engine.fetch_live_feed([resolved_feed], authorship=acc_auth))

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
        sim_iso = sim_dt.replace(hour=2, minute=15, second=0, microsecond=0).isoformat()
        feed_items.append({
            "title": f"Live Capture: {target} nocturnal discourse",
            "content": "Certainly everyone knows that the legacy system has completely failed. Undoubtedly no alternative can ever be accepted, and there is no other way forward.",
            "url": "https://example.org/simulated_stream",
            "published_at": sim_iso,
            "timestamp": sim_iso,
            "timezone_basis": "simulated_local",
            "authorship_verified": True,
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


def link_account(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    url: str = typer.Option(..., "--url", "-u", help="Account URL or @handle (YouTube, Spotify, Blog/RSS, Instagram, X, Reddit, LinkedIn, TikTok, GitHub)"),
    platform: str = typer.Option("auto", "--platform", "-p", help="Platform identifier (auto-detected from URL when 'auto')"),
    authorship: str = typer.Option("self", "--authorship", help="Authorship mode for linked account: self, interview, or third_party"),
    display_name: Optional[str] = typer.Option(None, "--display-name", help="Optional public display name on platform (checked via Zero-Substitution gate)"),
    promote_candidate: bool = typer.Option(False, "--promote-candidate", help="Promote a matching candidate from who-twin hunt (osint_candidates.json)"),
    notes: str = typer.Option("", "--notes", help="Optional provenance or verification note"),
) -> None:
    """Register a verified digital account for a target under the Zero-Substitution identity gate."""
    print_banner()
    try:
        dirs = settings.get_target_dirs(target)
        reg = AccountRegistry(target, dirs)
        if promote_candidate:
            eff_plat = platform if platform != "auto" else AccountRegistry.infer_platform_from_url(url)
            rec = reg.promote_osint_candidate(eff_plat, url=url)
        else:
            rec = reg.link_account(
                url,
                platform=platform,
                authorship=authorship,
                display_name=display_name,
                notes=notes,
            )
    except (ProfileSlugCollisionError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    console.print(
        Panel(
            f"[bold green]✔ Account registered[/bold green] [dim](ownership is not verified automatically; "
            f"link only accounts you know belong to {target})[/dim]\n"
            f"[bold white]Account ID:[/bold white] [cyan]{rec['account_id']}[/cyan]\n"
            f"[bold white]Platform:[/bold white]   {rec['platform']}\n"
            f"[bold white]URL/Handle:[/bold white] {rec['url']} ({rec.get('handle') or 'no handle'})\n"
            f"[bold white]Authorship:[/bold white] {rec['authorship']} • Status: [green]{rec['status']}[/green]",
            title=f"Account Registry: {target}",
            border_style="green",
        )
    )


def accounts(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    include_revoked: bool = typer.Option(False, "--include-revoked", help="Include unlinked/revoked accounts"),
) -> None:
    """List verified linked accounts registered for a target."""
    print_banner()
    try:
        dirs = resolve_existing_target(target)
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    items = AccountRegistry(target, dirs).list_accounts(include_revoked=include_revoked) if dirs.base_dir.exists() else []
    if not items:
        console.print(f"[yellow]No linked accounts found for '{target}'. Add one with:[/yellow] [cyan]who-twin link-account --target \"{target}\" --url <url>[/cyan]\n")
        return

    table = Table(title=f"Verified Linked Accounts: {target}", header_style="bold cyan")
    table.add_column("Account ID", style="cyan", width=24)
    table.add_column("Platform", style="bold white", width=12)
    table.add_column("URL / Handle", style="blue")
    table.add_column("Authorship", width=12)
    table.add_column("Status", width=10)
    table.add_column("Items", justify="right", width=7)

    for acc in items:
        st = acc.get("status", "active")
        st_fmt = f"[green]{st}[/green]" if st == "active" else f"[red]{st}[/red]"
        table.add_row(
            str(acc.get("account_id", "")),
            str(acc.get("platform", "")),
            str(acc.get("url") or acc.get("handle") or ""),
            str(acc.get("authorship", "self")),
            st_fmt,
            str(acc.get("ingested_items_count", 0)),
        )
    console.print(table)


def sync_accounts(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    account_id: Optional[str] = typer.Option(None, "--account-id", help="Sync only a specific linked account ID or URL"),
    export_path: Optional[str] = typer.Option(None, "--export-path", help="Optional local export file/folder to ingest (Instagram/X/TikTok/LinkedIn/Spotify/YouTube)"),
    max_items: int = typer.Option(10, "--max-items", help="Maximum feed/video items per account"),
    rebuild: bool = typer.Option(False, "--rebuild/--no-rebuild", help="Automatically run full learn + build-vault recompilation after syncing"),
) -> None:
    """Sync content from verified linked accounts (YouTube, Spotify, Blog/RSS, Reddit) and optional data exports."""
    print_banner()
    try:
        dirs = settings.get_target_dirs(target)
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    reg = AccountRegistry(target, dirs)
    hub = MultiPlatformAdapterHub(target, dirs)
    lifecycle = SourceLifecycleManager(target, dirs)

    selected_accounts = []
    if account_id:
        acc = reg.get_account(account_id)
        if not acc or acc.get("status") != "active":
            console.print(f"[bold red]Error:[/bold red] Active linked account '{account_id}' not found.")
            raise typer.Exit(1)
        selected_accounts = [acc]
    else:
        selected_accounts = reg.list_accounts(include_revoked=False)

    ingested_records: List[dict] = []
    for acc in selected_accounts:
        recs = hub.sync_linked_account(acc, max_items=max_items)
        ok_recs = [r for r in recs if r.get("status") in ("OK", "active")]
        ingested_records.extend(ok_recs)
        if not ok_recs:
            reasons = sorted({
                str(r.get("error") or r.get("reason") or r.get("status"))
                for r in recs
                if r.get("status") not in ("OK", "active")
            })
            detail = f": {'; '.join(reasons)[:200]}" if reasons else " (no items returned; platform may be unsupported or the feed empty)"
            console.print(
                f"[yellow]⚠ {acc.get('account_id')} ({acc.get('platform')}, {acc.get('url')}): 0 items ingested{detail}[/yellow]"
            )

    if export_path:
        e_path = Path(export_path)
        if not e_path.exists():
            console.print(f"[bold red]Error:[/bold red] Export path not found: [cyan]{e_path}[/cyan]")
            raise typer.Exit(1)
        exp_acc_id = selected_accounts[0]["account_id"] if len(selected_accounts) == 1 else None
        exp_plat = selected_accounts[0]["platform"] if len(selected_accounts) == 1 else "auto"
        exp_recs = hub.ingest_export_path(e_path, platform=exp_plat, account_id=exp_acc_id)
        ok_exp = [r for r in exp_recs if r.get("status") in ("OK", "active")]
        ingested_records.extend(ok_exp)
        if exp_acc_id and ok_exp:
            reg.mark_synced(exp_acc_id, items_ingested=len(ok_exp))

    if ingested_records:
        lifecycle.record_ingested_sources(ingested_records)
    lifecycle.sync_manifest_with_disk()

    rebuild_verdict = None
    if rebuild:
        rb = lifecycle.rebuild_profile_from_active_corpus(run_academic_queries=False)
        rebuild_verdict = rb.get("evaluation_verdict") or rb.get("status")

    console.print(
        f"[bold green]✔ Sync completed for {target}:[/bold green] {len(ingested_records)} item(s) ingested across {len(selected_accounts)} linked account(s)."
        + (f" Recompiled verdict: [cyan]{rebuild_verdict}[/cyan]" if rebuild_verdict else "")
    )


def sources(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    include_revoked: bool = typer.Option(False, "--include-revoked", help="Include previously revoked sources"),
) -> None:
    """List all tracked corpus and cultural-signal sources in the target's provenance manifest."""
    print_banner()
    try:
        dirs = resolve_existing_target(target)
    except ProfileSlugCollisionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    items = SourceLifecycleManager(target, dirs).list_sources(include_revoked=include_revoked) if dirs.base_dir.exists() else []
    if not items:
        console.print(f"[yellow]No tracked sources found for '{target}'.[/yellow]\n")
        return

    table = Table(title=f"Tracked Provenance Sources: {target}", header_style="bold cyan")
    table.add_column("Source ID", style="cyan", width=22)
    table.add_column("Account ID", style="dim", width=20)
    table.add_column("Platform", width=11)
    table.add_column("Kind", width=15)
    table.add_column("File / Title", style="white")
    table.add_column("Status", width=9)

    for src in items:
        st = src.get("status", "active")
        st_fmt = f"[green]{st}[/green]" if st == "active" else f"[red]{st}[/red]"
        table.add_row(
            str(src.get("source_id", "")),
            str(src.get("account_id") or "-"),
            str(src.get("platform", "")),
            str(src.get("artifact_kind", "")),
            str(src.get("file_name") or src.get("title") or ""),
            st_fmt,
        )
    console.print(table)


def revoke_source(
    target: str = typer.Option(..., "--target", "-t", help="Target individual name"),
    source_id: Optional[str] = typer.Option(None, "--source-id", help="Manifest source_id to revoke"),
    account_id: Optional[str] = typer.Option(None, "--account-id", help="Revoke an entire linked account_id and all its ingested sources"),
    file_name: Optional[str] = typer.Option(None, "--file-name", help="Specific raw_data file name to revoke"),
    url: Optional[str] = typer.Option(None, "--url", help="Specific source URL to revoke"),
    rebuild: bool = typer.Option(True, "--rebuild/--no-rebuild", help="Propagate revocation by recompiling skills, graph, vectors, and character vault"),
) -> None:
    """Revoke a source or linked account and propagate cleanup + recompilation across vectors, graph, and vault."""
    print_banner()
    try:
        dirs = settings.get_target_dirs(target, create=False)
        if not dirs.base_dir.exists():
            console.print(f"[bold red]Error:[/bold red] Profile '{target}' does not exist.")
            raise typer.Exit(1)
        account_unlinked = False
        if account_id:
            reg = AccountRegistry(target, dirs)
            acc = reg.get_account(account_id)
            if acc and acc.get("status") == "active":
                reg.unlink_account(acc["account_id"], reason="revoked_via_cli")
                account_id = acc["account_id"]
                account_unlinked = True
        try:
            receipt = SourceLifecycleManager(target, dirs).revoke_and_rebuild(
                source_id=source_id,
                account_id=account_id,
                file_name=file_name,
                source_url=url,
                rebuild=rebuild,
            )
        except ValueError as exc:
            only_account_selector = account_id and not (source_id or file_name or url)
            if account_unlinked and only_account_selector and "No active source matched" in str(exc):
                # The account itself was revoked; it simply had no ingested sources to remove.
                console.print(
                    Panel(
                        f"[bold green]✔ Linked account {account_id} revoked.[/bold green]\n"
                        "It had no ingested sources, so no corpus files were deleted and no rebuild was needed.",
                        title=f"Source Lifecycle: {target}",
                        border_style="green",
                    )
                )
                return
            raise
    except (ProfileSlugCollisionError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    console.print(
        Panel(
            f"[bold green]✔ Revocation & Propagation Complete[/bold green]\n"
            f"[bold white]Status:[/bold white] [cyan]{receipt['status']}[/cyan]\n"
            f"[bold white]Revoked Source IDs:[/bold white] {', '.join(receipt.get('revoked_source_ids', [])) or '-'}\n"
            f"[bold white]Deleted Raw Files:[/bold white] {len(receipt.get('deleted_raw_files', []))}\n"
            f"[bold white]Removed Cultural Entries:[/bold white] {receipt.get('removed_cultural_entries', 0)}\n"
            f"[bold white]Remaining Primary Docs:[/bold white] {receipt.get('remaining_primary_documents', 0)}\n"
            f"[bold white]Recompiled Vault:[/bold white] {receipt.get('recompiled')} (Verdict: {receipt.get('evaluation_verdict')})",
            title=f"Source Lifecycle: {target}",
            border_style="green",
        )
    )
