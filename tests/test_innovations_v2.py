"""
Unit tests for who?? Innovations:
1. Live OSINT Monitor & Cognitive Anomaly Detector (src.harvest.live_monitor)
2. Multi-Agent Swarm Arena Debate Simulation (src.engine.arena)
"""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from who.cli import app
from who.config import settings
from who.engine.arena import SwarmArena
from who.harvest.live_monitor import LiveMonitor

runner = CliRunner()


def test_live_monitor_anomaly_detection(tmp_path: Path):
    target = "Test Target"
    dirs = settings.get_target_dirs(target)

    monitor = LiveMonitor(target, dirs)

    # Simulated candidate item with nocturnal timestamp and dogmatic text
    feed_items = [
        {
            "title": "Midnight Manifesto",
            "content": "Kesinlikle herkes bilmelidir ki, başka hiçbir alternatif asla kabul edilemez. Durum şüphesiz ortadadır.",
            "url": "https://example.org/post1",
            "timestamp": "2026-10-30T02:30:00Z",
            "source_type": "simulated_rss",
        }
    ]

    anomalies = monitor.detect_anomalies(feed_items, ignore_history=True)
    assert len(anomalies) >= 1

    first_anom = anomalies[0]
    assert first_anom["item_title"] == "Midnight Manifesto"
    trigger_types = [t["type"] for t in first_anom["triggers"]]

    # Expect at least circadian nocturnal or dogmatism trigger
    assert any(t in trigger_types for t in ["CIRCADIAN_NOCTURNAL_SPIKE", "DOGMATISM_SURGE"])

    # Verify alerts file was saved
    assert monitor.alerts_file.exists()


def _seed_profile(name: str) -> None:
    d = settings.get_target_dirs(name)
    (d.raw_data_dir / "doc.md").write_text(
        f"{name}: we require empirical verification and transparent audit checkpoints before any agreement.",
        encoding="utf-8",
    )


def test_swarm_arena_execution(tmp_path: Path):
    targets = ["Target X", "Test Target"]
    for t in targets:
        _seed_profile(t)
    topic = "Akademik otonomi ile merkezi kurumsal yönetim arasındaki denge"

    arena = SwarmArena(participant_names=targets, topic=topic, rounds=1, output_dir=tmp_path)
    participants = arena.load_participants()

    assert "Target X" in participants
    assert "Test Target" in participants

    debate_res = arena.run_debate()

    assert debate_res["topic"] == topic
    assert len(debate_res["transcript"]) == 2  # 2 participants x 1 round
    assert "coupled_ising_physics" in debate_res
    ising = debate_res["coupled_ising_physics"]
    assert "final_hamiltonian_H_AB" in ising
    assert "edwards_anderson_overlap_q_AB" in ising
    assert "inter_agent_discourse_jsd" in ising
    assert "phase_equilibrium_verdict" in ising
    assert "synthesis" in debate_res
    assert "consensus_score_pct" in debate_res["synthesis"]
    assert "consensus_divergence_pct" in debate_res["synthesis"]

    # Verify report was generated
    report_files = list(tmp_path.glob("debate_*.md"))
    assert len(report_files) == 1
    content = report_files[0].read_text(encoding="utf-8")
    assert "Multi-Agent Swarm Arena" in content
    assert "Target X" in content


def test_cli_monitor_and_arena_commands():
    _seed_profile("Target X")
    _seed_profile("Test Target")
    # 1. Test CLI monitor
    res_monitor = runner.invoke(app, ["monitor", "--target", "Test Target", "--simulate-feed"])
    assert res_monitor.exit_code == 0
    assert "Live OSINT Monitor" in res_monitor.output

    # 2. Test CLI arena
    res_arena = runner.invoke(app, ["arena", "--targets", "Target X, Test Target", "--topic", "Oyun teorisi ve konsensüs protokolleri", "--rounds", "1"])
    assert res_arena.exit_code == 0
    assert "Swarm Arena Debate" in res_arena.output
    assert "Consensus" in res_arena.output
