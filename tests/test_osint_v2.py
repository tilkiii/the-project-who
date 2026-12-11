"""
Unit tests for who?? OSINT Enhancements:
1. Social Media & Username Intelligence (src.harvest.social_osint)
2. Cyber Footprint & Breach Auditing (src.harvest.cyber_footprint)
3. Multi-Target Social Network & Entity Resolution (src.vault.social_graph)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from who.cli import app
from who.config import settings
from who.harvest.social_osint import SocialOSINTHunter
from who.vault.social_graph import SocialGraphAnalyzer

runner = CliRunner()


def test_social_osint_hunter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = "Test Target"
    dirs = settings.get_target_dirs(target)
    hunter = SocialOSINTHunter(target, dirs)

    def fake_probe(self, platform: str, spec: dict, username: str):
        if platform == "GitHub":
            return {
                "platform": "GitHub",
                "url": f"https://github.com/{username}",
                "exists": True,
                "category": spec.get("category", "Code & Development"),
                "icon": spec.get("icon", "🐙"),
                "bio_snippet": "Mock GitHub profile for offline determinism",
                "metadata": {"name": "The Octocat", "public_repos": 8},
            }
        return None

    monkeypatch.setattr(SocialOSINTHunter, "probe_single_platform", fake_probe)

    spec = {
        "url": "https://api.github.com/users/{username}",
        "check_type": "json_api",
        "category": "Code & Development",
        "icon": "🐙",
    }

    res = hunter.probe_single_platform("GitHub", spec, "octocat")
    assert res is not None
    assert res["exists"] is True
    assert "github.com" in res["url"]

    # Test quarantined candidate persistence (zero raw_data write)
    hunter._ingest_discovered_dossier("octocat", [res])
    assert list(dirs.raw_data_dir.glob("social_osint_dossier_*.md")) == []
    cand_file = dirs.vault_dir / "osint_candidates.json"
    assert cand_file.exists()
    cand_payload = json.loads(cand_file.read_text(encoding="utf-8"))
    assert len(cand_payload["candidates"]) >= 1
    assert cand_payload["candidates"][0]["identity_status"] == "candidate"
    assert cand_payload["candidates"][0]["platform"] == "GitHub"


def test_social_graph_analyzer(tmp_path: Path):
    targets = ["Target X", "Test Target"]
    analyzer = SocialGraphAnalyzer(targets, output_dir=tmp_path)
    network = analyzer.build_multi_target_network()

    assert network["total_nodes"] >= 2
    assert "nodes" in network
    assert "edges" in network
    assert "shared_bridges" in network
    assert "broker_nodes_ranking" in network

    # Verify HTML visualizer generation
    html_files = list(tmp_path.glob("social_network_*.html"))
    assert len(html_files) >= 1
    html_content = html_files[0].read_text(encoding="utf-8")
    assert "d3.v7.min.js" in html_content
    assert "Social Network Intelligence Graph" in html_content


def test_cli_hunt_network_commands(monkeypatch: pytest.MonkeyPatch):
    def fake_probe(self, platform: str, spec: dict, username: str):
        if platform == "GitHub":
            return {
                "platform": "GitHub",
                "url": f"https://github.com/{username}",
                "exists": True,
                "category": spec.get("category", "Code & Development"),
                "icon": spec.get("icon", "🐙"),
                "bio_snippet": "Offline test bio",
                "metadata": {"name": username},
            }
        return None

    monkeypatch.setattr(SocialOSINTHunter, "probe_single_platform", fake_probe)

    # 1. Test CLI hunt
    res_hunt = runner.invoke(app, ["hunt", "--target", "Test Target", "--username", "torvalds"])
    assert res_hunt.exit_code == 0
    assert "Username Hunt" in res_hunt.output

    # 2. Test CLI network (both participants need an existing profile since 1.5.1)
    tx = settings.get_target_dirs("Target X")
    (tx.raw_data_dir / "doc.md").write_text("Target X values transparent audit protocols.", encoding="utf-8")
    res_net = runner.invoke(app, ["network", "--targets", "Target X, Test Target"])
    assert res_net.exit_code == 0
    assert "Social Network Link Analysis" in res_net.output
    assert "Interactive D3.js Social Graph" in res_net.output
