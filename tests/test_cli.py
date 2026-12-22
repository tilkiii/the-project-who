"""
Integration tests for who?? Typer CLI subcommands.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from who.cli import app

runner = CliRunner()


def test_cli_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert all(command in result.output for command in ("harvest", "learn", "build-vault", "explain", "ask"))


def test_cli_harvest_and_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("who.harvest.academic_harvester.AcademicHarvester.search_author_publications", lambda self, author, max_results=5: [])
    target = "Test Target"
    # Create sample doc for harvest
    doc_file = tmp_path / "test_notes.md"
    doc_file.write_text("# Target Philosophy\n\n[TARGET_PRIMARY]: We prioritize empirical proof and open consensus protocols over centralized decree.", encoding="utf-8")

    # 1. Harvest
    res_harvest = runner.invoke(app, ["harvest", "--target", target, "--docs-dir", str(tmp_path), "--authorship", "self"])
    assert res_harvest.exit_code == 0
    assert "Harvest completed" in res_harvest.output

    # 2. Learn
    res_learn = runner.invoke(app, ["learn", "--target", target])
    assert res_learn.exit_code == 0
    assert "Learning phase completed" in res_learn.output

    # 3. Topics
    res_topics = runner.invoke(app, ["topics", "--target", target])
    assert res_topics.exit_code == 0

    # 4. Build Vault
    res_vault = runner.invoke(app, ["build-vault", "--target", target])
    assert res_vault.exit_code == 0
    assert "Vault Built Successfully" in res_vault.output

    # 5. Graph
    res_graph = runner.invoke(app, ["graph", "--target", target])
    assert res_graph.exit_code == 0

    # 6. Graph Export
    res_export = runner.invoke(app, ["graph-export", "--target", target])
    assert res_export.exit_code == 0
    assert "Knowledge Graph exported" in res_export.output

    # 7. Evaluate Profile
    res_eval = runner.invoke(app, ["evaluate-profile", "--target", target])
    assert res_eval.exit_code == 0
    assert "Profile data:" in res_eval.output  # 1.7.0: counts, no overall rating
    assert "%" not in res_eval.output

    # 8. Explain
    res_explain = runner.invoke(app, ["explain", "--target", target, "--claim", "Target rejects centralized governance"])
    assert res_explain.exit_code == 0
    assert "Evidence" in res_explain.output and "passage" in res_explain.output

    # 9. Psych Insights
    res_psych = runner.invoke(app, ["psych-insights", "--target", target])
    assert res_psych.exit_code == 0

    # 10. Ask
    res_ask = runner.invoke(app, ["ask", "--target", target, "--prompt", "What is Target's view on consensus?"])
    assert res_ask.exit_code == 0

    # 11. Simulate
    res_sim = runner.invoke(app, ["simulate", "--target", target, "--scenario", "An enterprise asks Target to endorse proprietary closed systems"])
    assert res_sim.exit_code == 1 and "needs an AI provider" in res_sim.output  # 1.7.0

    # 12. Compose
    res_compose = runner.invoke(app, ["compose", "--target", target, "--goal", "Invite Target to keynote on open consensus"])
    assert res_compose.exit_code == 1 and "needs an AI provider" in res_compose.output  # 1.7.0

    # 13. Providers Audit
    res_prov = runner.invoke(app, ["providers"])
    assert res_prov.exit_code == 0
    assert "Google Gemini" in res_prov.output
    assert "OpenAI" in res_prov.output


def test_cli_harvest_author_papers_is_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = []

    def spy_search(self, author: str, max_results: int = 5):
        calls.append((author, max_results))
        return [{"title": "Opt-in Sample Paper"}]

    monkeypatch.setattr("who.harvest.academic_harvester.AcademicHarvester.search_author_publications", spy_search)
    doc_file = tmp_path / "sample.md"
    doc_file.write_text("[TARGET_PRIMARY]: Empirical statement on institutional transparency.", encoding="utf-8")

    # Default harvest MUST NOT search for authored papers
    res_default = runner.invoke(app, ["harvest", "--target", "OptIn Target", "--docs-dir", str(tmp_path), "--authorship", "self"])
    assert res_default.exit_code == 0
    assert len(calls) == 0

    # Explicit --author-papers triggers author search
    res_opt_in = runner.invoke(app, ["harvest", "--target", "OptIn Target", "--docs-dir", str(tmp_path), "--authorship", "self", "--author-papers"])
    assert res_opt_in.exit_code == 0
    assert len(calls) == 1
    assert calls[0][0] == "OptIn Target"
