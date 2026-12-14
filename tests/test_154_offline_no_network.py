"""1.5.4: WHO_PROVIDER=offline must not call literature APIs during learn unless --research is given."""

from pathlib import Path

from typer.testing import CliRunner

from who.cli import app
from who.learn.academic_researcher import AcademicResearcher

runner = CliRunner()


def _prepare(tmp_path: Path, target: str) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(
        "I require independent audits before every agreement. Written guarantees come first, always.",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["harvest", "--target", target, "--docs-dir", str(docs), "--authorship", "self"]).exit_code == 0


def test_offline_learn_makes_no_research_calls(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(AcademicResearcher, "research_markers", lambda self, *a, **k: calls.append(1) or [])
    _prepare(tmp_path, "OfflineUser")
    res = runner.invoke(app, ["learn", "--target", "OfflineUser"])
    assert res.exit_code == 0, res.output
    assert calls == []
    assert "skipped" in res.output.lower()


def test_research_flag_opts_in(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(AcademicResearcher, "research_markers", lambda self, *a, **k: calls.append(1) or [])
    _prepare(tmp_path, "OptInUser")
    res = runner.invoke(app, ["learn", "--target", "OptInUser", "--research"])
    assert res.exit_code == 0, res.output
    assert calls == [1]
