"""1.5.4: a fresh install without profiles/ is NOT_INITIALIZED, not a critical failure."""

from pathlib import Path

from typer.testing import CliRunner

from who.cli import app
from who.config import settings

runner = CliRunner()


def test_doctor_fresh_install_passes(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "profiles_dir", tmp_path / "profiles_not_created_yet")
    res = runner.invoke(app, ["doctor"])
    assert "NOT INITIALIZED" in res.output
    assert "PASSED" in res.output
    assert res.exit_code == 0


def test_doctor_unwritable_location_fails(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "profiles_dir", tmp_path / "missing_parent" / "profiles")
    res = runner.invoke(app, ["doctor"])
    assert "NOT WRITABLE" in res.output
    assert "FAILED" in res.output
