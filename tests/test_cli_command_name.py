"""The console command is `who-twin`; `who` is a deprecated alias (it clashes with the system `who`)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

import who.cli as cli
from who.cli import LEGACY_COMMAND_NOTICE, app

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_registers_who_twin_and_legacy_alias():
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    assert re.search(r'^who-twin = "who\.cli:main"$', section, re.M)
    assert re.search(r'^who = "who\.cli:legacy_main"$', section, re.M)


def test_help_shows_who_twin_name():
    result = CliRunner().invoke(app, ["--help"], prog_name="who-twin")
    assert result.exit_code == 0
    assert "who-twin" in result.output


def test_legacy_main_prints_notice_to_stderr_only(monkeypatch, capsys):
    called = {}

    def fake_app(*args, **kwargs):
        called["prog_name"] = kwargs.get("prog_name")

    monkeypatch.setattr(cli, "app", fake_app)
    cli.legacy_main()
    out, err = capsys.readouterr()
    assert called["prog_name"] == "who"
    assert LEGACY_COMMAND_NOTICE in err
    assert "who-twin" in err
    assert out == ""


def test_module_entrypoint_uses_who_twin_prog_name():
    env = dict(os.environ, WHO_PROVIDER="offline", PROFILES_DIR=str(REPO_ROOT / "profiles"), PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "who.cli", "--help"],
        capture_output=True, text=True, encoding="utf-8", cwd=str(REPO_ROOT), env=env, timeout=60,
    )
    assert proc.returncode == 0
    assert "who-twin" in proc.stdout


def test_user_facing_hints_no_longer_suggest_bare_who():
    bare = re.compile(r"(?<![\w./-])who (harvest|learn|build-vault|doctor|link-account|hunt)\b")
    offenders = []
    for path in (REPO_ROOT / "src" / "who").rglob("*.py"):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if bare.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{i}")
    assert offenders == []
