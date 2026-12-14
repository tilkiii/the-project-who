"""1.6.0: `who-twin init` sets up a provider and the first profile without leaking keys or guessing authorship."""

import subprocess

import pytest
from typer.testing import CliRunner

from who.cli import app
from who.cli.commands.setup import _env_file_is_exposed, update_env_file
from who.config import settings

runner = CliRunner()
KEY = "test-key-not-real"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "")
    docs = tmp_path / "texts"
    docs.mkdir()
    (docs / "a.md").write_text(
        "I require independent audits before signing any contract. I reject unilateral changes to shared terms. "
        "Transparent reporting builds trust, and written guarantees protect both sides of an agreement.",
        encoding="utf-8",
    )
    return tmp_path


def test_non_interactive_setup_builds_a_profile(workdir):
    res = runner.invoke(app, ["init", "--yes", "--target", "Init User", "--docs-dir", "texts", "--authorship", "self"])
    assert res.exit_code == 0, res.output
    assert "Setup complete" in res.output
    assert "WHO_PROVIDER=offline" in (workdir / ".env").read_text(encoding="utf-8")
    dirs = settings.get_target_dirs("Init User", create=False)
    assert (dirs.vault_dir / "character.json").exists()


def test_interactive_setup(workdir):
    answers = "\n".join(["1", "Wizard User", "no-such-folder", "texts", "1"]) + "\n"
    res = runner.invoke(app, ["init"], input=answers)
    assert res.exit_code == 0, res.output
    assert "Folder not found" in res.output
    assert settings.get_target_dirs("Wizard User", create=False).vault_dir.exists()


def test_key_is_saved_but_never_printed(workdir):
    res = runner.invoke(app, ["init", "--provider", "openai"], input=f"{KEY}\n\n")
    assert res.exit_code == 0, res.output
    assert KEY not in res.output
    assert "sent to that provider" in " ".join(res.output.split())
    assert f"OPENAI_API_KEY={KEY}" in (workdir / ".env").read_text(encoding="utf-8")


def test_env_update_keeps_other_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# my notes\nGEMINI_API_KEY=keep-me\nWHO_PROVIDER=gemini\n", encoding="utf-8")
    update_env_file(env, {"WHO_PROVIDER": "ollama", "NEW": "1"})
    assert env.read_text(encoding="utf-8") == "# my notes\nGEMINI_API_KEY=keep-me\nWHO_PROVIDER=ollama\nNEW=1\n"


@pytest.mark.parametrize(
    "args, code, message",
    [
        (["--provider", "nope"], 2, "Unknown provider"),
        (["--provider", "openai"], 1, "OPENAI_API_KEY is not set"),
        (["--target", "A B", "--docs-dir", "missing", "--authorship", "self"], 1, "Folder not found"),
        (["--target", "A B", "--docs-dir", "texts"], 2, "does not guess who wrote"),
        (["--target", "A B", "--docs-dir", "texts", "--authorship", "me"], 2, "Unknown authorship"),
    ],
)
def test_errors(workdir, args, code, message):
    res = runner.invoke(app, ["init", "--yes", *args])
    assert res.exit_code == code
    assert message in " ".join(res.output.split())


def test_warns_when_git_would_commit_the_env_file(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    env = tmp_path / ".env"
    env.write_text("A=1\n", encoding="utf-8")
    assert _env_file_is_exposed(env)
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")
    assert not _env_file_is_exposed(env)
