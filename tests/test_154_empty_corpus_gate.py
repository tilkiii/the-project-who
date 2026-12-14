"""1.5.4: learn/build-vault must refuse to build a profile when no passage is attributed to the target."""

from pathlib import Path

from typer.testing import CliRunner

from who.cli import app
from who.config import settings

runner = CliRunner()


def test_auto_authorship_without_target_speech_builds_no_profile(tmp_path: Path):
    docs = tmp_path / "texts"
    docs.mkdir()
    (docs / "notlar.md").write_text(
        "Bağımsız denetim her sözleşmede şart olmalı. Yazılı güvence olmadan hiçbir anlaşmaya imza atılmaz.",
        encoding="utf-8",
    )
    target = "AutoNoSpeech"
    assert runner.invoke(app, ["harvest", "--target", target, "--docs-dir", str(docs)]).exit_code == 0

    learn = runner.invoke(app, ["learn", "--target", target])
    assert learn.exit_code == 1
    assert "EMPTY_CORPUS" in learn.output

    build = runner.invoke(app, ["build-vault", "--target", target])
    assert build.exit_code == 1
    assert "EMPTY_CORPUS" in build.output

    vault = settings.get_target_dirs(target).vault_dir
    assert not (vault / "character.json").exists()
    assert not (vault / "mindset_summary.md").exists()


def test_self_authored_doc_still_builds(tmp_path: Path):
    docs = tmp_path / "texts"
    docs.mkdir()
    (docs / "notlar.md").write_text(
        "Bağımsız denetim her sözleşmede şart olmalı. Yazılı güvence olmadan hiçbir anlaşmaya imza atmam.",
        encoding="utf-8",
    )
    target = "SelfAuthored"
    assert runner.invoke(app, ["harvest", "--target", target, "--docs-dir", str(docs), "--authorship", "self"]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", target]).exit_code == 0
    assert (settings.get_target_dirs(target).vault_dir / "character.json").exists()
