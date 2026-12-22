"""1.5.4: ask/Oracle must reject answers that cite passages which were never retrieved."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import who.engine.oracle as oracle_mod
from who.cli import app
from who.config import settings
from who.engine.oracle import Oracle

runner = CliRunner()
TARGET = "CitationGateUser"


@pytest.fixture
def built_target(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "audit.md").write_text(
        "Independent audits must be part of every contract I sign. "
        "I never sign an agreement without written guarantees and transparent audit reports.\n\n"
        "Contract clauses should be written clearly so independent auditors can verify every obligation.",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["harvest", "--target", TARGET, "--docs-dir", str(docs), "--authorship", "self"]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", TARGET]).exit_code == 0
    return settings.get_target_dirs(TARGET)


def test_fabricated_passage_reference_is_rejected(built_target, monkeypatch):
    monkeypatch.setattr(oracle_mod, "call_llm", lambda *a, **k: "This person lives in Atlantis. [P999]")
    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)  # 1.7.0: answers need a provider
    res = Oracle(TARGET, built_target).ask("What do they think about independent audits and contracts?")
    assert res["passage_citations"], "precondition: retrieval must find real passages"
    assert res["evidence_status"] == "INVALID_CITATION"
    assert res["confidence_score"] == 0.0
    assert "Atlantis" not in res["answer"]
    assert res["invalid_citations"] == ["P999"]


def test_valid_reference_is_kept(built_target, monkeypatch):
    monkeypatch.setattr(oracle_mod, "call_llm", lambda *a, **k: "They require independent audits. [P1]")
    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)  # 1.7.0: answers need a provider
    res = Oracle(TARGET, built_target).ask("What do they think about independent audits and contracts?")
    assert res["evidence_status"] in ("EVIDENCE_MATCHED", "CONTESTED_EVIDENCE")
    assert res["confidence_score"] > 0.0


def test_uncited_answer_is_downgraded(built_target, monkeypatch):
    monkeypatch.setattr(oracle_mod, "call_llm", lambda *a, **k: "They have two daughters.")
    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)  # 1.7.0: answers need a provider
    res = Oracle(TARGET, built_target).ask("What do they think about independent audits and contracts?")
    assert res["evidence_status"] == "UNCITED_ANSWER"
    assert res["confidence_score"] <= 0.25
