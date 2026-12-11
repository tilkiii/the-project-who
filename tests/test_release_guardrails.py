"""Offline tests for the release guardrail scripts in scripts/."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hygiene = _load("check_commit_hygiene")
preflight = _load("release_preflight")

OWNER = "muctebaozdemir.59@gmail.com"


def _commit(message="Release 1.0.0: fix things", an="tilkiii", ae=OWNER, cn="tilkiii", ce=OWNER):
    return hygiene.Commit("a" * 40, an, ae, cn, ce, message)


def test_clean_commit_passes():
    assert hygiene.commit_problems(_commit(), require_owner=True) == []


def test_provider_name_in_subject_is_allowed():
    assert hygiene.commit_problems(_commit("feat: Claude as default provider\n\nUses the Anthropic API.")) == []


@pytest.mark.parametrize(
    "trailer",
    [
        "Co-Authored-By: Claude Opus <noreply@anthropic.com>",
        "co-authored-by: someone <bot@users.noreply.github.com>",
        "Claude-Session: https://example.invalid/session",
    ],
)
def test_attribution_trailers_are_rejected(trailer):
    assert hygiene.commit_problems(_commit(f"Release 1.0.0\n\n{trailer}\n"))


def test_human_co_author_is_allowed():
    assert hygiene.commit_problems(_commit("Fix\n\nCo-Authored-By: Jane Doe <jane@example.com>\n")) == []


@pytest.mark.parametrize(
    "field",
    [{"ae": "x@users.noreply.github.com"}, {"ce": "noreply@anthropic.com"}, {"an": "Claude"}],
)
def test_bot_identities_are_rejected(field):
    assert hygiene.commit_problems(_commit(**field))


def test_required_owner_is_enforced():
    problems = hygiene.commit_problems(_commit(ae="other@example.com"), require_owner=True)
    assert any("is not the maintainer" in p for p in problems)
    assert hygiene.commit_problems(_commit(ce="other@example.com"), require_owner=True)


OWNER_NOREPLY = "122787898+tilkiii@users.noreply.github.com"


@pytest.mark.parametrize("require_owner", [False, True])
def test_web_flow_committer_with_owner_author_passes(require_owner):
    commit = _commit(cn="GitHub", ce="noreply@github.com")
    assert hygiene.commit_problems(commit, require_owner=require_owner) == []
    commit = _commit(ae=OWNER_NOREPLY, cn="GitHub", ce="noreply@github.com")
    assert hygiene.commit_problems(commit, require_owner=require_owner) == []


@pytest.mark.parametrize("require_owner", [False, True])
def test_web_flow_committer_with_other_author_fails(require_owner):
    commit = _commit(an="someone", ae="someone@example.com", cn="GitHub", ce="noreply@github.com")
    assert hygiene.commit_problems(commit, require_owner=require_owner)


@pytest.mark.parametrize("require_owner", [False, True])
def test_owner_noreply_author_passes(require_owner):
    commit = _commit(ae=OWNER_NOREPLY, ce=OWNER_NOREPLY)
    assert hygiene.commit_problems(commit, require_owner=require_owner) == []


def test_foreign_noreply_author_fails():
    assert hygiene.commit_problems(_commit(ae="noreply@users.noreply.github.com"))
    assert hygiene.commit_problems(_commit(ae="99+stranger@users.noreply.github.com"))


def test_web_flow_lookalike_committer_fails():
    assert hygiene.commit_problems(_commit(cn="Claude", ce="noreply@github.com"))


PYPROJECT = '[project]\nname = "the-project-who"\nversion = "2.0.1"\n'
INIT = '__version__ = "2.0.1"\n'
CHANGELOG = "# Changelog\n\n## [2.0.1] - 2026-01-01\n\n- x\n"


def test_preflight_passes_when_everything_matches():
    assert preflight.preflight_problems("v2.0.1", PYPROJECT, INIT, CHANGELOG) == []


@pytest.mark.parametrize(
    "tag,pyproject,init,changelog",
    [
        ("v2.0.2", PYPROJECT, INIT, CHANGELOG),
        ("v2.0.1", PYPROJECT.replace("2.0.1", "2.0.0"), INIT, CHANGELOG),
        ("v2.0.1", PYPROJECT, INIT.replace("2.0.1", "2.0.0"), CHANGELOG),
        ("v2.0.1", PYPROJECT, INIT, "# Changelog\n\n## [2.0.0]\n"),
        ("2.0.1", PYPROJECT, INIT, CHANGELOG),
    ],
)
def test_preflight_rejects_mismatches(tag, pyproject, init, changelog):
    assert preflight.preflight_problems(tag, pyproject, init, changelog)


def test_repository_versions_are_consistent():
    import who

    tag = f"v{who.__version__}"
    problems = preflight.preflight_problems(
        tag,
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        (ROOT / "src" / "who" / "__init__.py").read_text(encoding="utf-8"),
        (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
    )
    assert problems == []
