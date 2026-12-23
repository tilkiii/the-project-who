"""1.6.0: Turkish claims and questions work on an English corpus, and the result says when they cannot."""

import pytest

import who.utils.translation as translation
from who.config import settings
from who.engine.explainability_engine import ExplainabilityEngine

CORPUS = "I reject unilateral contract revisions without reciprocal safeguards. I require empirical verification."
CLAIM = "Tek taraflı sözleşme değişikliğini reddeder"


@pytest.fixture
def dirs():
    d = settings.get_target_dirs("CrossLang")
    (d.raw_data_dir / "a.md").write_text("---\nauthorship_mode: self\n---\n\n" + CORPUS + "\n", encoding="utf-8")
    translation._translate_cached.cache_clear()
    translation._alternatives_cached.cache_clear()
    return d


@pytest.fixture
def fake_provider(monkeypatch):
    """Pretend that a provider is active for translation only; nothing leaves the process."""
    calls = []
    answers = {}

    class _Settings:
        active_provider = "fake"

    def fake_llm(prompt, **kwargs):
        calls.append(prompt)
        return answers.get("text", "")

    monkeypatch.setattr(translation, "settings", _Settings())
    monkeypatch.setattr(translation, "call_llm", fake_llm)
    return calls, answers


def test_offline_result_says_the_claim_was_not_checked(dirs):
    res = ExplainabilityEngine("CrossLang", dirs).explain_claim(CLAIM)
    assert res["evidence_alignment_status"] == "LANGUAGE_MISMATCH"
    assert res["evidence"]["supporting"] == 0
    assert "another language" in res["required_phrasing"]


def test_claim_is_translated_and_checked(dirs, fake_provider):
    calls, answers = fake_provider
    answers["text"] = "Rejects unilateral contract revisions."
    res = ExplainabilityEngine("CrossLang", dirs).explain_claim(CLAIM)
    assert res["evidence_alignment_status"] == "SUPPORTED"
    assert res["original_claim"] == CLAIM
    assert res["translated_claim"] == answers["text"]
    # Only the user's claim is sent, never the corpus.
    # (1.6.1 makes a second call, for other translations of the same words.)
    assert calls and all("reciprocal" not in c and "empirical" not in c for c in calls)


def test_translated_opposite_is_contradicted(dirs, fake_provider):
    fake_provider[1]["text"] = "Accepts unilateral contract revisions."
    res = ExplainabilityEngine("CrossLang", dirs).explain_claim("Tek taraflı sözleşme değişikliğini kabul eder")
    assert res["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"


def test_same_language_claim_is_never_sent_anywhere(dirs, fake_provider):
    ExplainabilityEngine("CrossLang", dirs).explain_claim("Requires empirical verification")
    assert fake_provider[0] == []


@pytest.mark.parametrize("bad", ["", "Line one\nLine two", "(Offline mode: configure a key)", "x" * 2000])
def test_unusable_translation_is_ignored(dirs, fake_provider, bad):
    fake_provider[1]["text"] = bad
    assert translation.translate(CLAIM, "en") is None


def test_lexical_search_translates_the_question(dirs, fake_provider):
    fake_provider[1]["text"] = "What about unilateral contract revisions?"
    hits = translation.search_across_languages(dirs.raw_data_dir, "Tek taraflı değişiklik hakkında ne düşünüyor?", "CrossLang")
    assert hits and "unilateral" in hits[0]["text"]
