"""1.6.1: a translated claim matches the corpus when the translator picks a synonym, and never gains support it lacks."""

import json

import pytest

import who.utils.translation as translation
from who.config import settings
from who.engine.claim_verifier import compare, use_corpus_words
from who.engine.explainability_engine import ExplainabilityEngine

CORPUS = (
    "I reject unilateral contract revisions without reciprocal safeguards.\n\n"
    "I require empirical verification before any decision.\n\n"
    "Trust is never granted on goodwill."
)
ALTERNATIVES = {"mutual": ["reciprocal", "joint"], "confidence": ["trust"], "unilateral": ["one-sided"]}


@pytest.fixture
def explain(monkeypatch):
    """Run explain with a scripted translation; nothing leaves the process."""
    translation._translate_cached.cache_clear()
    translation._alternatives_cached.cache_clear()

    def run(claim, translated, alternatives=None, corpus=CORPUS, name="SynonymUser"):
        dirs = settings.get_target_dirs(name)
        (dirs.raw_data_dir / "a.md").write_text("---\nauthorship_mode: self\n---\n\n" + corpus + "\n", encoding="utf-8")

        class _Settings:
            active_provider = "fake"

        def fake_llm(prompt, **kwargs):
            if prompt.startswith("Translate"):
                return translated
            return json.dumps(ALTERNATIVES if alternatives is None else alternatives)

        monkeypatch.setattr(translation, "settings", _Settings())
        monkeypatch.setattr(translation, "call_llm", fake_llm)
        return ExplainabilityEngine(name, dirs).explain_claim(claim)

    return run


def test_true_claim_is_supported(explain):
    res = explain(
        "Karşılıklı güvence olmadan tek taraflı sözleşme değişikliğini reddeder",
        "Rejects unilateral contract modification without mutual assurance",
    )
    assert res["evidence_alignment_status"] == "SUPPORTED", res["unverified_details"]
    assert res["translation_word_choices"]["mutual"] == "reciprocal"


def test_reversed_claims_are_contradicted(explain):
    res = explain("Tek taraflı sözleşme değişikliğini kabul eder", "Accepts unilateral contract modification")
    assert res["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"
    res = explain("İyi niyete dayanarak güven verir", "Gives confidence based on good intention")
    assert res["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"


def test_invented_detail_stays_unverified(explain):
    res = explain(
        "Berlin'deki dava yüzünden tek taraflı sözleşme değişikliğini reddeder",
        "Rejects unilateral contract modification because of the lawsuit in Berlin",
    )
    assert res["evidence_alignment_status"] == "PARTIALLY_SUPPORTED"
    assert {"lawsuit", "Berlin"} <= set(res["unverified_details"])


def test_unrelated_claim_stays_unsupported(explain):
    res = explain("Deniz kenarında yaşamayı ister", "Wants to live by the seaside", {"seaside": ["coast", "shore"]})
    assert res["evidence_alignment_status"] == "UNSUPPORTED"


def test_plain_word_forms_match_without_help_from_the_provider(explain):
    corpus = "I support remote work for every team.\n\nI support hard deadlines."
    res = explain("Uzaktan çalışmayı destekler", "Supports working remotely", {}, corpus=corpus, name="PlainForms")
    assert res["evidence_alignment_status"] == "SUPPORTED"
    res = explain("Uzaktan çalışmaya karşı çıkar", "Opposes working remotely", {}, corpus=corpus, name="PlainForms")
    assert res["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"
    assert "hardly" not in translation.translation_alternatives("Zar zor destekler", "Hardly supports deadlines", "en")


@pytest.mark.parametrize("answer", [[], {"mutual": "reciprocal"}, {"mutual": [1, None]}, {"": ["x"]}])
def test_malformed_alternatives_are_ignored(explain, answer):
    res = explain("Ampirik doğrulama ister", "Requires empirical verification", answer)
    assert res["evidence_alignment_status"] == "SUPPORTED"


def test_statements_for_and_against_are_both_found(explain):
    """Each passage is compared in its own words, so the other synonym does not hide a contradiction."""
    res = explain(
        "Sözleşme değişikliğini reddeder",
        "Rejects contract modification",
        {},
        corpus="I reject contract revisions.\n\nI accept contract amendments.",
        name="BothSides",
    )
    assert res["evidence_alignment_status"] == "CONTESTED"


def test_word_choice_never_changes_the_direction():
    texts = ["I reject two contract revisions and never trust rumours."]
    for alternatives in (
        {"accepts": ["reject"]},
        {"changes": ["never"]},
        {"changes": ["reject"]},
        {"changes": ["two revisions 2"]},
        {"Berlin": ["contract"]},
    ):
        claim = "Accepts changes in Berlin"
        assert use_corpus_words(claim, alternatives, texts, "en") == (claim, {})


@pytest.mark.parametrize("passage", ["Trust is never granted on goodwill.", "Strategic trust is never granted on rhetoric or goodwill;"])
@pytest.mark.parametrize(
    "claim, expected",
    [
        ("Gives trust based on goodwill", "contradicting"),
        ("Grants trust on goodwill", "contradicting"),
        ("Never grants trust on goodwill", "aligned"),
    ],
)
def test_trust_as_a_noun(passage, claim, expected):
    assert compare(claim, passage) == expected


def test_last_word_of_an_english_claim_is_checked(explain):
    """"Rejects the unilateral ceasefire" shared only "unilateral" with the corpus and was SUPPORTED."""
    res = explain("Rejects the unilateral ceasefire", "")
    assert res["evidence_alignment_status"] == "PARTIALLY_SUPPORTED"
    assert res["unverified_details"] == ["ceasefire"]


def test_stance_verb_is_not_an_unverified_detail(explain):
    res = explain("They require empirical verification", "")
    assert res["evidence_alignment_status"] == "SUPPORTED"
    res = explain("Objects to unilateral contract revisions", "")
    assert res["evidence_alignment_status"] == "SUPPORTED"
