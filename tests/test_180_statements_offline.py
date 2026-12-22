"""1.8.0: without a provider, a claim is compared with one sentence as a statement: who, does or does not, what."""

import pytest

from who.config import settings
from who.engine.claim_verifier import compare, verify_claim
from who.engine.explainability_engine import ExplainabilityEngine
from who.utils.text_cleaner import search_raw_corpus_paragraphs
from who.utils.word_forms import same_base


@pytest.mark.parametrize(
    ("a", "b", "language"),
    [
        ("teaches", "teach", "en"),
        ("flew", "flies", "en"),
        ("bahçesini", "bahçemi", "tr"),
        ("gidiyor", "giderim", "tr"),
        ("oğlu", "oğlum", "tr"),
    ],
)
def test_two_forms_of_one_word(a, b, language):
    assert same_base(a, b, language)


@pytest.mark.parametrize(("a", "b", "language"), [("sells", "sails", "en"), ("kitap", "kira", "tr")])
def test_two_different_words(a, b, language):
    assert not same_base(a, b, language)


@pytest.mark.parametrize(
    ("claim", "sentence", "expected"),
    [
        ("Teaches chess", "I teach chess to beginners.", "aligned"),
        ("Never lends tools", "I do not lend tools.", "aligned"),
        ("Lends tools", "I never lend my tools.", "contradicting"),
        ("Loves winter", "I hate winter.", "contradicting"),
        ("Supports the bridge", "I am against the bridge.", "contradicting"),
        ("Has a sister", "My sister lives in Oslo.", "aligned"),
        ("Reads old maps", "I read old maps.", "aligned"),
        ("Sells wooden spoons", "I carve wooden spoons and sell them.", "aligned"),
        ("Halıları satar", "Halıları yıkarım ve satarım.", "aligned"),
        ("Bahçesini sular", "Bahçemi her akşam sularım.", "aligned"),
        ("Bahçesini sulamaz", "Bahçemi her akşam sularım.", "contradicting"),
        ("Köprüyü destekliyor", "Köprüye karşıyım.", "contradicting"),
        ("Peynir yemez", "Peynir yemiyorum, ezelden beri böyleyim.", "aligned"),
    ],
)
def test_a_statement_and_its_opposite(claim, sentence, expected):
    assert compare(claim, sentence) == expected


@pytest.mark.parametrize(
    ("claim", "sentence"),
    [
        ("Sells the boat", "I sold the boat."),  # another time
        ("Moved to the island", "I moved out of the island."),  # the other direction
        ("Opposes the bridge", "I support the farmers who oppose the bridge."),  # someone else
        ("Lies", "I do not trust neighbours who lie."),
        ("Is a chess expert", "I have no chess board."),
        ("Lends children tools", "I don't lend the children money."),
        ("Köprüye karşı çıkıyor", "Köprüye karşı çıkan çiftçileri seviyorum."),
    ],
)
def test_the_same_words_with_another_meaning_do_not_support(claim, sentence):
    assert compare(claim, sentence) != "aligned"


@pytest.mark.parametrize(
    ("claim", "sentence"),
    [
        ("Lies", "I do not trust neighbours who lie."),
        ("Is a chess expert", "I have no chess board."),
        ("Lends children tools", "I don't lend the children money."),
        ("Needs a map to travel", "I can't travel without a map."),
    ],
)
def test_a_denial_of_something_else_is_no_conflict(claim, sentence):
    assert compare(claim, sentence) != "contradicting"


def test_a_negation_after_the_main_verb_counts():
    assert compare("Thinks fees should not be raised", "I think fees should be raised.") == "contradicting"
    assert compare("Thinks fees should not be raised", "I think fees should not be raised.") == "aligned"


def test_one_sentence_must_show_the_claim():
    assert verify_claim("Paints boats", ["I repair boats.", "I paint fences."])["status"] != "SUPPORTED"
    assert verify_claim("Paints fences", ["I repair boats.", "I paint fences."])["status"] == "SUPPORTED"


def _corpus(name, *paragraphs):
    dirs = settings.get_target_dirs(name)
    text = "---\nauthorship_mode: self\n---\n\n" + "\n\n".join(paragraphs) + "\n"
    (dirs.raw_data_dir / "a.md").write_text(text, encoding="utf-8")
    return dirs


def test_short_sentences_are_found():
    dirs = _corpus("ShortUser", "The harbour was quiet that year and the ferries came late.", "I do not eat ham.", "Et yemem.")
    for query, text in (("Eats ham", "I do not eat ham."), ("Et yer", "Et yemem.")):
        assert [m["text"] for m in search_raw_corpus_paragraphs(dirs.raw_data_dir, query, all_terms=True)] == [text]


@pytest.mark.parametrize(
    ("claim", "status"),
    [
        ("Does not eat ham", "SUPPORTED"),
        ("Eats ham", "CONTRADICTED_BY_CORPUS"),
        ("Bahçesini sular", "SUPPORTED"),
        ("Bahçesini sulamaz", "CONTRADICTED_BY_CORPUS"),
    ],
)
def test_explain_without_a_provider(claim, status):
    turkish = "Bahçe" in claim
    dirs = _corpus("StatementUser", "Bahçemi her akşam sularım." if turkish else "I do not eat ham.")
    assert ExplainabilityEngine("StatementUser", dirs).explain_claim(claim)["evidence_alignment_status"] == status


def test_words_that_only_look_like_a_statement_give_no_full_support():
    dirs = _corpus("WishUser", "Param olsa ada alırım.", "I sold the boat.")
    engine = ExplainabilityEngine("WishUser", dirs)
    for claim in ("Ada alır", "Sells the boat"):
        assert engine.explain_claim(claim)["evidence_alignment_status"] != "SUPPORTED", claim
