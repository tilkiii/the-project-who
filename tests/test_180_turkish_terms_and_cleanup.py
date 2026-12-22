"""1.8: key terms without an AI model (Turkish stems, no function words or verbs), plain topics, more chat context, removed code."""

from __future__ import annotations

import importlib
from unittest.mock import patch

import pytest

from who.config import settings
from who.engine.twin_chat import CHAT_QUOTE_CHARS, CHAT_QUOTES, TwinChat
from who.learn.feature_extractor import FeatureExtractor
from who.learn.key_terms import content_tokens, key_terms, text_language, tr_stem
from who.learn.topic_mapper import TopicMapper
from who.vault.graph_builder import GraphBuilder

# Invented people only.
BEEKEEPER_TR = (
    "Arılarımı her bahar yeniden kontrol ediyorum. Arıcılık benim için bir yaşam biçimi.\n"
    "Bal hasadı yaz sonunda yapılır ve arılar kışa hazırlanır. Arılar çok çalışkan, bal da çok değerli.\n"
    "Arıcılık sabır ister."
)
RUTH_EN = (
    "On Saturdays I repair bicycles for the children on our street. "
    "In spring I keep beehives behind the house, and the beehives need a lot of care."
)


def _terms(text: str) -> list[str]:
    return [str(t["term"]) for t in key_terms(text)]


def test_turkish_word_forms_count_as_one_term():
    terms = {str(t["term"]): int(t["count"]) for t in key_terms(BEEKEEPER_TR)}
    # "Arılarımı", "arılar", "Arılar" are one term; "Arıcılık" twice; "Bal"/"bal" twice.
    assert terms.get("arılar") == 3
    assert terms.get("arıcılık") == 2
    assert terms.get("bal") == 2
    assert tr_stem("arılarımı") == tr_stem("arılar")


def test_turkish_function_words_and_verbs_are_not_terms():
    terms = set(_terms(BEEKEEPER_TR))
    assert not terms & {"her", "için", "bir", "çok", "ve", "benim", "yeniden"}
    assert not terms & {"ediyorum", "yapılır", "hazırlanır", "ister"}
    # Frequent enough to be terms if they were not left out.
    repeated = (
        "Arıcılık sabır ister. Yaz sonunda bal toplanır. Kovan bakımı emek ister. "
        "Sezon sonunda kovanlar temizlenir. Bal hasadı dikkat ister. Ay sonunda arılar dinlenir."
    )
    terms = set(_terms(repeated))
    assert "ister" not in terms and "sonunda" not in terms
    assert not terms & {"toplanır", "temizlenir", "dinlenir"}
    assert "bal" in terms


def test_ascii_turkish_is_turkish_and_its_function_words_are_skipped():
    text = "Selam nasilsin, bu hafta sonu piknik yapalim mi? Piknik icin cok guzel bir yer biliyorum. Piknik harika olur."
    assert text_language(text) == "tr"
    terms = set(_terms(text))
    assert "piknik" in terms
    assert not terms & {"icin", "cok", "selam", "nasilsin", "bir"}


def test_short_english_text_gives_topic_words_not_sentence_openers():
    terms = _terms(RUTH_EN)
    assert "beehives" in terms
    assert "bicycles" in terms
    assert not any(t.lower().startswith(("on ", "saturdays", "in ")) for t in terms)
    assert "keep" not in terms and "behind" not in terms


def test_links_and_file_names_are_not_terms():
    text = "See report_final.pdf and https://example.org/page for the garden plan. The garden plan is ready."
    terms = set(_terms(text))
    assert "garden plan" in terms
    assert not any("pdf" in t or "example" in t or "report" in t for t in terms)


def test_ignore_leaves_out_the_persons_own_name():
    words = [s for _, s in content_tokens("Ayşe Örnek keeps bees near the river.", "en", ignore=["Ayşe", "Örnek"]) if s]
    assert "Ayşe" not in words and "Örnek" not in words


def test_topics_without_text_are_empty_not_invented():
    res = TopicMapper()._fallback_topic_modeling([], nr_topics=5)
    assert res["topics"] == []
    res_noise = TopicMapper()._fallback_topic_modeling(["ve ama çok bir için", "the and of to"], nr_topics=5)
    names = " ".join(t["name"] for t in res_noise["topics"]).lower()
    for seed in ("analysis", "strategy", "governance", "systems", "research"):
        assert seed not in names


def test_topic_names_are_plain_words_from_the_texts():
    docs = [BEEKEEPER_TR, BEEKEEPER_TR.replace("bahar", "sonbahar"), "Bal ve arılar hakkında kısa bir not."]
    res = TopicMapper()._fallback_topic_modeling(docs, nr_topics=3)
    assert res["topics"]
    for topic in res["topics"]:
        assert "Related Dynamics" not in topic["name"]
        assert topic["name"].split(", ")[0] == topic["keywords"][0]
        assert all(kw.lower() in " ".join(docs).lower() for kw in topic["keywords"])


def test_frequent_terms_in_features_use_key_terms():
    feats = FeatureExtractor().extract_features([BEEKEEPER_TR])
    top = feats["top_characteristic_terms"]
    assert top[:3] == ["arılar", "arıcılık", "bal"]
    assert "için" not in top and "ediyorum" not in top


def test_offline_concept_map_uses_key_terms_not_capitalised_words():
    res = GraphBuilder("Ruth Example")._heuristic_graph_extraction(RUTH_EN, source_id="ruth.md")
    names = {e["name"] for e in res["entities"]}
    assert "beehives" in names
    assert not any(n.startswith(("On", "In ")) for n in names)
    for rel in res["relationships"]:
        assert rel["quote"]  # every relation keeps a sentence of the text


def test_chat_passages_are_cut_at_a_word():
    dirs = settings.get_target_dirs("Quote Reader")
    (dirs.raw_data_dir / "notes.md").write_text("Garden notes about tomatoes and compost.", encoding="utf-8")
    passage = ("Compost needs air and water in balance, and I turn the heap every week. " * 20).strip()
    chunks = [
        {"text": passage.replace("every week", f"every {i} weeks"), "similarity_score": 0.9, "metadata": {"speaker": "TARGET_PRIMARY"}}
        for i in range(CHAT_QUOTES + 4)
    ]
    chat = TwinChat("Quote Reader", dirs)
    prompts: list[str] = []

    def fake_llm(prompt, **_kw):
        prompts.append(prompt)
        return "I turn the compost heap every week."

    with patch.object(chat.vector_store, "search_similar", return_value=chunks), patch(
        "who.engine.twin_chat.call_llm", side_effect=fake_llm
    ):
        chat.respond("How do you look after your compost?")
    assert prompts, "the provider was not called"
    quoted = [ln for ln in prompts[0].splitlines() if ln.startswith('- Quotation: "')]
    assert len(quoted) == CHAT_QUOTES
    for line in quoted:
        if "tomatoes" in line:
            continue
        body = line[len('- Quotation: "'):-1]
        assert len(body) <= CHAT_QUOTE_CHARS + 1  # + the ellipsis
        assert body.endswith("…")
        assert body[:-1].split()[-1] in passage.split()  # no word cut in half


@pytest.mark.parametrize(
    "module",
    [
        "who.engine.simulation",
        "who.engine.evaluation.backtest",
        "who.engine.evaluation.action_labels",
        "who.engine.evaluation.parameter_recovery",
    ],
)
def test_removed_modules_are_gone(module):
    with pytest.raises(ImportError):
        importlib.import_module(module)


def test_removed_numbers_are_not_exported():
    import who.engine.evaluator as evaluator
    import who.engine.simulator as simulator
    from who.agent.sdk import CognitiveTwin

    assert not hasattr(simulator, "compute_boltzmann_gibbs_distribution")
    assert not hasattr(evaluator, "compute_murphy_brier_decomposition")
    assert not hasattr(evaluator, "compute_split_conformal_prediction_set")
    assert not hasattr(CognitiveTwin, "backtest")


def _kept(word):
    return content_tokens(f"{word} güzel", "tr")[0][0] != ""


@pytest.mark.parametrize(
    "word",
    ["ekmek", "ekmeğim", "parmak", "basamak", "yardım", "kadınlar", "eğitim", "tasarımı", "durumu", "gelecek",
     "sistemi", "altın"],
)
def test_nouns_that_end_like_verbs_stay(word):
    assert _kept(word)


@pytest.mark.parametrize("word", ["gitmek", "yaptım", "yaparım", "gidiyorum", "okumak", "yapılır"])
def test_verbs_are_still_left_out(word):
    assert not _kept(word)


def test_softened_endings_and_with_endings_are_one_group():
    assert tr_stem("kitap") == tr_stem("kitabı") == tr_stem("kitaplarla")
    assert tr_stem("ağaç") == tr_stem("ağacı")
    assert tr_stem("ekmek") == tr_stem("ekmeği") == tr_stem("ekmeğiyle")
    assert tr_stem("kalem") == tr_stem("kalemle")


@pytest.mark.parametrize("word", ["gelmezse", "okumazsa", "okursa", "yazarsa", "çalışırsa", "geliyorsa"])
def test_conditionals_are_verbs(word):
    assert not _kept(word)


@pytest.mark.parametrize("word", ["borsa", "Bursa", "parsel"])
def test_nouns_ending_in_rsa_stay(word):
    assert _kept(word)


@pytest.mark.parametrize(("word", "kept"), [("altıda", False), ("ikiyi", False), ("üçünde", False),
                                             ("altın", True), ("beşik", True), ("onur", True), ("yüzük", True)])
def test_numbers_with_endings_are_skipped(word, kept):
    assert _kept(word) == kept


def test_a_librarian_text_keeps_its_nouns():
    text = (
        "Kütüphanede çocuklara kitap okurum. Kitabı seçen çocuk okursa ödül alır. "
        "Kitaplarla dolu raflar eğitim için önemlidir. Eğitimi seven aileler gelirse sevinirim. "
        "Yardım isteyen herkese kitabını bulurum. Yardımı hiç esirgemem."
    )
    terms = {t["term"]: t["count"] for t in key_terms(text)}
    assert terms.get("kitap", 0) + terms.get("kitabı", 0) + terms.get("kitabını", 0) + terms.get("kitaplarla", 0) >= 4
    assert any(t.startswith("eğitim") for t in terms) and any(t.startswith("yardım") for t in terms)
    assert not set(terms) & {"okursa", "gelirse", "okurum", "bulurum"}

