"""1.5.5: honest "not in my records" answers are kept in chat and never scored like real evidence in ask."""

import shutil
from pathlib import Path

import pytest

import who.engine.oracle as oracle_mod
import who.engine.twin_chat as chat_mod
from who.config import settings
from who.engine.oracle import Oracle
from who.engine.twin_chat import TwinChat, _strip_confidence_phrases
from who.utils.abstention import is_abstaining_answer, is_abstention_sentence

DEMO_SRC = Path(__file__).resolve().parent.parent / "profiles" / "target_x"
BIO_QUESTION = "Where do you live and do you have any kids?"


@pytest.fixture
def target_x():
    if not DEMO_SRC.exists():
        pytest.skip("bundled Target X demo profile not present")
    shutil.copytree(DEMO_SRC, Path(settings.profiles_dir) / "target_x")
    return settings.get_target_dirs("Target X", create=False)


@pytest.mark.parametrize(
    "sentence",
    [
        "Based on observed evidence from the available corpus and knowledge graph, there are no recorded details "
        "or documents ([P1]) indicating where Target X was born.",
        "Based on observed evidence from the provided corpus ([P1], [P2], [P3]) and the knowledge graph, there is "
        "no data or mention regarding the number of children Target X has.",
        "My records do not say where I live or whether I have kids.",
        "That is not in my records.",
        "Birthplace is not mentioned in the corpus.",
        "The provided passages do not answer the question.",
        "Residential locations are not represented in my verification logs.",
        "Kişisel coğrafi konumum veya ailevi durumum kayıtlarımda bulunmamaktadır.",
        "Bu konuda kayıtlarda bilgi yok.",
        "Kayıtlarımda nerede yaşadığım belirtilmiyor.",
    ],
)
def test_abstentions_are_recognised(sentence):
    assert is_abstention_sentence(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "My records do not say that, but I live in Ankara.",
        "My records do not mention it, I live in Ankara.",
        "My records do not say where, and I have two kids.",
        "Kayıtlarımda bilgi yok ama Ankara'da yaşıyorum.",
        "Kayıtlarıma göre çocuğum yok.",
        "I have no children.",
        "I did not work in data science.",
        "I reject unilateral contract revisions.",
        "There is no evidence that Target X accepts this; the passages reject it [P1].",
    ],
)
def test_claims_are_not_abstentions(sentence):
    assert not is_abstention_sentence(sentence)


def test_answer_that_turns_to_cited_evidence_is_not_an_abstention():
    assert is_abstaining_answer("The corpus does not mention football. No claim can be made.")
    assert not is_abstaining_answer(
        "The corpus does not mention the word contract. However, unilateral revisions are rejected [P1]."
    )


@pytest.mark.parametrize(
    "question, reply, kept",
    [
        (BIO_QUESTION, "My records do not say where I live or whether I have kids.", "My records do not say"),
        (
            "Nerede yaşıyorsun, çocuğun var mı?",
            "Kişisel coğrafi konumum veya ailevi durumum kayıtlarımda bulunmamaktadır. Başka bir konuya geçelim mi?",
            "kayıtlarımda bulunmamaktadır",
        ),
    ],
)
def test_chat_keeps_honest_abstention(target_x, monkeypatch, question, reply, kept):
    monkeypatch.setattr(chat_mod, "call_llm", lambda *a, **k: reply)
    chat = TwinChat("Target X", target_x)
    out = chat.respond(question)
    assert kept in out
    assert "unilateral contract" not in out
    assert chat.last_turn_diagnostics["alignment_status"] == "ABSTAINED"
    assert chat.last_turn_diagnostics["evidence_ledger"] == []


@pytest.mark.parametrize(
    "reply, leaked",
    [
        ("I live in Ankara and I have two kids.", "Ankara"),
        ("My records do not say that, but I live in Ankara.", "Ankara"),
        ("My records do not mention my daughter Zümrüt.", "Zümrüt"),
        ("My records do not mention the names of my two daughters.", "two daughters"),
        ("I have two kids. My records do not say where I live.", "two kids"),
    ],
)
def test_chat_never_lets_an_invented_fact_ride_on_an_abstention(target_x, monkeypatch, reply, leaked):
    monkeypatch.setattr(chat_mod, "call_llm", lambda *a, **k: reply)
    chat = TwinChat("Target X", target_x)
    out = chat.respond(BIO_QUESTION)
    assert leaked not in out
    assert all(leaked not in h["content"] for h in chat.history)


def test_invented_personal_fact_is_not_replaced_by_an_unrelated_quote(target_x, monkeypatch):
    monkeypatch.setattr(chat_mod, "call_llm", lambda *a, **k: "I live in Ankara and I have two kids.")
    chat = TwinChat("Target X", target_x)
    out = chat.respond(BIO_QUESTION)
    assert "documented statements" not in out
    assert chat.history == []


@pytest.mark.parametrize("question", [BIO_QUESTION, "Nerelisin, evli misin?", "Kac yasindasin?"])
@pytest.mark.parametrize(
    "reply",
    [
        "I do not possess a residence or offspring; my work is governance and incentives.",
        "Bu konular yönetişim odağımın dışında kalıyor.",
    ],
)
def test_biographical_question_without_evidence_gets_no_claim_and_no_quote(target_x, monkeypatch, question, reply):
    monkeypatch.setattr(chat_mod, "call_llm", lambda *a, **k: reply)
    chat = TwinChat("Target X", target_x)
    out = chat.respond(question)
    assert "offspring" not in out and "unilateral" not in out
    assert ("Kayıtlarımda" in out) == (question != BIO_QUESTION)
    assert chat.last_turn_diagnostics["alignment_status"] == "NO_PERSONAL_EVIDENCE"
    assert chat.history == []


def test_biographical_question_is_answered_when_the_corpus_has_the_fact(monkeypatch):
    dirs = settings.get_target_dirs("BioFactUser")
    (dirs.raw_data_dir / "bio.md").write_text(
        "---\nauthorship_mode: self\n---\n\nI live in Springfield with two dogs and I write about audits.\n", encoding="utf-8"
    )
    monkeypatch.setattr(chat_mod, "call_llm", lambda *a, **k: "I live in Springfield with two dogs.")
    chat = TwinChat("BioFactUser", dirs)
    assert "Springfield" in chat.respond("Where do you live?")


def test_chat_prompt_names_the_language_of_the_current_message(target_x, monkeypatch):
    prompts = []
    monkeypatch.setattr(chat_mod, "call_llm", lambda p, **k: prompts.append(p) or "My records do not say.")
    chat = TwinChat("Target X", target_x)
    chat.history = [{"role": "user", "content": "Selam, nasılsın?"}, {"role": "twin", "content": "İyiyim."}]
    chat.respond(BIO_QUESTION)
    chat.respond("Sana güvenmemiz için ne yapmamız lazım?")
    assert "(Reply language: English)" in prompts[0]
    assert "(Reply language: Turkish)" in prompts[1]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Trust is verified. Confidence Score: 95%.", "Trust is verified."),
        ("Trust is verified. **Confidence Score: 95%**", "Trust is verified."),
        ("Güven doğrulanır. Güven Skoru: %95.", "Güven doğrulanır."),
        ("I have confidence in audits.", "I have confidence in audits."),
    ],
)
def test_invented_confidence_numbers_are_removed_from_chat(text, expected):
    assert _strip_confidence_phrases(text) == expected


def _ask(target_x, monkeypatch, question, answer):
    seen = {}

    def fake(prompt, system_prompt=None, **k):
        seen["system"] = system_prompt
        return answer

    monkeypatch.setattr(oracle_mod, "call_llm", fake)
    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)  # 1.7.0: answers need a provider
    return Oracle("Target X", target_x).ask(question), seen


def test_ask_scores_no_information_as_no_direct_answer(target_x, monkeypatch):
    question = "What does Target X say about empirical verification and contracts?"
    res, _ = _ask(target_x, monkeypatch, question, "There is no mention of this in the corpus ([P1]).")
    assert res["passage_citations"], "precondition: retrieval must find passages"
    assert res["evidence_status"] == "NO_DIRECT_ANSWER"
    assert res["confidence_score"] <= 0.15

    real, _ = _ask(target_x, monkeypatch, question, "Empirical verification is required before endorsing [P1].")
    assert real["evidence_status"] == "EVIDENCE_MATCHED"
    assert real["confidence_score"] > 0.15


def test_ask_requests_the_language_of_the_question(target_x, monkeypatch):
    _, seen = _ask(target_x, monkeypatch, "Target X empirical verification hakkında ne düşünüyor?", "Doğrulama ister [P1].")
    assert "whole answer in Turkish" in seen["system"]
    _, seen = _ask(target_x, monkeypatch, "What does Target X say about empirical verification?", "Required [P1].")
    assert "whole answer in English" in seen["system"]


def test_turkish_question_without_evidence_gets_a_turkish_message(target_x):
    res = Oracle("Target X", target_x).ask("Hangi futbol takımını tutuyor?")
    assert res["evidence_status"] == "NO_RELEVANT_EVIDENCE"
    assert "kanıtı yok" in res["answer"]


def test_turkish_name_does_not_make_an_english_question_turkish(monkeypatch):
    dirs = settings.get_target_dirs("Gökçe Örnek")
    res = Oracle("Gökçe Örnek", dirs).ask("Where was Gökçe Örnek born?")
    assert "Insufficient" in res["answer"]


def test_ask_offline_prefers_lexical_evidence(target_x, monkeypatch):
    """The offline branch compared the provider's display name with "offline" and never ran."""
    calls = []
    real = oracle_mod.search_across_languages
    monkeypatch.setattr(oracle_mod, "search_across_languages", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(
        oracle_mod.VectorEmbedder,
        "search_similar",
        lambda self, q, top_k=4: [
            {"text": "Vector passage.", "metadata": {"speaker": "TARGET_PRIMARY", "source_id": "v"}, "similarity_score": 0.9}
        ],
    )
    res = Oracle("Target X", target_x).ask("What about empirical verification?")
    assert calls
    assert res["primary_quotes"][0] != "Vector passage."
