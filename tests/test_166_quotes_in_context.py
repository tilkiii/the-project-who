"""1.6.6: the meaning check may cite several passages, confirms each quote in its passage, and a failed claim
embedding is reported instead of silently searching by words."""

import json
from types import SimpleNamespace

import pytest

import who.engine.meaning_check as meaning
import who.vault.vector_embedder as vector
from who.config import settings
from who.engine.explainability_engine import ExplainabilityEngine

PUZZLE = "My aunt sends me crosswords every month. I never finish one."
OVENS = "The ovens are lit at midnight, when the street is quiet."
LEFTOVERS = "Whatever is left at noon goes to the shelter next door."
OTHER = "The shop window is cleaned on Mondays."


@pytest.fixture
def judge(monkeypatch):
    prompts, replies = [], []

    def fake_llm(prompt, **kwargs):
        prompts.append(prompt)
        reply = replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr(meaning, "settings", SimpleNamespace(active_provider="fake"))
    monkeypatch.setattr(meaning, "call_llm", fake_llm)
    return prompts, replies


def test_the_second_question_sees_the_quote_in_its_passage(judge):
    prompts, replies = judge
    replies += [{"verdict": "supports", "quotes": ["I never finish one."]}, {"verdict": "true"}]
    res = meaning.judge_claim("Leaves crosswords unfinished", [OTHER, PUZZLE])
    assert res["verdict"] == "supports" and res["index"] == 1
    assert PUZZLE in prompts[1] and OTHER not in prompts[1]


def test_two_passages_together(judge):
    prompts, replies = judge
    replies += [{"verdict": "supports", "quotes": [OVENS, LEFTOVERS]}, {"verdict": "true"}]
    res = meaning.judge_claim("Bakes at night and gives the leftovers away", [OVENS, OTHER, LEFTOVERS])
    assert res["indices"] == [0, 2] and res["quote"] == f"{OVENS} / {LEFTOVERS}"
    assert OVENS in prompts[1] and LEFTOVERS in prompts[1] and OTHER not in prompts[1]


@pytest.mark.parametrize(
    "found",
    [
        {"verdict": "supports", "quotes": [OVENS, "Leftovers are sold at half price."]},  # one is invented
        {"verdict": "supports", "quotes": []},
        {"verdict": "supports", "quotes": "not a list"},
    ],
)
def test_every_quote_must_be_real(judge, found):
    judge[1].append(found)
    assert meaning.judge_claim("Bakes at night and gives the leftovers away", [OVENS, LEFTOVERS]) is None


def test_the_old_single_quote_answer_still_works(judge):
    judge[1].extend([{"verdict": "supports", "passage": 1, "quote": OVENS}, {"verdict": "true"}])
    assert meaning.judge_claim("Bakes during the night", [OVENS])["quote"] == OVENS


def test_a_contradiction_rests_on_one_quote(judge):
    judge[1].extend([{"verdict": "contradicts", "quotes": [LEFTOVERS, OVENS]}, {"verdict": "false"}])
    res = meaning.judge_claim("Throws the leftovers away", [OVENS, LEFTOVERS])
    assert res["quote"] == LEFTOVERS and "indices" not in res


def test_at_most_three_quotes(judge):
    passages = [f"Sentence number {n} about the ovens." for n in range(5)]
    prompts, replies = judge
    replies += [{"verdict": "supports", "quotes": passages}, {"verdict": "true"}]
    res = meaning.judge_claim("Says five things about the ovens", passages)
    assert res["indices"] == [0, 1, 2] and passages[3] not in prompts[1]


def test_a_failed_claim_embedding_is_reported(monkeypatch):
    dirs = settings.get_target_dirs("SearchUser")
    (dirs.raw_data_dir / "a.md").write_text(f"---\nauthorship_mode: self\n---\n\n{OVENS}\n", encoding="utf-8")
    engine = ExplainabilityEngine("SearchUser", dirs)
    assert engine.explain_claim("Bakes during the night")["passage_search"] == "words"

    def no_embedding(query, top_k=4):
        engine.vector_store.last_query_embedding_failed = True
        return []

    monkeypatch.setattr(engine.vector_store, "search_similar", no_embedding)
    assert engine.explain_claim("Bakes during the night")["passage_search"] == "words (embedding failed)"


def test_the_search_notes_a_failed_question_embedding(monkeypatch):
    store = vector.VectorEmbedder("NoteUser", chroma_dir=settings.get_target_dirs("NoteUser").chroma_dir)
    monkeypatch.setattr(vector, "active_embedding_model", lambda: "gemini-embedding-001")
    monkeypatch.setattr(store, "_get_query_embedding_and_space", lambda q: ([0.1] * 8, {"embedding_model": vector.HASH_MODEL}))
    store.search_similar("anything")
    assert store.last_query_embedding_failed is True
    monkeypatch.setattr(store, "_get_query_embedding_and_space", lambda q: ([0.1] * 8, {"embedding_model": "gemini-embedding-001"}))
    store.search_similar("anything")
    assert store.last_query_embedding_failed is False


def test_parts_keep_every_passage_and_show_a_shared_quote_once(monkeypatch):
    monkeypatch.setattr(meaning, "claim_parts", lambda claim: ["first part", "second part"])
    shared = {"verdict": "supports", "index": 0, "quote": OVENS, "details": []}
    monkeypatch.setattr(meaning, "judge_claim", lambda part, passages, ignore=(): shared)
    assert meaning.judge_parts("first and second part", [OVENS])["quote"] == OVENS

    two = {"verdict": "supports", "index": 0, "indices": [0, 2], "quote": f"{OVENS} / {LEFTOVERS}", "details": []}
    answers = {"first part": two, "second part": {"verdict": "supports", "index": 1, "quote": OTHER, "details": []}}
    monkeypatch.setattr(meaning, "judge_claim", lambda part, passages, ignore=(): answers[part])
    assert meaning.judge_parts("first and second part", [OVENS, OTHER, LEFTOVERS])["indices"] == [0, 1, 2]
