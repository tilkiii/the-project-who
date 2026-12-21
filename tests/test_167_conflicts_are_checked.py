"""1.6.7: a conflict that only the words show is checked by meaning before a shown claim is called contested."""

import json
from types import SimpleNamespace

import pytest

import who.engine.meaning_check as meaning
from who.config import settings
from who.engine.explainability_engine import ExplainabilityEngine

DRINKS = "I never drink coffee at breakfast. Tea is what I drink."
PIANO = "The piano is tuned in May and in November."
CLAIM = "Drinks tea instead of coffee at breakfast"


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


@pytest.fixture
def engine(monkeypatch):
    dirs = settings.get_target_dirs("ConflictCheckUser")
    (dirs.raw_data_dir / "a.md").write_text(f"---\nauthorship_mode: self\n---\n\n{DRINKS}\n\n{PIANO}\n", encoding="utf-8")
    eng = ExplainabilityEngine("ConflictCheckUser", dirs)
    hits = [{"text": t, "metadata": {"source_id": "a.md"}, "similarity_score": 0.7} for t in (DRINKS, PIANO)]
    monkeypatch.setattr(eng.vector_store, "search_similar", lambda *a, **k: hits)
    monkeypatch.setattr(eng, "_passages_may_be_sent", lambda: True)
    return eng


def _words_say(engine, monkeypatch, status, sentences):
    result = {
        "status": status,
        "aligned_quotes_count": 1,
        "contradicting_quotes_count": 1,
        "relevant_quote_indices": [0],
        "contradicting_sentences": sentences,
    }
    monkeypatch.setattr(engine, "_assess_claims", lambda *a, **k: dict(result))


SHOWN = [{"verdict": "supports", "quotes": [DRINKS]}, {"verdict": "true"}]


@pytest.mark.parametrize("words", ["CONTESTED", "CONTRADICTED_BY_CORPUS"])
@pytest.mark.parametrize(
    ("answer", "status"),
    [
        ({"verdict": "true"}, "SUPPORTED"),
        ({"verdict": "unclear"}, "SUPPORTED"),
        ({"verdict": "false"}, "CONTESTED"),  # a real conflict stays visible
        ("no json", "CONTESTED"),  # no answer: the conflict stands
    ],
)
def test_a_shown_claim_is_contested_only_by_a_real_conflict(engine, judge, monkeypatch, words, answer, status):
    _words_say(engine, monkeypatch, words, [(0, "I never drink coffee at breakfast.")])
    judge[1].extend([*SHOWN, answer])
    assert engine.explain_claim(CLAIM)["evidence_alignment_status"] == status
    assert not judge[1]
    assert "STATEMENT: I never drink coffee at breakfast." in judge[0][-1] and DRINKS in judge[0][-1]


@pytest.mark.parametrize(
    "replies",
    [
        [{"verdict": "none"}],
        ["no json"],
        [{"verdict": "contradicts", "quotes": [DRINKS]}, {"verdict": "false"}],
    ],
)
def test_mixed_words_stay_contested_when_the_claim_is_not_shown(engine, judge, monkeypatch, replies):
    _words_say(engine, monkeypatch, "CONTESTED", [(0, "I never drink coffee at breakfast.")])
    judge[1].extend(replies)
    assert engine.explain_claim(CLAIM)["evidence_alignment_status"] == "CONTESTED"
    assert not judge[1]


def test_the_words_alone_see_a_conflict_that_is_none(engine, judge):
    judge[1].extend([*SHOWN, {"verdict": "unclear"}])
    assert engine._assess_claims(CLAIM, [DRINKS], {})["contradicting_sentences"]
    assert engine.explain_claim(CLAIM)["evidence_alignment_status"] == "SUPPORTED"


def test_the_conflicting_sentences_are_collected(engine):
    res = engine._assess_claims("Drinks coffee at breakfast", [PIANO, DRINKS], {})
    assert res["status"] == "CONTRADICTED_BY_CORPUS"
    assert res["contradicting_sentences"] == [(1, "I never drink coffee at breakfast.")]
    both = engine._combine_wordings(res, res)
    assert both["contradicting_sentences"] == res["contradicting_sentences"]


def test_too_many_or_unknown_conflicts_stand_without_a_question(judge):
    assert meaning.conflict_is_real(CLAIM, []) is True
    assert meaning.conflict_is_real(CLAIM, [(DRINKS, DRINKS)] * 4) is True
    assert judge[0] == []


def test_one_real_conflict_is_enough(judge):
    judge[1].extend([{"verdict": "unclear"}, {"verdict": "false"}])
    assert meaning.conflict_is_real(CLAIM, [(PIANO, PIANO), (DRINKS, DRINKS)]) is True


@pytest.mark.parametrize(
    ("claim", "parts"),
    [
        ("Tunes the piano twice a year, and she doesn't lend it", ["Tunes the piano twice a year", "doesn't lend it"]),
        ("Reads poems, but he has no bookshelf", ["Reads poems", "has no bookshelf"]),
        ("Her sister and she run a bakery", ["Her sister and she run a bakery"]),
    ],
)
def test_a_new_clause_with_a_pronoun_is_its_own_part(claim, parts):
    assert meaning.claim_parts(claim) == parts


@pytest.mark.parametrize(
    ("claim", "quote", "shown"),
    [
        ("Drinks tea instead of coffee at breakfast", "I never drink coffee at breakfast.", True),
        ("Kahvaltıda kahve yerine çay içer", "Kahvaltıda asla kahve içmem.", True),
        ("Drinks coffee at breakfast", "I never drink coffee at breakfast.", False),
        ("Kahvaltıda kahve içer", "Kahvaltıda asla kahve içmem.", False),
    ],
)
def test_the_word_veto_is_only_lifted_for_a_contrast(judge, claim, quote, shown):
    judge[1].extend([{"verdict": "supports", "quotes": [quote]}, {"verdict": "true"}])
    res = meaning.judge_claim(claim, [quote])
    assert (res is not None) == shown


@pytest.mark.parametrize(
    ("claim", "contrast"),
    [
        ("Prefers walking rather than driving", True),
        ("Sabahları kahve değil çay içer", True),
        ("Repairs clocks, not watches", True),
        ("Aceleci biri değil", False),
        ("Does not lend books", False),
        ("Never sells a clock", False),
    ],
)
def test_what_counts_as_a_contrast(claim, contrast):
    assert bool(meaning._CONTRAST_RE.search(claim)) == contrast
