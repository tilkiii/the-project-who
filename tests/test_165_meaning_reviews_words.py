"""1.6.5: the meaning check also reviews support by words, judges compound claims part by part, and words no
longer see a conflict in two different denials."""

import json
from types import SimpleNamespace

import pytest

import who.engine.meaning_check as meaning
from who.config import settings
from who.engine.claim_verifier import compare
from who.engine.explainability_engine import ExplainabilityEngine

# ---------------------------------------------------------------- words

TOURS = "Every guide may cancel a tour without explaining it to me."
GUARDS = "Guards patrol the hall, never the reading room."


@pytest.mark.parametrize(
    ("claim", "sentence", "relation"),
    [
        # "explain" / "explaining" and "cancel" / "cancelled" are one word each.
        ("Requires guides to explain a cancelled tour", TOURS, "contradicting"),
        ("Lets guides cancel tours without explaining", TOURS, "aligned"),
        # "-free" and "free of" deny, like "without".
        ("Keeps the reading room guard-free", GUARDS, "topical"),
        ("Keeps the reading room free of guards", GUARDS, "topical"),
        ("Sends guards into the reading room", GUARDS, "contradicting"),
        # Two denials of different things are not a conflict that words can see.
        ("Never sends guards into the hall", GUARDS, "topical"),
        ("Guards never patrol the reading room", GUARDS, "aligned"),
    ],
)
def test_word_forms_and_denials(claim, sentence, relation):
    assert compare(claim, sentence) == relation


# ---------------------------------------------------------------- the meaning check


@pytest.fixture
def judge(monkeypatch):
    """Pretend that a provider answers; `replies` are its answers in order."""
    prompts, replies = [], []

    def fake_llm(prompt, **kwargs):
        prompts.append((prompt, kwargs.get("system_prompt", "")))
        reply = replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr(meaning, "settings", SimpleNamespace(active_provider="fake"))
    monkeypatch.setattr(meaning, "call_llm", fake_llm)
    return prompts, replies


def _found(verdict, quote, passage=1):
    return {"verdict": verdict, "passage": passage, "quote": quote}


FREE_RIDES = "Children under twelve ride the tram for free."
ONE_PRICE = "We were told to charge visitors double, and I said no."


@pytest.mark.parametrize(
    ("claim", "parts"),
    [
        ("Lets children ride free and refuses to charge visitors more", ["Lets children ride free", "refuses to charge visitors more"]),
        ("Films the depot while keeping the platforms camera-free", ["Films the depot", "keeping the platforms camera-free"]),
        ("Runs the tram and the ferry", ["Runs the tram and the ferry"]),
        ("Requires audits and rejects unilateral revisions", ["Requires audits", "rejects unilateral revisions"]),
    ],
)
def test_claim_parts(claim, parts):
    assert meaning.claim_parts(claim) == parts


def test_every_part_needs_its_own_quote(judge):
    _, replies = judge
    claim = "Lets children ride free and refuses to charge visitors more"
    replies += [_found("supports", FREE_RIDES), {"verdict": "true"}, _found("supports", ONE_PRICE, 2), {"verdict": "true"}]
    res = meaning.judge_parts(claim, [FREE_RIDES, ONE_PRICE])
    assert res["verdict"] == "supports" and res["indices"] == [0, 1] and res["details"] == []

    replies += [_found("supports", FREE_RIDES), {"verdict": "true"}, {"verdict": "none"}]
    res = meaning.judge_parts(claim, [FREE_RIDES, ONE_PRICE])
    assert res["verdict"] == "supports" and res["details"] == ["refuses to charge visitors more"]

    replies += [_found("supports", FREE_RIDES), {"verdict": "true"}, _found("contradicts", ONE_PRICE, 2), {"verdict": "false"}]
    assert meaning.judge_parts(claim, [FREE_RIDES, ONE_PRICE])["verdict"] == "contradicts"

    replies += [{"verdict": "none"}, "no json"]
    assert meaning.judge_parts(claim, [FREE_RIDES, ONE_PRICE]) is None


def test_both_questions_say_that_others_are_not_the_person(judge):
    prompts, replies = judge
    replies += [_found("supports", ONE_PRICE), {"verdict": "true"}]
    meaning.judge_claim("Proposed charging visitors double", [ONE_PRICE])
    assert all("others" in system or "other people" in system.lower() for _, system in prompts)


@pytest.fixture
def engine(monkeypatch):
    dirs = settings.get_target_dirs("ReviewUser")
    (dirs.raw_data_dir / "a.md").write_text(f"---\nauthorship_mode: self\n---\n\n{TOURS}\n", encoding="utf-8")
    eng = ExplainabilityEngine("ReviewUser", dirs)
    monkeypatch.setattr(eng, "_passages_may_be_sent", lambda: True)
    return eng


def _words_say(engine, monkeypatch, status):
    result = {"status": status, "aligned_quotes_count": 1, "contradicting_quotes_count": 0, "relevant_quote_indices": [0]}
    monkeypatch.setattr(engine, "_assess_claims", lambda *a, **k: dict(result))


@pytest.mark.parametrize(
    ("replies", "status"),
    [
        ([_found("contradicts", TOURS), {"verdict": "false"}], "CONTESTED"),
        ([_found("supports", TOURS), {"verdict": "true"}], "SUPPORTED"),
        ([{"verdict": "none"}], "PARTIALLY_SUPPORTED"),
        (["no json"], "PARTIALLY_SUPPORTED"),
        ([_found("supports", "A sentence that nobody wrote anywhere.")], "PARTIALLY_SUPPORTED"),
        ([_found("supports", TOURS), {"verdict": "unclear"}], "PARTIALLY_SUPPORTED"),
    ],
)
def test_support_by_words_is_reviewed(engine, judge, monkeypatch, replies, status):
    _words_say(engine, monkeypatch, "SUPPORTED")
    judge[1].extend(replies)
    assert engine.explain_claim("Lets guides cancel tours without a reason")["evidence_alignment_status"] == status
    assert not judge[1]


def test_a_failed_provider_is_reported(engine, judge, monkeypatch):
    _words_say(engine, monkeypatch, "SUPPORTED")

    def broken(*a, **k):
        raise RuntimeError("429 Too Many Requests")

    monkeypatch.setattr(meaning, "call_llm", broken)
    res = engine.explain_claim("Lets guides cancel tours without a reason")
    assert res["evidence_alignment_status"] == "PARTIALLY_SUPPORTED"
    assert res["evidence_check"] == "words (meaning check failed)"

    monkeypatch.setattr(meaning, "call_llm", lambda *a, **k: "No quotes.\n\n(Offline fallback: the configured provider failed: 429.)")
    assert engine.explain_claim("Lets guides cancel tours without a reason")["evidence_check"] == "words (meaning check failed)"

    judge[1].extend(["no json"])
    monkeypatch.setattr(meaning, "call_llm", lambda *a, **k: judge[1].pop(0))
    assert engine.explain_claim("Lets guides cancel tours without a reason")["evidence_check"] == "words"


def test_offline_support_by_words_stays(engine, monkeypatch):
    monkeypatch.setattr(engine, "_passages_may_be_sent", lambda: False)
    monkeypatch.setattr(meaning, "call_llm", lambda *a, **k: pytest.fail("no call when passages may not be sent"))
    _words_say(engine, monkeypatch, "SUPPORTED")
    assert engine.explain_claim("Lets guides cancel tours without a reason")["evidence_alignment_status"] == "SUPPORTED"
