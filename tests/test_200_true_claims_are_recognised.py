"""2.0: true claims that the meaning check was too shy to confirm, and the false ones that must stay out."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from who.config import settings
from who.engine import meaning_check as meaning
from who.engine.explainability_engine import ExplainabilityEngine

KILN = "I fired my first kiln the winter my brother moved out."
SCHOOL = "These days I show the village school how to glaze."
TEXTS = [KILN, SCHOOL]


@pytest.fixture
def provider(monkeypatch):
    """Answers each kind of question with a function and keeps the prompts."""
    asked = {"find": [], "confirm": [], "doubt": []}
    answers = {"confirm": lambda p: {"verdict": "true"}}

    def call(prompt, system_prompt="", **kwargs):
        kind = {meaning._FIND_PROMPT: "find", meaning._CONFIRM_PROMPT: "confirm", meaning._DOUBT_PROMPT: "doubt"}[system_prompt]
        asked[kind].append(prompt)
        reply = answers[kind](prompt)
        return reply if isinstance(reply, str) else json.dumps(reply)

    monkeypatch.setattr(meaning, "settings", SimpleNamespace(active_provider="fake"))
    monkeypatch.setattr(meaning, "call_llm", call)
    return asked, answers


CLAIM = "Marlow fired a kiln in winter before teaching at the school"
BOTH = {"verdict": "supports", "quotes": [KILN, SCHOOL]}


def _judge(claim=CLAIM):
    return meaning.judge_claim(claim, TEXTS, ["marlow"], "Marlow")


def test_both_questions_say_who_the_i_of_the_texts_is(provider):
    asked, answers = provider
    answers["find"] = lambda p: BOTH
    result = _judge()
    assert result["verdict"] == "supports" and result["indices"] == [0, 1] and result["details"] == []
    assert len(asked["find"]) == len(asked["confirm"]) == 1
    for prompt in (asked["find"][0], asked["confirm"][0]):
        assert 'The claim is about Marlow, who wrote these texts and is the "I" in them.' in prompt
        assert f"CLAIM: {CLAIM}" in prompt


@pytest.mark.parametrize("last", ["false", "no json"])
def test_two_quotes_still_need_the_second_yes(provider, last):
    _, answers = provider
    answers.update(find=lambda p: BOTH, confirm=lambda p: {"verdict": last})
    assert _judge() is None


@pytest.mark.parametrize(("answer", "shown"), [("settled", True), ("open", False), ("no json", False)])
def test_a_doubt_is_checked_against_all_passages(provider, answer, shown):
    asked, answers = provider
    answers.update(
        find=lambda p: {"verdict": "supports", "quotes": [KILN]},
        confirm=lambda p: {"difference": "Who moved out is not told.", "verdict": "unclear"},
        doubt=lambda p: {"reason": "", "verdict": answer},
    )
    assert (_judge() is not None) == shown
    assert len(asked["doubt"]) == 1
    assert "DOUBT: Who moved out is not told." in asked["doubt"][0] and SCHOOL in asked["doubt"][0]


def test_without_a_doubt_there_is_no_third_question(provider):
    asked, answers = provider
    answers["find"] = lambda p: {"verdict": "none"}
    assert _judge() == {"verdict": "none"}
    answers.update(find=lambda p: {"verdict": "partly", "quotes": [KILN], "missing": "teaches"}, confirm=lambda p: {"verdict": "unclear"})
    assert _judge()["details"] == ["teaches"]
    answers.update(find=lambda p: {"verdict": "contradicts", "quotes": [KILN]}, confirm=lambda p: {"verdict": "unclear"})
    assert _judge() is None
    assert not asked["doubt"]


def test_words_that_look_like_the_opposite_are_a_doubt(provider):
    asked, answers = provider
    quote = "I reject unilateral contract revisions without reciprocal safeguards."
    answers.update(find=lambda p: {"verdict": "supports", "quotes": [quote]}, doubt=lambda p: {"verdict": "open"})
    assert meaning.judge_claim("Accepts unilateral contract revisions", [quote]) is None
    assert "seems to say the opposite" in asked["doubt"][0]


def test_a_limit_or_number_that_both_answers_overlook(provider):
    provider[1]["find"] = lambda p: BOTH
    assert _judge("Marlow fired only 7 kilns before teaching at the school")["details"] == ["only", "7"]


def test_a_name_may_stand_next_to_the_sentence():
    letter = "Dear Ottoline,\nI still owe you a jar of quinces."
    assert meaning.missing_details("Owes Ottoline quinces", "I still owe you a jar of quinces.") == ["Ottoline"]
    assert meaning.missing_details("Owes Ottoline quinces", "I still owe you a jar of quinces.", (), letter) == []
    # Numbers and "only" belong to the statement itself.
    near = "I own 9 boats. I only fish here."
    assert meaning.missing_details("Has only 9 nets", "I mend my nets at night.", (), near) == ["only", "9"]


@pytest.mark.parametrize(
    ("claim", "quote", "missing"),
    [
        ("42 yıl balık tuttu", "Kırk iki yıl balık tuttum.", []),
        ("Has 32 boats", "Thirty-two boats carry my paint.", []),
        ("3 kedisi var", "ÜÇ kedim var.", []),
        ("2 yıl balık tuttu", "Kırk iki yıl balık tuttum.", ["2"]),
        ("40 yıl balık tuttu", "Kırk iki yıl balık tuttum.", ["40"]),
        ("Has 30 boats", "Thirty-two boats carry my paint.", ["30"]),
    ],
)
def test_numbers_written_as_words(claim, quote, missing):
    assert meaning.missing_details(claim, quote) == missing


def test_the_engine_sends_the_name_and_the_nearby_text(provider, monkeypatch):
    asked, answers = provider
    owe = "I still owe you a jar of quinces from my own tree."
    dirs = settings.get_target_dirs("Marlow Penn")
    dirs.raw_data_dir.mkdir(parents=True, exist_ok=True)
    text = f"---\nauthorship_mode: self\n---\n\nDear Ottoline,\n\nThe roof is dry again.\n\n{owe}\n\nThe cat sends her regards.\n\nMarlow\n"
    (dirs.raw_data_dir / "letter.md").write_text(text, encoding="utf-8")
    engine = ExplainabilityEngine("Marlow Penn", dirs)
    monkeypatch.setattr(engine, "_passages_may_be_sent", lambda: True)
    answers.update(find=lambda p: {"verdict": "supports", "quotes": [owe]}, confirm=lambda p: {"verdict": "true"})
    result = engine.explain_claim("Marlow Penn owes Ottoline a jar of quinces")
    assert result["evidence_alignment_status"] == "SUPPORTED"
    prompt = asked["confirm"][-1]
    assert "The claim is about Marlow Penn" in prompt
    context = prompt.split("CONTEXT:\n")[1].split("\nCLAIM:")[0]
    assert context.split("\n") == ["Dear Ottoline,", "The roof is dry again.", owe, "The cat sends her regards.", "Marlow"]
    # The passages shown to the user stay as they are in the text.
    assert result["primary_quotes"] == [owe]

    # Of a long document only the nearby text goes along, with its first and last line.
    fill = [f"Page {n} of my logbook is about the weather and the tide. " * 5 for n in range(30)]
    long_text = "\n\n".join(["---\nauthorship_mode: self\n---", "Dear Ottoline,", *fill[:15], owe, *fill[15:], "Your cousin Marlow"])
    (dirs.raw_data_dir / "letter.md").write_text(long_text, encoding="utf-8")
    around = engine._surroundings([(owe, "letter.md"), ("Not in this file.", "gone.md")])
    lines = around[0].split("\n")
    assert [lines[0], lines[2], lines[4]] == ["Dear Ottoline,", owe, "Your cousin Marlow"]
    assert lines[1].startswith("Page 14") and lines[3].startswith("Page 15") and len(lines) == 5
    assert around[1] == "Not in this file."
