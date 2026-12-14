"""1.5.4: invented biographical facts (family, birth year, name) must not pass the chat gate."""

import shutil
from pathlib import Path

import pytest

import who.engine.twin_chat as tc_mod
from who.config import settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.twin_chat import TwinChat

DEMO_SRC = Path(__file__).resolve().parent.parent / "profiles" / "target_x"

INVENTED = [
    "Merhaba, benim iki kızım var.",
    "Selam, 1994 yılında doğdum.",
    "Benim adım Zümrüt.",
    "I have two daughters.",
    "My wife works at a bank.",
]


@pytest.fixture
def target_x():
    if not DEMO_SRC.exists():
        pytest.skip("bundled Target X demo profile not present")
    shutil.copytree(DEMO_SRC, Path(settings.profiles_dir) / "target_x")
    return settings.get_target_dirs("Target X", create=False)


@pytest.mark.parametrize("reply", INVENTED)
def test_invented_biography_is_flagged(target_x, reply):
    res = ProfileEvaluator("Target X", target_x).verify_stylometric_and_epistemic_fidelity(reply)
    assert res["epistemic_claim_support"]["unverified_personal_claims"], reply


def test_figurative_adim_is_not_a_name_claim(target_x):
    res = ProfileEvaluator("Target X", target_x).verify_stylometric_and_epistemic_fidelity(
        "Bir adım geri çekilip denetim kanıtına bakalım."
    )
    assert res["epistemic_claim_support"]["unverified_personal_claims"] == []


@pytest.mark.parametrize("reply", INVENTED[:3])
def test_social_turn_does_not_commit_invented_biography(target_x, monkeypatch, reply):
    monkeypatch.setattr(tc_mod, "call_llm", lambda *a, **k: reply)
    chat = TwinChat("Target X", target_x)
    chat.respond("Selam nasılsın?")
    assert all(reply not in h["content"] for h in chat.history)
