"""1.6.0: one evidence check for explain, ask, chat and simulate that compares stances, not only words."""

import json

import pytest

import who.engine.ensemble_simulator as ensemble_mod
import who.engine.oracle as oracle_mod
import who.engine.twin_chat as chat_mod
from who.config import settings
from who.engine.claim_verifier import decompose, same_word, stance_contradiction, verify_claim
from who.engine.ensemble_simulator import EnsembleSimulator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.twin_chat import TwinChat

TRUST = (
    "Strategic trust is never granted on rhetoric or goodwill; I require empirical verification, transparent audit "
    "checkpoints, and symmetric commitments before endorsing any institutional or technical proposal."
)
CONTRACTS = (
    "I reject unilateral contract revisions without reciprocal safeguards; any modification to shared governance "
    "terms requires symmetric accountability, verifiable telemetry, and preserved exit rights. Under pressure, "
    "emotional volatility produces suboptimal concessions, whereas stoic composure preserves strategic autonomy."
)
INCENTIVES = (
    "Systems must align incentives so that strategies converge toward verifiable cooperation rather than opaque "
    "rent-seeking. A system that relies on benevolent actors will inevitably fail at equilibrium."
)
EN = [TRUST, CONTRACTS, INCENTIVES]
TR = [
    "Hiçbir sözleşmeyi bağımsız denetim olmadan kabul etmem. Şeffaf raporlama isterim.",
    "Tek taraflı değişiklikleri reddederim.",
]


@pytest.mark.parametrize(
    "claim, status",
    [
        ("Requires empirical verification", "SUPPORTED"),
        ("Rejects empirical verification", "CONTRADICTED"),
        ("Does not require empirical verification", "CONTRADICTED"),
        ("Ignores audit checkpoints", "CONTRADICTED"),
        ("Trusts rhetoric and goodwill", "CONTRADICTED"),
        ("Rejects unilateral contract revisions", "SUPPORTED"),
        ("Accepts unilateral contract revisions without reciprocal safeguards", "CONTRADICTED"),
        # "reject revisions without safeguards" says nothing against safeguards.
        ("Rejects reciprocal safeguards", "UNSUPPORTED"),
        ("Partners require empirical verification", "PARTIALLY_SUPPORTED"),
        ("Values stoic composure", "SUPPORTED"),
        ("Prefers emotional volatility", "UNSUPPORTED"),
        ("Relies on benevolent actors", "UNSUPPORTED"),
        ("Supports opaque rent-seeking", "CONTRADICTED"),
        ("Likes jazz music", "UNSUPPORTED"),
    ],
)
def test_english_claims(claim, status):
    assert verify_claim(claim, EN)["status"] == status


@pytest.mark.parametrize(
    "claim, status",
    [
        ("Şeffaf raporlama ister", "SUPPORTED"),
        ("Şeffaf raporlama istemez", "CONTRADICTED"),
        ("Şeffaf raporlamaya karşı çıkar", "CONTRADICTED"),
        ("Tek taraflı sözleşme değişikliğini reddeder", "SUPPORTED"),
        ("Tek taraflı değişikliği kabul eder", "CONTRADICTED"),
        ("Tek taraflı değişiklikleri kabul etmez", "SUPPORTED"),
        ("Sözleşmelerde bağımsız denetimi şart koşar", "SUPPORTED"),
        ("Futbolu sever", "UNSUPPORTED"),
        ("Güvenliği önemser", "UNSUPPORTED"),
    ],
)
def test_turkish_claims_with_suffixes(claim, status):
    assert verify_claim(claim, TR)["status"] == status


def test_claims_in_another_language_are_not_called_unsupported():
    assert verify_claim("Tek taraflı değişiklikleri reddeder", EN)["status"] == "LANGUAGE_MISMATCH"


def test_same_word():
    assert same_word("denetim", "denetimleri")
    assert same_word("değişiklikleri", "değişikliğini")
    assert not same_word("güvence", "güvenlik")
    assert not same_word("audit", "auto")
    assert not same_word("prior", "prioritize")


def test_decompose_splits_only_complete_stances():
    assert decompose("Requires audits and accepts late reports") == ["Requires audits", "accepts late reports"]
    assert decompose("Requires audits and reports") == ["Requires audits and reports"]


@pytest.mark.parametrize(
    "text",
    [
        "Target X does not grant strategic trust based on rhetoric or goodwill.",
        "The data indicates that theoretical assertions lacking empirical grounding are rejected until quantified.",
        "Unilateral contract revisions are rejected unless there are reciprocal safeguards.",
        "This proposal includes symmetric accountability and exit rights, so I accept it.",
        "I refuse this proposal because it lacks verification.",
        "I avoid speculation and require evidence.",
    ],
)
def test_faithful_paraphrases_raise_no_contradiction(text):
    sentences = [s for p in EN for s in p.replace(";", ".").split(". ")]
    for part in decompose(text):
        assert stance_contradiction(part, sentences, ["target", "x"]) is None


@pytest.fixture
def doctrine():
    dirs = settings.get_target_dirs("StanceUser")
    (dirs.raw_data_dir / "doctrine.md").write_text(
        "---\nauthorship_mode: self\n---\n\n" + "\n\n".join(EN) + "\n", encoding="utf-8"
    )
    return dirs


def test_explain_reversed_predicate_is_contradicted(doctrine):
    engine = ExplainabilityEngine("StanceUser", doctrine)
    assert engine.explain_claim("Rejects empirical verification")["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"
    other = engine.explain_claim("Partners require empirical verification")
    assert other["evidence_alignment_status"] == "PARTIALLY_SUPPORTED"
    assert other["unverified_details"] == ["partner"]


def test_explain_lists_only_passages_that_support_the_claim():
    """The README example: "priors" is not evidence for "prioritizes"."""
    dirs = settings.get_target_dirs("ReadmeUser")
    (dirs.raw_data_dir / "a.md").write_text(
        "---\nauthorship_mode: self\n---\n\n" + TRUST + "\n\nUncertainty is not an excuse for speculation; "
        "it is an obligation to apply Bayesian updating to our priors.\n",
        encoding="utf-8",
    )
    res = ExplainabilityEngine("ReadmeUser", dirs).explain_claim("Prioritizes empirical verification")
    assert res["evidence_alignment_status"] == "SUPPORTED"
    assert len(res["primary_quotes"]) == 1


def test_explain_reports_each_atomic_claim(doctrine):
    res = ExplainabilityEngine("StanceUser", doctrine).explain_claim(
        "Requires empirical verification and accepts unilateral contract revisions"
    )
    assert res["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"
    assert [c["status"] for c in res["atomic_claims"]] == ["SUPPORTED", "CONTRADICTED_BY_CORPUS"]


def test_ask_flags_an_answer_that_reverses_its_cited_passage(doctrine, monkeypatch):
    question = "What do they think about empirical verification?"
    monkeypatch.setattr(oracle_mod, "call_llm", lambda *a, **k: "StanceUser rejects empirical verification [P1].")
    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)  # 1.7.0: answers need a provider
    res = Oracle("StanceUser", doctrine).ask(question)
    assert res["evidence_status"] == "ANSWER_CONTRADICTS_EVIDENCE"
    assert res["confidence_score"] <= 0.10
    assert "empirical verification" in res["contradictions"][0]["passage"]

    monkeypatch.setattr(oracle_mod, "call_llm", lambda *a, **k: "StanceUser requires empirical verification [P1].")

    monkeypatch.setattr(oracle_mod, "provider_missing", lambda: False)  # 1.7.0: answers need a provider
    res = Oracle("StanceUser", doctrine).ask(question)
    assert res["evidence_status"] == "EVIDENCE_MATCHED"
    assert res["claim_checks"]["counts"] == {"SUPPORTED": 1}


def test_chat_blocks_a_reversed_stance(doctrine, monkeypatch):
    monkeypatch.setattr(chat_mod, "call_llm", lambda *a, **k: "I avoid empirical verification and audit checkpoints.")
    chat = TwinChat("StanceUser", doctrine)
    out = chat.respond("What is your view on empirical verification?")
    assert "I avoid" not in out


def test_simulate_does_not_count_a_reaction_that_reverses_the_evidence(doctrine, monkeypatch):
    reply = {"reaction": "I accept unilateral contract revisions.", "stance": "ACCEPT", "reasoning": "r"}

    def fake(prompt, **k):
        refs = [r for r in ("Q1", "Q2", "Q3") if f"[{r}]" in prompt and "unilateral" in prompt.split(f"[{r}]")[1].split("[Q")[0]]
        return json.dumps({**reply, "cited": refs or ["Q1"]})

    monkeypatch.setattr(ensemble_mod, "call_llm", fake)
    sim = EnsembleSimulator("StanceUser", doctrine)
    passages = [{"ref": "Q1", "text": CONTRACTS}]
    res = sim._run_sample("A partner changes the contract alone.", passages)
    assert res["stance"] == "INVALID_SAMPLE"
    assert res["rejection_reason"] == "reaction_contradicts_evidence"

    reply["reaction"], reply["stance"] = "I reject unilateral contract revisions.", "WALK_AWAY"
    assert sim._run_sample("A partner changes the contract alone.", passages)["stance"] == "WALK_AWAY"
