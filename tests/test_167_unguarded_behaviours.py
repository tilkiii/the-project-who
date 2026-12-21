"""1.6.7: behaviours that no test guarded: a deliberate mistake in the code went unnoticed."""

import pytest

from who.engine.claim_verifier import missing_predicate
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.stance import analyze_stance
from who.utils.provenance import segment_passages_with_provenance


@pytest.mark.parametrize(
    ("statuses", "combined", "details"),
    [
        (("SUPPORTED", "UNSUPPORTED"), "PARTIALLY_SUPPORTED", ["rejects unilateral revisions"]),
        (("TOPICAL_OVERLAP_ONLY", "UNSUPPORTED"), "TOPICAL_OVERLAP_ONLY", []),
        (("UNSUPPORTED", "UNSUPPORTED"), "UNSUPPORTED", []),
        (("SUPPORTED", "CONTRADICTED_BY_CORPUS"), "CONTRADICTED_BY_CORPUS", []),
        (("SUPPORTED", "SUPPORTED"), "SUPPORTED", []),
    ],
)
def test_the_parts_of_a_claim_are_combined(monkeypatch, statuses, combined, details):
    left = list(statuses)

    def assess(self, claim, *a, **k):
        return {"status": left.pop(0), "aligned_quotes_count": 0, "contradicting_quotes_count": 0, "relevant_quote_indices": []}

    monkeypatch.setattr(ExplainabilityEngine, "_assess_evidence_alignment", assess)
    engine = ExplainabilityEngine.__new__(ExplainabilityEngine)
    result = engine._assess_claims("Requires audits and rejects unilateral revisions", [], {})
    assert not left
    assert (result["status"], result["unverified_details"]) == (combined, details)


@pytest.mark.parametrize("language", ["tr", None])
def test_a_turkish_verb_needs_evidence(language):
    assert missing_predicate("Eski dergileri satar", ["Eski dergileri saklarım."], language) == "satar"
    assert missing_predicate("Eski dergileri satar", ["Eski dergileri satarım."], language) is None


def test_a_turkish_light_verb_says_nothing_by_itself():
    assert missing_predicate("Komşularına yardım eder", ["Komşularıma yardımım dokunur."], "tr") is None


def test_never_is_not_a_topic():
    assert "zaman" not in analyze_stance("Hiçbir zaman borç almam").content


def _speakers(text, authorship):
    passages = segment_passages_with_provenance(text, target_name="Selin Uysal", authorship=authorship)
    return {p["text"]: p["speaker"] for p in passages}


def test_the_second_paragraph_of_a_question_is_still_the_question():
    who = _speakers("Interviewer: Why rye?\n\nI prefer wheat.\n\nSelin Uysal: It keeps longer.", "interview")
    assert who["I prefer wheat."] == "INTERLOCUTOR_CONTEXT"
    assert who["It keeps longer."] == "TARGET_PRIMARY"


def test_unlabelled_text_of_unknown_authorship_belongs_to_nobody():
    assert "TARGET_PRIMARY" not in _speakers("I bake rye bread.\n\nI never use tins.", "unknown").values()
