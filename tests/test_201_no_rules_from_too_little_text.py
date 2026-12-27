"""2.0.1: too little text says nothing about a person, so it must not become a rule about them."""

import json

import pytest

from who.agent.sdk import CognitiveTwin
from who.config import settings
from who.engine.twin_chat import TwinChat
from who.learn.autonomous_researcher import AutonomousAcademicResearcher
from who.learn.boundary_synthesizer import BoundarySynthesizer
from who.learn.feature_extractor import FeatureExtractor
from who.learn.skill_synthesizer import SkillSynthesizer

EVERYDAY = (
    "On Monday I painted the garden gate green. The neighbour's cat walked over the wet boards. "
    "On Tuesday I cooked lentil soup and listened to the radio. The train was late in the evening. "
)
OLD_RULES = [
    "Ground all statements in the person's own words.",
    "Main topics in the texts: garden.",
    "[COOPERATIVE_INTEGRITY] Prioritize cooperation grounded in ethical principles.",
    "[STOIC_EQUANIMITY] Maintain complete emotional composure.",
]
PERSON_FINDINGS = {
    "altruistic_cooperative_orientation", "high_ambiguity_exploration_tolerance", "high_stoic_emotional_regulation",
    "epistemic_overconfidence_dogmatism", "opportunity_oriented_risk_tolerance",
}


def _rule_ids(text):
    return [r["rule_id"] for r in BoundarySynthesizer().generate_behavioral_rules(FeatureExtractor().extract_features([text]))]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I painted the gate.",
        EVERYDAY * 4,  # enough words, but none of them says anything about character
        "Please help me carry this box to the car because the rain has started and my brother still has the keys inside.",
    ],
)
def test_too_little_evidence_gives_no_rule(text):
    assert _rule_ids(text) == []


def test_enough_matching_words_still_give_a_rule():
    text = EVERYDAY * 4 + (
        "We work together. I help my friends. Thank you for the honest talk. Let us share the bread. "
        "It is fair to split the cost. I appreciate the empathy. Please agree with us. "
    )
    assert "COOPERATIVE_INTEGRITY" in _rule_ids(text)


def test_research_does_not_report_unmeasured_traits():
    features = FeatureExtractor().extract_features(["Please paint the gate."])
    markers = {a["marker"] for a in AutonomousAcademicResearcher().detect_behavioral_anomalies(features, [])}
    assert not markers & PERSON_FINDINGS


def test_rules_saved_by_an_older_version_are_left_out(tmp_path):
    features = FeatureExtractor(output_dir=tmp_path).extract_features([EVERYDAY * 4])
    (tmp_path / "behavioral_boundaries.json").write_text(
        json.dumps({"boundaries": {}, "operational_rules": [{"rule_id": "STOIC_EQUANIMITY", "directive": "Stay calm."}]}),
        encoding="utf-8",
    )
    skill = SkillSynthesizer(output_dir=tmp_path).synthesize_mapping_skill("Imaginary", features, [], [])
    assert not [r for r in skill["generation_rules"] if r.startswith("[")]


def test_chat_and_sdk_skip_old_invented_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "profiles_dir", tmp_path)
    dirs = settings.get_target_dirs("Imaginary Person", create=True)
    FeatureExtractor(output_dir=dirs.learned_skills_dir).extract_features([EVERYDAY * 4])
    (dirs.learned_skills_dir / "generated_mapping_skill.json").write_text(
        json.dumps({"generation_rules": OLD_RULES}), encoding="utf-8"
    )
    expected = ["Main topics in the texts: garden."]
    assert TwinChat("Imaginary Person", dirs).operational_rules == expected
    assert CognitiveTwin("Imaginary Person").get_operational_rules() == expected
