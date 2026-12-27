"""
Skill synthesizer for who??.
Compiles retrieved academic literature, linguistic markers, and topic trajectories
into an evidence-based generated_mapping_skill.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from who import __version__
from who.learn.boundary_synthesizer import RULE_FEATURES, has_enough_evidence
from who.learn.indicators import without_unmeasured
from who.utils.logger import get_logger

logger = get_logger("who.learn.skill_synthesizer")


# A style needs enough text and enough words that hedge or assert; zero such words is no style.
MIN_STYLE_WORDS = 100
MIN_STYLE_MARKERS = 5


PLAIN_STYLES = ("Hedges more than asserts", "Asserts more than hedges", "Hedges and asserts about equally")


def writing_style(features: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """The person's writing style, or None and the reason there is not enough text to tell."""
    words = int(features.get("corpus_stats", {}).get("total_words", 0) or 0)
    markers = features.get("epistemic_markers", {})
    per_1k = float(markers.get("certainty_per_1k", 0.0) or 0.0) + float(markers.get("tentative_per_1k", 0.0) or 0.0)
    found = round(per_1k * words / 1000.0)
    if words < MIN_STYLE_WORDS:
        return None, f"not enough text ({words} words)"
    if found < MIN_STYLE_MARKERS:
        return None, f"not enough words that hedge or assert ({found} in {words} words)"
    ratio = float(markers.get("epistemic_calibration_ratio", 1.0) or 0.0)
    if ratio > 1.2:
        return "Hedges more than asserts", f"{found} hedging or certain words in {words} words"
    if ratio < 0.6:
        return "Asserts more than hedges", f"{found} hedging or certain words in {words} words"
    return "Hedges and asserts about equally", f"{found} hedging or certain words in {words} words"


class SkillSynthesizer:
    """Synthesizes dynamic, evidence-backed behavioral mapping skills from observed data & research."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir

    def synthesize_mapping_skill(
        self,
        target_name: str,
        features: Dict[str, Any],
        topics: List[Dict[str, Any]],
        literature: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compile an evidence-based behavioral skill definition."""
        logger.info(f"Synthesizing scientific behavioral mapping skill for: {target_name}")

        epistemic = features.get("epistemic_markers", {})

        cal_ratio = epistemic.get("epistemic_calibration_ratio", 1.0)
        cognitive_style, style_note = writing_style(features)

        # Only rules that rest on the texts themselves. A style label from a handful of words, or a guess
        # from pronoun counts, must not steer how the twin speaks.
        rules = [
            "Ground all statements in the person's own words. Do not make psychological claims that the texts do not show.",
        ]
        if cognitive_style:
            rules.append(f"In the person's texts: {cognitive_style.lower()}.")

        if topics:
            top_themes = [t.get("name", "") for t in topics[:3]]
            rules.append(f"Main topics in the texts: {'; '.join(top_themes)}.")

        # Check for empirical behavioral boundaries & operational rules
        boundaries_payload = {}
        if self.output_dir and (self.output_dir / "behavioral_boundaries.json").exists():
            try:
                with open(self.output_dir / "behavioral_boundaries.json", "r", encoding="utf-8") as f:
                    boundaries_payload = json.load(f)
                    derived_rules = boundaries_payload.get("operational_rules", [])
                    for dr in derived_rules:
                        # The file may come from an earlier run with other texts or an older version.
                        feature_name = RULE_FEATURES.get(dr.get("rule_id", ""))
                        if feature_name and not has_enough_evidence(features, feature_name):
                            continue
                        rule_text = f"[{dr.get('rule_id', 'RULE')}] {dr.get('directive', '')}"
                        if rule_text not in rules:
                            rules.append(rule_text)
            except Exception as e:
                logger.debug(f"Could not load behavioral_boundaries.json: {e}")

        academic_grounding = []
        for lit in literature[:5]:
            academic_grounding.append({
                "scientific_basis": lit.get("title"),
                "citation": lit.get("doi_or_url"),
                "domain": lit.get("repository", "Academic"),
                "applied_insight": "Background literature; it does not describe this person.",
            })

        skill_payload = {
            "target_name": target_name,
            "version": __version__,
            "epistemic_framework": "Statements grounded in the person's own words",
            # Counts stay; percentages, threshold labels and guessed intervals are left out (1.7.0).
            "behavioral_profile": without_unmeasured({
                "cognitive_style": cognitive_style,
                "cognitive_style_note": style_note,
                "calibration_ratio": cal_ratio,
                "extended_psychometrics": {
                    "machiavellianism": features.get("machiavellianism_index", {}),
                    "need_for_closure": features.get("need_for_closure_index", {}),
                    "loss_aversion": features.get("loss_aversion_index", {}),
                    "affective_volatility": features.get("affective_volatility_index", {}),
                    "moral_foundations": features.get("moral_foundations_profile", {}),
                    "caps_contextual_matrix": features.get("caps_contextual_matrix", {}),
                    "stated_vs_revealed_preference": features.get("stated_vs_revealed_preference", {}),
                },
                "caps_contextual_matrix": features.get("caps_contextual_matrix", {}),
                "stated_vs_revealed_preference": features.get("stated_vs_revealed_preference", {}),
            }),
            "empirical_decision_boundaries": without_unmeasured(boundaries_payload.get("boundaries", {})),
            "generation_rules": rules,
            "supported_evidence_models": academic_grounding,
            "required_output_phrasings": [
                "Based on observed evidence from [Source X]...",
                "The person's texts show [Pattern Y] in [N] passage(s)...",
            ],
            "forbidden_phrasings": [
                "Determine exactly how the target thinks",
                "Exact psychological mapping",
                "Predict future behavior with certainty",
            ],
        }

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_file = self.output_dir / "generated_mapping_skill.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(skill_payload, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved generated_mapping_skill.json to {out_file}")

        return skill_payload
