"""
Boundary Synthesizer & Empirical Rule Derivation Engine for who??.
Translates meta-analytically validated scientific findings into:
1. Calibrated Z-score and percentile decision boundaries (low, moderate, elevated, extreme).
2. Hard operational rules & behavioral constraints for digital twin simulations.
3. Automated skill mapping directives to prevent ungrounded hallucinations or behavioral drift.
"""

from __future__ import annotations

import datetime
import json
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from who.utils.logger import get_logger

logger = get_logger("who.learn.boundary_synthesizer")

HEURISTIC_THRESHOLD_NOTE = (
    "who?? heuristic threshold on its own lexical marker score; not a value taken from the cited works, "
    "which are theoretical background only."
)


# A rule about how someone behaves needs enough of their own text and enough matching words, the same bar as
# for the writing style. Without them the scores are placeholders (0.0), not low measured values.
MIN_RULE_WORDS = 100
MIN_RULE_MATCHES = 5

# Which feature each rule rests on.
RULE_FEATURES = {
    "TACTICAL_TRANSACTIONALISM": "machiavellianism_index",
    "COOPERATIVE_INTEGRITY": "machiavellianism_index",
    "RIGID_COGNITIVE_CLOSURE": "need_for_closure_index",
    "EXPLORATORY_AMBIGUITY_TOLERANCE": "need_for_closure_index",
    "ASYMMETRIC_LOSS_PREVENTION": "loss_aversion_index",
    "OPPORTUNITY_MAXIMIZATION": "loss_aversion_index",
    "AFFECTIVE_SURGE_RESPONSE": "affective_volatility_index",
    "STOIC_EQUANIMITY": "affective_volatility_index",
    "INDIVIDUAL_RIGHTS_PRIMACY": "moral_foundations_profile",
    "INSTITUTIONAL_LOYALTY_PRIMACY": "moral_foundations_profile",
    "RHETORICAL_ASSERTION_DOMINANCE": "epistemic_manipulation_index",
}


def has_enough_evidence(features: Dict[str, Any], feature_name: str) -> bool:
    """Whether the texts hold enough matching words to say anything about this feature."""
    feature = features.get(feature_name) or {}
    words = int((features.get("corpus_stats") or {}).get("total_words", 0) or 0)
    if words < MIN_RULE_WORDS or not feature.get("sufficient_signal"):
        return False
    if feature_name == "epistemic_manipulation_index":
        # This feature stores its matches per 1,000 words only.
        per_1k = float(feature.get("dogmatic_density_per_k", 0.0) or 0.0) + float(
            feature.get("evidence_density_per_k", 0.0) or 0.0
        )
        matches = round(per_1k * words / 1000.0)
    else:
        matches = sum(
            int(value or 0) for key, value in feature.items() if key.endswith("_hits")
        )
    return matches >= MIN_RULE_MATCHES


def rules_with_evidence(rules: List[str], learned_skills_dir: Path) -> List[str]:
    """Leave out saved "[RULE_ID] ..." lines the texts do not support (profiles learned before 2.0.1)."""
    try:
        features = json.loads((learned_skills_dir / "features.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        features = {}
    if not isinstance(features, dict):
        features = {}
    kept = []
    for rule in rules:
        rule_id = rule[1:].split("]", 1)[0] if rule.startswith("[") else ""
        if rule_id in RULE_FEATURES and not has_enough_evidence(features, RULE_FEATURES[rule_id]):
            continue
        kept.append(rule)
    return kept


class BoundarySynthesizer:
    """
    Synthesizes empirical psychometric distribution boundaries and derives
    actionable behavioral rules for target digital twin simulation.
    """

    # who?? heuristic reference distributions for its own lexical marker scores (0-1). They are hand-set
    # defaults, NOT normative data from the SD3, NFCS, prospect-theory or PANAS literature: those
    # instruments use different scales and never measured these lexical scores.
    NORMATIVE_DISTRIBUTIONS = {
        "machiavellianism_index": {
            "mean": 0.28,
            "std": 0.14,
            "p10": 0.12,
            "p25": 0.18,
            "p50": 0.27,
            "p75": 0.38,
            "p90": 0.52,
            "extreme_threshold": 0.55,
        },
        "need_for_closure_index": {
            "mean": 0.34,
            "std": 0.15,
            "p10": 0.15,
            "p25": 0.23,
            "p50": 0.33,
            "p75": 0.45,
            "p90": 0.55,
            "extreme_threshold": 0.55,
        },
        "loss_aversion_index": {
            "mean": 1.10,
            "std": 0.45,
            "p10": 0.60,
            "p25": 0.80,
            "p50": 1.05,
            "p75": 1.40,
            "p90": 1.70,
            "extreme_threshold": 1.75,
        },
        "affective_volatility_index": {
            "mean": 0.20,
            "std": 0.13,
            "p10": 0.06,
            "p25": 0.10,
            "p50": 0.18,
            "p75": 0.28,
            "p90": 0.42,
            "extreme_threshold": 0.48,
        },
        "epistemic_manipulation_index": {
            "mean": 0.22,
            "std": 0.15,
            "p10": 0.05,
            "p25": 0.12,
            "p50": 0.20,
            "p75": 0.32,
            "p90": 0.45,
            "extreme_threshold": 0.50,
        },
    }

    def __init__(self, profiles_dir: Optional[Path] = None):
        self.profiles_dir = profiles_dir or Path("profiles")

    # -------------------------------------------------------------------------
    # 1. Synthesize Metric Decision Boundaries
    # -------------------------------------------------------------------------

    def synthesize_metric_boundaries(
        self,
        marker: str,
        consensus_r: float = 0.25,
        gold_papers: Optional[List[Dict[str, Any]]] = None,
        consensus_is_default_prior: bool = False,
    ) -> Dict[str, Any]:
        """
        Calibrate statistical distribution boundaries for a given behavioral marker.
        Incorporates meta-analytic consensus effect size (r) and gold standard evidence.
        """
        norm = self.NORMATIVE_DISTRIBUTIONS.get(marker, {
            "mean": 0.30,
            "std": 0.15,
            "p10": 0.12,
            "p25": 0.20,
            "p50": 0.30,
            "p75": 0.40,
            "p90": 0.50,
            "extreme_threshold": 0.55,
        })

        # Bayesian adjustment: if strong empirical correlation exists (|r| >= 0.35),
        # boundary precision narrows, reflecting higher discriminative power.
        r_adjustment = min(0.08, max(0.0, (abs(consensus_r) - 0.20) * 0.25))

        calibrated_p90 = round(norm["p90"] - r_adjustment, 2)
        calibrated_extreme = round(norm["extreme_threshold"] - r_adjustment, 2)

        return {
            "marker": marker,
            # A fixed default prior is not literature evidence: report it as such.
            "meta_analytic_consensus_r": None if consensus_is_default_prior else consensus_r,
            "default_prior_r": consensus_r if consensus_is_default_prior else None,
            "threshold_basis": "who?? heuristic reference distribution (not taken from the cited papers)",
            "gold_evidence_count": len(gold_papers or []),
            "calibrated_distribution": {
                "mean": norm["mean"],
                "std": norm["std"],
                "percentiles": {
                    "p10": norm["p10"],
                    "p25": norm["p25"],
                    "p50_median": norm["p50"],
                    "p75": norm["p75"],
                    "p90": calibrated_p90,
                },
                "extreme_cutoff": calibrated_extreme,
            },
            "classification_tiers": {
                "low": f"< {norm['p25']}",
                "moderate": f"{norm['p25']} - {norm['p75']}",
                "elevated": f"{norm['p75']} - {calibrated_p90}",
                "extreme": f">= {calibrated_extreme}",
            },
        }

    # -------------------------------------------------------------------------
    # 2. Derive Actionable Simulation Rules
    # -------------------------------------------------------------------------

    def generate_behavioral_rules(
        self,
        features: Dict[str, Any],
        boundaries_map: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluate target's psychometric feature vector against calibrated empirical
        boundaries and synthesize explicit operational directives for digital twin simulation.
        """
        rules: List[Dict[str, Any]] = []

        # 1. Machiavellianism & Power Orientation
        mach = features.get("machiavellianism_index", {})
        mach_score = mach.get("score", 0.0)
        if mach_score >= 0.55:
            rules.append({
                "rule_id": "TACTICAL_TRANSACTIONALISM",
                "severity": "CRITICAL",
                "dimension": "Machiavellianism & Strategic Utility",
                "trigger": f"Machiavellianism score ({mach_score}) >= 0.55 (Extreme High)",
                "directive": (
                    "Treat proposals relying solely on moral appeals or abstract promises of goodwill with skepticism; "
                    "demand asymmetric institutional utility, tangible payoff balance, and verifiable leverage in every negotiation. "
                    "Optimize cold rational utility independent of personal sentiment."
                ),
                "scientific_grounding": "Paulhus & Williams (2002) The Dark Triad of personality; Jones & Paulhus (2014) Introducing the Short Dark Triad (SD3); Bereczkei (2015) Machiavellian intelligence.",
            })
        elif mach_score < 0.20:
            rules.append({
                "rule_id": "COOPERATIVE_INTEGRITY",
                "severity": "MODERATE",
                "dimension": "Machiavellianism & Strategic Utility",
                "trigger": f"Machiavellianism score ({mach_score}) < 0.20 (High Altruism)",
                "directive": (
                    "Prioritize cooperation grounded in ethical principles, transparency, and mutual trust. "
                    "Mount firm principled objections against double-dealing or manipulative power plays."
                ),
                "scientific_grounding": "Axelrod (1984) Evolution of Cooperation; Fehr & Gächter (2000) Altruistic Punishment.",
            })

        # 2. Need for Cognitive Closure
        closure = features.get("need_for_closure_index", {})
        closure_score = closure.get("score", 0.0)
        if closure_score >= 0.55:
            rules.append({
                "rule_id": "RIGID_COGNITIVE_CLOSURE",
                "severity": "HIGH",
                "dimension": "Need for Cognitive Closure",
                "trigger": f"Need for Closure score ({closure_score}) >= 0.55 (Extreme Urgency & Decisiveness)",
                "directive": (
                    "Apply immediate pressure to resolve ambiguous, open-ended, or deferred positions. "
                    "Insist on structured agendas, hard deadlines, and unambiguous deliverables in discussions; "
                    "eliminate gray areas and excessive nuance in favor of decisive resolution."
                ),
                "scientific_grounding": "Webster & Kruglanski (1994) Need for Closure Scale (NFCS); Roets et al. (2015).",
            })
        elif closure_score < 0.25:
            rules.append({
                "rule_id": "EXPLORATORY_AMBIGUITY_TOLERANCE",
                "severity": "LOW",
                "dimension": "Need for Cognitive Closure",
                "trigger": f"Need for Closure score ({closure_score}) < 0.25 (High Openness to Ambiguity)",
                "directive": (
                    "Reject premature or rushed consensus. Keep alternative possibilities, counter-hypotheses, "
                    "and contextual subtleties on the table through multi-angled, exploratory inquiry."
                ),
                "scientific_grounding": "Kruglanski & Webster (1996) Motivated Closing of the Mind.",
            })

        # 3. Loss Aversion (Prospect Theory)
        loss = features.get("loss_aversion_index", {})
        loss_ratio = loss.get("loss_to_gain_ratio", 1.0)
        if loss_ratio >= 1.60:
            rules.append({
                "rule_id": "ASYMMETRIC_LOSS_PREVENTION",
                "severity": "CRITICAL",
                "dimension": "Prospect Theory & Loss Aversion",
                "trigger": f"Loss/Gain Ratio ({loss_ratio}) >= 1.60 (High Threat Vigilance)",
                "directive": (
                    "Evaluate potential downside, reputational damage, and legal exposure before considering upside gains. "
                    "Do not approve high-return initiatives unless explicit risk-mitigation guarantees and "
                    "loss-capping protocols are established."
                ),
                "scientific_grounding": "Kahneman & Tversky (1979) Prospect Theory: An Analysis of Decision under Risk.",
            })
        elif loss_ratio < 0.80:
            rules.append({
                "rule_id": "OPPORTUNITY_MAXIMIZATION",
                "severity": "MODERATE",
                "dimension": "Prospect Theory & Loss Aversion",
                "trigger": f"Loss/Gain Ratio ({loss_ratio}) < 0.80 (High Risk Tolerance / Growth Drive)",
                "directive": (
                    "Focus on strategic opportunity magnitude rather than loss fear. Treat controlled uncertainty "
                    "as an avenue for asymmetric upside and growth."
                ),
                "scientific_grounding": "Tversky & Kahneman (1992) Advances in Prospect Theory: Cumulative Representation of Uncertainty.",
            })

        # 4. Affective Volatility vs Stoic Composure
        volatility = features.get("affective_volatility_index", {})
        vol_score = volatility.get("volatility_score", 0.0)
        composure = volatility.get("composure_score", 1.0)
        if vol_score >= 0.45:
            rules.append({
                "rule_id": "AFFECTIVE_SURGE_RESPONSE",
                "severity": "HIGH",
                "dimension": "Affective Dynamics & Emotional Volatility",
                "trigger": f"Affective Volatility ({vol_score}) >= 0.45 (High Reactivity)",
                "directive": (
                    "Escalate affective reactivity in response to provocation, direct accusation, or value attacks; "
                    "display sharper tone, heightened urgency, and pointed rhetoric rather than passive restraint."
                ),
                "scientific_grounding": "Russell (1980) A Circumplex Model of Affect; Kuppens et al. (2010) Emotional Inertia.",
            })
        elif composure >= 0.75:
            rules.append({
                "rule_id": "STOIC_EQUANIMITY",
                "severity": "HIGH",
                "dimension": "Affective Dynamics & Emotional Volatility",
                "trigger": f"Composure score ({composure}) >= 0.75 (High Stoic Equanimity)",
                "directive": (
                    "Maintain complete emotional composure during crises, accusations, or panic. Respond with "
                    "objective evidence and institutional poise rather than reacting to barbed remarks or emotional provocation."
                ),
                "scientific_grounding": "Gross (2002) Emotion Regulation: Affective, Cognitive, and Social Consequences.",
            })

        # 5. Moral Foundations Profile
        moral = features.get("moral_foundations_profile", {})
        dominant_moral = moral.get("dominant_foundation", "")
        if "INDIVIDUALIZING" in dominant_moral or "BİREY" in dominant_moral:
            rules.append({
                "rule_id": "INDIVIDUAL_RIGHTS_PRIMACY",
                "severity": "MODERATE",
                "dimension": "Moral Foundations Theory",
                "trigger": "Dominant Foundation: Individualizing (Fairness/Care)",
                "directive": (
                    "Give absolute priority to arguments grounded in individual rights, merit, fairness, and harm prevention. "
                    "Reject appeals to institutional tradition or blind obedience when individual rights are compromised."
                ),
                "scientific_grounding": "Graham, Haidt et al. (2011) Mapping the Moral Domain.",
            })
        elif "BINDING" in dominant_moral or "OTORİTE" in dominant_moral:
            rules.append({
                "rule_id": "INSTITUTIONAL_LOYALTY_PRIMACY",
                "severity": "MODERATE",
                "dimension": "Moral Foundations Theory",
                "trigger": "Dominant Foundation: Binding (Authority/Loyalty/Order)",
                "directive": (
                    "Place institutional loyalty, hierarchy, organizational cohesion, and established conventions above individual demands. "
                    "Treat actions that destabilize the organization or undermine internal order through the lens of disloyalty."
                ),
                "scientific_grounding": "Haidt & Graham (2007) When Morality Opposes Justice: Conservatives Have Moral Intuitions.",
            })

        # 6. Epistemic Manipulation & Gaslighting Check
        manip = features.get("epistemic_manipulation_index", {})
        manip_score = manip.get("score", 0.0)
        if manip_score >= 0.45:
            rules.append({
                "rule_id": "RHETORICAL_ASSERTION_DOMINANCE",
                "severity": "CRITICAL",
                "dimension": "Epistemic Manipulation Index",
                "trigger": f"Manipulation score ({manip_score}) >= 0.45",
                "directive": (
                    "Model a tendency toward rhetorical dominance, challenging the counterparty's epistemic footing through "
                    "categorical assertions, and framing claims as indisputable reality to enforce conviction."
                ),
                "scientific_grounding": "Fricker (2007) Epistemic Injustice; Mercier & Sperber (2011) Why Do Humans Reason?.",
            })

        # Too little text says nothing about the person: no rule at all, not a "low" one.
        rules = [r for r in rules if has_enough_evidence(features, RULE_FEATURES[r["rule_id"]])]

        for rule in rules:
            # The cited works are theoretical background for the dimension; the numeric trigger is
            # who??'s own heuristic cut-off on its lexical marker score.
            rule.setdefault("threshold_basis", HEURISTIC_THRESHOLD_NOTE)
        return rules

    # -------------------------------------------------------------------------
    # 3. Persistence into Target Profile
    # -------------------------------------------------------------------------

    def save_target_boundaries_and_rules(
        self,
        target_dir: Path,
        boundaries: Dict[str, Any],
        rules: List[Dict[str, Any]],
    ) -> Path:
        """Save synthesized boundaries and derived operational rules to target profile."""
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / "behavioral_boundaries.json"

        data = {
            "schema_version": "1.0",
            "synthesized_at": datetime.datetime.now(timezone.utc).isoformat(),
            "boundaries": boundaries,
            "operational_rules": rules,
            "total_rules": len(rules),
        }

        try:
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved behavioral boundaries and {len(rules)} operational rules to {out_file}")
        except Exception as e:
            logger.error(f"Failed to save target behavioral boundaries: {e}")

        return out_file
