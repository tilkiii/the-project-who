"""
Autonomous Academic Research Agent (who_learn) for who??.
Autonomously scopes, discovers, parses, and meta-analytically evaluates scientific literature
from arXiv, PubMed, Semantic Scholar, and Crossref. Extracts statistical correlation coefficients (r, p-values),
sample sizes (N), and methodologies, dynamically updating and Bayesian-calibrating scientific_weights.json.
"""

from __future__ import annotations

import datetime
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx  # noqa: F401  (kept: tests patch who.learn.autonomous_researcher.httpx.Client)

from who.learn.boundary_synthesizer import BoundarySynthesizer, has_enough_evidence
from who.learn.research.benchmarks import BenchmarkCatalogMixin
from who.learn.research.extraction import MetricExtractionMixin
from who.learn.research.sources import LiteratureSourcesMixin
from who.learn.research.stats import (
    fisher_z,  # noqa: F401  (re-export)
    inv_fisher_z,  # noqa: F401  (re-export)
)
from who.learn.research.weights import ScientificWeightsMixin
from who.learn.scientific_referee import ScientificReferee
from who.learn.skill_synthesizer import writing_style
from who.utils.logger import get_logger

logger = get_logger("who.learn.autonomous_researcher")


# Findings that describe the person, and the feature each one rests on.
_ANOMALY_FEATURES = {
    "epistemic_gaslighting_dogmatism": "epistemic_manipulation_index",
    "machiavellian_strategic_orientation": "machiavellianism_index",
    "altruistic_cooperative_orientation": "machiavellianism_index",
    "high_need_for_cognitive_closure": "need_for_closure_index",
    "high_ambiguity_exploration_tolerance": "need_for_closure_index",
    "heightened_loss_aversion_threat_vigilance": "loss_aversion_index",
    "opportunity_oriented_risk_tolerance": "loss_aversion_index",
    "affective_volatility_reactivity": "affective_volatility_index",
    "high_stoic_emotional_regulation": "affective_volatility_index",
    "moral_foundation_individual_fairness": "moral_foundations_profile",
    "moral_foundation_binding_institutional_loyalty": "moral_foundations_profile",
}


class AutonomousAcademicResearcher(LiteratureSourcesMixin, MetricExtractionMixin, ScientificWeightsMixin, BenchmarkCatalogMixin):
    """
    Autonomous Academic Research Agent.
    - Scopes behavioral anomalies from target footprints.
    - Dynamically generates hypothesis-driven academic queries.
    - Connects to arXiv, PubMed, Semantic Scholar, and Crossref APIs.
    - Analyzes statistical correlation metrics (r, p-values, sample size, methodology).
    - Maintains and Bayesian-calibrates profiles/scientific_weights.json.
    """

    def __init__(self, output_dir: Optional[Path] = None, profiles_dir: Optional[Path] = None):
        self.output_dir = Path(output_dir) if output_dir else None
        if profiles_dir:
            self.profiles_dir = Path(profiles_dir)
        else:
            from who.config import settings
            self.profiles_dir = Path(settings.profiles_dir)

        self.weights_file = self.profiles_dir / "scientific_weights.json"
        self.referee = ScientificReferee(profiles_dir=self.profiles_dir)
        self.boundary_synthesizer = BoundarySynthesizer(profiles_dir=self.profiles_dir)
        self._ensure_weights_store()

    # -------------------------------------------------------------------------
    # 1. Dynamic Literature Scoping & Query Generation
    # -------------------------------------------------------------------------

    def detect_behavioral_anomalies(
        self,
        features: Dict[str, Any],
        topics: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Identify anomalous linguistic or behavioral shifts in target signals
        that demand scientific grounding and literature verification.
        """
        anomalies: List[Dict[str, Any]] = []

        epistemic = features.get("epistemic_markers", {})
        pronouns = features.get("pronoun_ratios", {})
        emotional = features.get("emotional_cadence", {})
        manipulation = features.get("epistemic_manipulation_index", {})
        chronomics = features.get("chronomics", {}).get("circadian_drift_summary", {})

        # 1. Pronoun Disproportion (Self-Focus vs. Collective)
        i_pct = pronouns.get("first_person_singular_pct", 0.0)
        i_to_we = pronouns.get("i_to_we_ratio", 1.0)
        if i_pct > 3.5 or i_to_we > 2.5:
            anomalies.append({
                "marker": "high_pronoun_density_I",
                "observed_value": f"I-pronoun: {i_pct}%, I/We ratio: {i_to_we}",
                "phenomenon": "Self-referential focus and psychological distance reduction",
                "academic_keywords": ["first person singular pronouns", "self-referential language", "neuroticism", "depression"],
            })
        elif pronouns.get("first_person_plural_pct", 0.0) > 3.0:
            anomalies.append({
                "marker": "high_pronoun_density_we",
                "observed_value": f"We-pronoun: {pronouns.get('first_person_plural_pct')}%, I/We: {i_to_we}",
                "phenomenon": "Shared social identity and collective in-group orientation",
                "academic_keywords": ["collective pronouns", "we-talk", "social integration", "team cohesion"],
            })

        # 2. Epistemic Calibration & Dogmatism
        cal_ratio = epistemic.get("epistemic_calibration_ratio", 1.0)
        cert_density = epistemic.get("certainty_density", 0.0)
        if cal_ratio < 0.60 or cert_density > 2.2:
            anomalies.append({
                "marker": "epistemic_overconfidence_dogmatism",
                "observed_value": f"Calibration ratio: {cal_ratio}, Certainty density: {cert_density}/1k",
                "phenomenon": "Absolutist language, low epistemic doubt, cognitive closure",
                "academic_keywords": ["epistemic calibration", "overconfidence bias", "absolutist words", "cognitive closure"],
            })
        elif cal_ratio > 1.8:
            anomalies.append({
                "marker": "high_epistemic_doubt_calibration",
                "observed_value": f"Calibration ratio: {cal_ratio}",
                "phenomenon": "Probabilistic verbal calibration and scientific skepticism",
                "academic_keywords": ["epistemic calibration", "uncertainty quantification", "verbal calibration", "forecasting"],
            })

        # 3. Circadian Epistemic Decay (Chronomics Anomaly)
        filter_decay = chronomics.get("epistemic_filter_decay_pct", 0.0)
        has_direct_night = chronomics.get("has_direct_night_corpus", True)
        if has_direct_night and abs(filter_decay) >= 15.0:
            anomalies.append({
                "marker": "circadian_cognitive_drift_night",
                "observed_value": f"Night filter decay: {filter_decay}%",
                "phenomenon": "Circadian cognitive fatigue and nocturnal executive function relaxation",
                "academic_keywords": ["circadian rhythm", "sleep deprivation cognitive performance", "diurnal linguistic markers", "digital phenotyping"],
            })

        # 4. Epistemic Manipulation & Gaslighting Index
        manip_score = manipulation.get("score", 0.0)
        if manip_score >= 0.40:
            anomalies.append({
                "marker": "epistemic_gaslighting_dogmatism",
                "observed_value": f"Manipulation score: {manip_score} ({manipulation.get('risk_tier', '')})",
                "phenomenon": "Dogmatic assertion in ungrounded contexts, rhetorical dominance",
                "academic_keywords": ["rhetorical manipulation", "epistemic injustice", "dogmatism linguistic markers", "persuasion heuristics"],
            })

        # 5. Emotional Critical Density
        crit_density = emotional.get("critical_density", 0.0)
        if crit_density > 1.5:
            anomalies.append({
                "marker": "elevated_critical_affect",
                "observed_value": f"Critical density: {crit_density}/1k",
                "phenomenon": "Heightened critical valence and oppositional stance",
                "academic_keywords": ["negative affectivity", "linguistic sentiment dynamics", "evaluative hostility"],
            })

        # 6. Machiavellianism & Power Orientation (SD3 / Dark Triad)
        machiavellianism = features.get("machiavellianism_index", {})
        mach_score = machiavellianism.get("score", 0.0)
        if mach_score >= 0.40:
            anomalies.append({
                "marker": "machiavellian_strategic_orientation",
                "observed_value": f"Machiavellianism score: {mach_score} ({machiavellianism.get('tier', '')})",
                "phenomenon": "Strategic utility maximization, instrumental relationships, and leverage seeking",
                "academic_keywords": ["Machiavellianism", "dark triad language", "strategic utility", "pragmatic power"],
            })
        elif mach_score < 0.20 and (machiavellianism.get("machiavellian_hits", 0) + machiavellianism.get("cooperation_hits", 0)) > 0:
            anomalies.append({
                "marker": "altruistic_cooperative_orientation",
                "observed_value": f"Machiavellianism score: {mach_score} (Altruistic Cooperation)",
                "phenomenon": "Prosocial orientation, cooperative integrity, and ethical solidarity",
                "academic_keywords": ["altruism linguistics", "cooperative behavior", "prosocial language", "ethical trust"],
            })

        # 7. Need for Cognitive Closure (Webster & Kruglanski)
        closure = features.get("need_for_closure_index", {})
        closure_score = closure.get("score", 0.0)
        if closure_score >= 0.45:
            anomalies.append({
                "marker": "high_need_for_cognitive_closure",
                "observed_value": f"Need for Closure score: {closure_score} ({closure.get('tier', '')})",
                "phenomenon": "Urgency and decisiveness, ambiguity intolerance, cognitive structure demand",
                "academic_keywords": ["need for closure", "ambiguity intolerance", "cognitive structure", "seizing and freezing"],
            })
        elif closure_score < 0.25 and (closure.get("closure_hits", 0) + closure.get("openness_hits", 0)) > 0:
            anomalies.append({
                "marker": "high_ambiguity_exploration_tolerance",
                "observed_value": f"Need for Closure score: {closure_score} (Ambiguity Tolerance)",
                "phenomenon": "Cognitive flexibility, nuance exploration, and resistance to premature closure",
                "academic_keywords": ["epistemic curiosity", "ambiguity tolerance", "exploratory mindset", "cognitive nuance"],
            })

        # 8. Loss Aversion (Prospect Theory - Kahneman & Tversky)
        loss_aversion = features.get("loss_aversion_index", {})
        loss_ratio = loss_aversion.get("loss_to_gain_ratio", 1.0)
        if loss_ratio >= 1.40:
            anomalies.append({
                "marker": "heightened_loss_aversion_threat_vigilance",
                "observed_value": f"Loss/Gain Ratio: {loss_ratio} ({loss_aversion.get('orientation', '')})",
                "phenomenon": "Prospect theory loss aversion, threat vigilance, defensive risk posture",
                "academic_keywords": ["prospect theory", "loss aversion language", "threat vigilance", "decision risk"],
            })
        elif loss_ratio < 0.85 and (loss_aversion.get("loss_hits", 0) + loss_aversion.get("gain_hits", 0)) > 0:
            anomalies.append({
                "marker": "opportunity_oriented_risk_tolerance",
                "observed_value": f"Loss/Gain Ratio: {loss_ratio} (Opportunity / Risk Tolerant)",
                "phenomenon": "Opportunity seeking, high risk tolerance, asymmetric upside focus",
                "academic_keywords": ["risk seeking behavior", "opportunity appraisal", "entrepreneurial mindset", "upside risk"],
            })

        # 9. Affective Volatility vs Stoic Composure
        volatility = features.get("affective_volatility_index", {})
        vol_score = volatility.get("volatility_score", 0.0)
        composure = volatility.get("composure_score", 1.0)
        if vol_score >= 0.35:
            anomalies.append({
                "marker": "affective_volatility_reactivity",
                "observed_value": f"Volatility score: {vol_score} ({volatility.get('tier', '')})",
                "phenomenon": "Emotional surges, high affective reactivity under tension",
                "academic_keywords": ["emotional volatility", "affective dynamics", "sentiment instability", "affective surge"],
            })
        elif composure >= 0.80 and (vol_score > 0.0 or composure > 0.0):
            anomalies.append({
                "marker": "high_stoic_emotional_regulation",
                "observed_value": f"Composure score: {composure} (Stoic Equanimity)",
                "phenomenon": "Stoic composure, high emotional regulation, objective dispassion",
                "academic_keywords": ["emotion regulation", "stoic equanimity", "executive control affect", "affective stability"],
            })

        # 10. Moral Foundations Profile (Haidt & Graham)
        moral = features.get("moral_foundations_profile", {})
        dom_moral = moral.get("dominant_foundation", "")
        if "INDIVIDUALIZING" in dom_moral or "BİREY" in dom_moral:
            anomalies.append({
                "marker": "moral_foundation_individual_fairness",
                "observed_value": f"Moral foundation: {dom_moral}",
                "phenomenon": "Moral foundations priority on individual rights, justice, and care",
                "academic_keywords": ["moral foundations theory", "fairness care morality", "individualizing foundation", "justice ethics"],
            })
        elif "BINDING" in dom_moral or "OTORİTE" in dom_moral:
            anomalies.append({
                "marker": "moral_foundation_binding_institutional_loyalty",
                "observed_value": f"Moral foundation: {dom_moral}",
                "phenomenon": "Moral foundations priority on institutional authority, loyalty, and tradition",
                "academic_keywords": ["moral foundations theory", "authority loyalty morality", "binding foundations", "institutional order"],
            })

        # An unmeasured score (0.0 from too little text) is not a finding about the person.
        style, _ = writing_style(features)
        anomalies = [
            a for a in anomalies
            if (a["marker"] not in _ANOMALY_FEATURES or has_enough_evidence(features, _ANOMALY_FEATURES[a["marker"]]))
            and (style or a["marker"] not in ("epistemic_overconfidence_dogmatism", "high_epistemic_doubt_calibration"))
        ]

        # Add domain anchor from dominant topics if available
        if topics:
            first_kw = topics[0].get("keywords", [])[:2]
            if first_kw:
                anomalies.append({
                    "marker": f"domain_concept_{first_kw[0]}",
                    "observed_value": f"Topic: {topics[0].get('name', 'domain')}",
                    "phenomenon": f"Intellectual focus on {', '.join(first_kw)}",
                    "academic_keywords": ["decision making", "behavioral modeling", first_kw[0], first_kw[1] if len(first_kw) > 1 else ""],
                })

        # Default fallback marker if corpus is completely neutral
        if not anomalies:
            anomalies.append({
                "marker": "baseline_linguistic_inquiry",
                "observed_value": "Standard empirical distribution",
                "phenomenon": "Baseline computational psycholinguistic profiling",
                "academic_keywords": ["computational personality recognition", "digital phenotyping", "LIWC", "psycholinguistics"],
            })

        return anomalies

    def generate_scientific_queries(self, anomalies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert observed behavioral anomalies into multi-tier academic search queries:
        - "digital phenotyping [marker]"
        - "computational personality recognition [marker]"
        - "psycholinguistic empirical [marker] meta-analysis"
        """
        query_objects: List[Dict[str, Any]] = []

        for a in anomalies:
            marker = a["marker"]
            kw_list = [k for k in a.get("academic_keywords", []) if k.strip()]
            kw_clean = " ".join(kw_list[:2]) if kw_list else "psycholinguistic markers"
            kw_deep = kw_list[0] if kw_list else "personality traits"

            # Multi-tier academic query triad
            q1 = f"digital phenotyping {kw_clean}"
            q2 = f"computational personality recognition {kw_clean}"
            q3 = f"psycholinguistic {kw_deep} empirical study"

            query_objects.append({
                "marker": marker,
                "phenomenon": a.get("phenomenon", ""),
                "queries": [q1, q2, q3],
            })

        return query_objects

    # -------------------------------------------------------------------------
    # 2-4. Source clients, statistic extraction and weight calibration live in the
    #      who.learn.research mixins (sources, extraction, weights, benchmarks).
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # 5. Master Autonomous Research Execution Pipeline
    # -------------------------------------------------------------------------

    def research_markers(
        self,
        features: Dict[str, Any],
        topics: List[Dict[str, Any]],
        max_papers_per_query: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Execute full autonomous academic research and AI evaluation cycle:
        1. Detect behavioral & linguistic anomalies across all psychometric dimensions.
        2. Dynamically generate multi-tier academic queries.
        3. Query arXiv, PubMed, Semantic Scholar, and Crossref across multi-query triads.
        4. AI Scientific Referee: Score sample size (N), effect size (|r|), venue credibility, and consensus distance.
        5. Filter out low-rigor studies and select Gold Standard empirical studies.
        6. Boundary Synthesizer: Derive calibrated percentile decision boundaries and operational simulation rules.
        7. Persist cumulative Knowledge Bank in profiles/scientific_knowledge_bank.json.
        8. Bayesian-update scientific_weights.json with validated empirical evidence.
        9. Persist target-level retrieved_academic_literature.json and behavioral_boundaries.json.
        """
        logger.info("Executing Autonomous Academic Research Agent pipeline with AI Scientific Referee.")

        # 1. Scoping & Anomaly Detection
        anomalies = self.detect_behavioral_anomalies(features, topics)
        query_objects = self.generate_scientific_queries(anomalies)

        # 2. Live Literature Harvesting across APIs (bounded + concurrent to prevent CLI hangs)
        focused_queries: List[str] = [
            q_obj["queries"][0]
            for q_obj in query_objects[:3]
            if q_obj.get("queries")
        ]
        discovered_papers: List[Dict[str, Any]] = []

        if focused_queries:
            def _fetch_s2_or_crossref(q_str: str) -> List[Dict[str, Any]]:
                s2_hits = self.query_semantic_scholar(q_str, max_results=max_papers_per_query)
                return s2_hits if s2_hits else self.query_crossref(q_str, max_results=max_papers_per_query)

            with ThreadPoolExecutor(max_workers=min(6, max(1, len(focused_queries) * 3))) as pool:
                tasks = []
                for q_str in focused_queries:
                    tasks.append(pool.submit(self.query_arxiv, q_str, max_results=max_papers_per_query))
                    tasks.append(pool.submit(self.query_pubmed, q_str, max_results=max_papers_per_query))
                    tasks.append(pool.submit(_fetch_s2_or_crossref, q_str))
                for fut in tasks:
                    try:
                        discovered_papers.extend(fut.result() or [])
                    except Exception as exc:
                        logger.debug(f"Concurrent academic query failed: {exc}")

        # Deduplicate papers by title
        seen_titles = set()
        deduped_papers: List[Dict[str, Any]] = []
        for p in discovered_papers:
            clean_title = p.get("title", "").strip().lower()
            if clean_title and clean_title not in seen_titles:
                seen_titles.add(clean_title)
                deduped_papers.append(p)

        # Sparse or failed searches are reported as such; reference-catalog entries are never added
        # as if they had been retrieved (they carry no effect sizes for these markers).

        # 3. AI Peer-Review & Scientific Referee Evaluation
        # Evaluate harvested papers against empirical rigor axes (N, r, venue, consensus)
        evaluated_by_marker: Dict[str, Any] = {}
        all_synthesized_boundaries: Dict[str, Any] = {}

        for anomaly in anomalies:
            marker = anomaly.get("marker", "general_psychometrics")
            # Candidates matching this marker or general corpus
            # Each marker is judged only on papers that address its own construct (relevance gate).
            eval_result = self.referee.evaluate_and_rank_corpus(
                deduped_papers,
                marker=marker,
                relevance_terms=[k for k in anomaly.get("academic_keywords", []) if k],
            )
            evaluated_by_marker[marker] = eval_result

            # 4. Calibrate Decision Boundaries & Meta-Analytic Consensus for this metric
            consensus_r = eval_result.get("consensus_r", 0.25)
            gold_papers = eval_result.get("gold_standard_papers", [])
            boundary_data = self.boundary_synthesizer.synthesize_metric_boundaries(
                marker=marker,
                consensus_r=consensus_r,
                gold_papers=gold_papers,
                consensus_is_default_prior=bool(eval_result.get("consensus_is_default_prior")),
            )
            all_synthesized_boundaries[marker] = boundary_data

            # Persist incrementally to global Scientific Knowledge Bank
            self.referee.maintain_knowledge_bank(
                marker=marker,
                evaluation_result=eval_result,
                synthesized_boundaries=boundary_data,
            )

        # 5. Extract Statistical Correlation Findings (LLM / Regex Heuristics)
        statistical_findings = self.extract_metrics_from_papers(deduped_papers[:12], anomalies)

        # 6. Bayesian Weight Updating using Approved Studies
        self.update_scientific_weights(statistical_findings)

        # 7. Synthesize Hard Operational Rules for Digital Twin Simulation
        operational_rules = self.boundary_synthesizer.generate_behavioral_rules(
            features=features,
            boundaries_map=all_synthesized_boundaries,
        )

        self._attach_findings_to_papers(deduped_papers, statistical_findings)

        # 8. Enrich Paper Metadata with AI Rigor Evaluation & Reasoning
        for p in deduped_papers:
            # Score individual paper
            paper_eval = self.referee.score_paper_rigor(p, marker=p.get("query_matched", "general"))
            p["rigor_evaluation"] = {
                "rigor_score": paper_eval["scores"]["total_rigor_score"],
                "rigor_tier": paper_eval["rigor_tier"],
                "tier_description": paper_eval["tier_description"],
                "sample_size_score": paper_eval["scores"]["sample_size_score"],
                "effect_size_score": paper_eval["scores"]["effect_size_score"],
                "venue_score": paper_eval["scores"]["venue_score"],
                "consensus_score": paper_eval["scores"]["consensus_score"],
            }
            p.setdefault(
                "evidence_type",
                "THEORETICAL_BACKGROUND_NO_EFFECT_SIZE" if p.get("is_reference_prior") else "QUALITATIVE_ABSTRACT_MATCH",
            )

        # 9. Target Profile Persistence
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            lit_file = self.output_dir / "retrieved_academic_literature.json"
            try:
                with open(lit_file, "w", encoding="utf-8") as f:
                    json.dump(deduped_papers, f, indent=2, ensure_ascii=False)
                logger.info(f"Retrieved, evaluated, and saved {len(deduped_papers)} papers to {lit_file}")
            except Exception as e:
                logger.debug(f"Could not persist retrieved_academic_literature.json: {e}")

            # Save Target Behavioral Boundaries & Operational Rules
            self.boundary_synthesizer.save_target_boundaries_and_rules(
                target_dir=self.output_dir,
                boundaries=all_synthesized_boundaries,
                rules=operational_rules,
            )

        return deduped_papers

    def research_topic(
        self,
        topic: str,
        sources: Optional[List[str]] = None,
        limit: int = 3,
    ) -> Dict[str, Any]:
        """
        Conduct targeted multi-repository academic research on any free-form topic.
        Queries arXiv, PubMed, Semantic Scholar, and Crossref, extracting statistical metrics
        and synthesizing a formatted literature review.
        """
        logger.info(f"Conducting academic topic research: '{topic}'")
        if sources is None:
            sources = ["arxiv", "pubmed", "semantic_scholar", "crossref"]

        sources_normalized = [s.strip().lower() for s in sources]
        discovered_papers: List[Dict[str, Any]] = []
        self.source_errors = []

        repo_calls = []
        if "arxiv" in sources_normalized:
            repo_calls.append(lambda: self.query_arxiv(topic, max_results=limit))
        if "pubmed" in sources_normalized:
            repo_calls.append(lambda: self.query_pubmed(topic, max_results=limit))
        if "semantic_scholar" in sources_normalized or "semanticscholar" in sources_normalized:
            repo_calls.append(lambda: self.query_semantic_scholar(topic, max_results=limit))
        if "crossref" in sources_normalized:
            repo_calls.append(lambda: self.query_crossref(topic, max_results=limit))

        if len(repo_calls) > 1:
            with ThreadPoolExecutor(max_workers=len(repo_calls)) as pool:
                futs = [pool.submit(fn) for fn in repo_calls]
                for fut in futs:
                    try:
                        discovered_papers.extend(fut.result() or [])
                    except Exception as exc:
                        self._note_source_error("repository", exc)
        elif repo_calls:
            discovered_papers.extend(repo_calls[0]() or [])

        # Deduplicate papers by title
        seen_titles = set()
        deduped_papers: List[Dict[str, Any]] = []
        for p in discovered_papers:
            clean_title = p.get("title", "").strip().lower()
            if clean_title and clean_title not in seen_titles:
                seen_titles.add(clean_title)
                deduped_papers.append(p)

        source_errors = list(dict.fromkeys(getattr(self, "source_errors", []) or []))
        if not deduped_papers:
            # Never substitute hard-coded reference papers for a failed or empty search: report it honestly.
            status = "FAILED" if source_errors else "NO_RESULTS"
            return {
                "status": status,
                "topic": topic,
                "total_papers": 0,
                "total_papers_found": 0,
                "papers": [],
                "statistical_findings": [],
                "source_errors": source_errors,
                "literature_review_markdown": (
                    f"# Literature search: {topic}\n\n"
                    + (
                        "No papers could be retrieved. Repository errors:\n" + "\n".join(f"- {e}" for e in source_errors)
                        if source_errors
                        else "The queried repositories returned no papers for this topic."
                    )
                    + "\n"
                ),
            }

        # Extract statistical metrics
        synthetic_anomalies = [{
            "marker": "empirical_topic_inquiry",
            "observed_value": topic,
            "phenomenon": f"Targeted academic investigation of {topic}",
            "academic_keywords": [topic],
        }]
        findings = self.extract_metrics_from_papers(deduped_papers[:6], synthetic_anomalies)

        # Attach statistical findings strictly to their matching source papers
        self._attach_findings_to_papers(deduped_papers, findings)
        for p in deduped_papers:
            p.setdefault(
                "evidence_type",
                "THEORETICAL_BACKGROUND_NO_EFFECT_SIZE" if p.get("is_reference_prior") else "QUALITATIVE_ABSTRACT_MATCH",
            )
            if "agent_reasoning_note" not in p:
                p["agent_reasoning_note"] = f"Agent Note: Indexed as qualitative reference background for '{topic}'."
            # Ensure standard alias fields for SDK & examples
            p.setdefault("source", p.get("repository", "Academic"))
            p.setdefault("url", p.get("doi_or_url") or p.get("doi", ""))
            p.setdefault("summary", p.get("abstract", ""))
            p.setdefault("authors", [])

        review_md = self.generate_literature_review(topic, deduped_papers, findings)

        return {
            "status": "COMPLETED" if not source_errors else "PARTIAL",
            "topic": topic,
            "total_papers": len(deduped_papers),
            "total_papers_found": len(deduped_papers),
            "papers": deduped_papers,
            "statistical_findings": findings,
            "source_errors": source_errors,
            "literature_review_markdown": review_md,
        }

    def generate_literature_review(
        self,
        target_or_topic: Optional[str],
        papers: List[Dict[str, Any]],
        findings: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Synthesize a structured, publication-grade academic literature review in Markdown
        with APA-style citations and an evidence matrix.
        """
        subject = target_or_topic or "Behavioral & Epistemic Foundations"
        now_str = datetime.datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        lines = [
            f"# Scientific Literature Review & Evidence Grounding: {subject}",
            f"*Generated by who?? Autonomous Academic Research Agent • {now_str}*",
            "",
            "## 1. Executive Summary",
            f"This systematic review synthesizes {len(papers)} peer-reviewed and preprint studies retrieved from "
            "arXiv, PubMed, Semantic Scholar, and Crossref. The primary objective is to ground observed behavioral, "
            f"linguistic, and epistemic markers within established psychometric and cognitive science literature.",
            "",
            "## 2. Methodological & Statistical Evidence Matrix",
            "| Study / Title | Source | Year | Identifier | Evidence Tier | Metric / Finding | Agent Scientific Reasoning |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]

        for p in papers:
            title = p.get("title", "Untitled")[:40] + ("..." if len(p.get("title", "")) > 40 else "")
            repo = p.get("repository", "Academic")
            year = p.get("year", "2024")
            doi = p.get("doi", "N/A")
            metrics = p.get("statistical_metrics", {})
            ev_tier = (
                p.get("evidence_type")
                or metrics.get("evidence_type")
                or ("THEORETICAL_BACKGROUND_NO_EFFECT_SIZE" if p.get("is_reference_prior") else "QUALITATIVE_ABSTRACT_MATCH")
            )
            r_val = metrics.get("correlation_coefficient_r")
            if r_val is not None:
                metric_str = f"r={r_val}"
            elif ev_tier in ("THEORETICAL_BACKGROUND_NO_EFFECT_SIZE", "REFERENCE_BASELINE_PRIOR"):
                metric_str = "Theoretical background (no effect size)"
            else:
                metric_str = "Qualitative (no r reported)"
            note = p.get("agent_reasoning_note", "Relevant empirical literature.")[:55] + "..."

            lines.append(f"| {title} | {repo} | {year} | `{doi}` | `{ev_tier}` | {metric_str} | {note} |")

        lines.extend([
            "",
            "## 3. Thematic Synthesis & Epistemic Implications",
            "- **Empirical Grounding:** The identified correlations provide rigorous mathematical bounds on cognitive and behavioral drift.",
            "- **Bayesian Prior Calibration:** Retrieved effect sizes update the framework's internal priors, mitigating ungrounded LLM hallucinations.",
            "- **Epistemic Modesty:** Assertions derived from this literature are bounded by the reported sample sizes and significance thresholds.",
            "",
            "## 4. Primary References (APA Format)",
        ])

        for p in papers:
            title = p.get("title", "Untitled")
            year = p.get("year", "2024")
            repo = p.get("repository", "Academic Press")
            doi_or_url = p.get("doi_or_url") or p.get("doi", "")
            lines.append(f"- **{title}** ({year}). *{repo}*. [{doi_or_url}]({doi_or_url})")

        lines.append("")
        return "\n".join(lines)

    def ingest_academic_corpus(
        self,
        target_name: str,
        papers: List[Dict[str, Any]],
        query: Optional[str] = None,
    ) -> List[str]:
        """
        Ingest retrieved academic papers into the target's raw_data folder as third-party
        bibliographic context (never as the target's own speech).

        Each file carries `who_provenance` front matter (authorship third_party,
        speaker BIBLIOGRAPHIC_CONTEXT) and is registered in vault/source_manifest.json,
        so `who-twin sources` lists it and `who-twin revoke-source` can remove it.
        """
        from who.config import settings
        from who.utils.text_cleaner import sanitize_slug

        dirs = settings.get_target_dirs(target_name)
        dirs.raw_data_dir.mkdir(parents=True, exist_ok=True)

        def _fm_value(val: Any) -> str:
            return " ".join(str(val or "").split()).replace("---", "-")

        ingested_files: List[str] = []
        manifest_records: List[Dict[str, Any]] = []
        for idx, p in enumerate(papers, 1):
            if p.get("is_reference_prior"):
                # Hard-coded reference priors are not retrieved literature; never ingest them.
                continue
            clean_title = "".join(c for c in p.get("title", f"paper_{idx}") if c.isalnum() or c in (" ", "_", "-")).strip()
            slug_title = sanitize_slug(clean_title[:35]) or f"academic_paper_{idx}"
            file_name = f"academic_{slug_title}.md"
            file_path = dirs.raw_data_dir / file_name

            metrics = p.get("statistical_metrics", {})
            source_url = str(p.get("doi_or_url") or p.get("url") or "")
            front_matter = (
                "---\n"
                "who_provenance: trusted_v1\n"
                f"file_name: {file_name}\n"
                "source_type: academic_paper\n"
                "authorship_mode: third_party\n"
                "speaker: BIBLIOGRAPHIC_CONTEXT\n"
                f"repository: {_fm_value(p.get('repository'))}\n"
                f"doi: {_fm_value(p.get('doi'))}\n"
                f"source_url: {_fm_value(source_url)}\n"
                f"research_query: {_fm_value(query)}\n"
                "---\n\n"
            )
            content = front_matter + (
                f"# Academic Paper: {p.get('title')}\n\n"
                f"**Repository:** {p.get('repository')} | **Year:** {p.get('year')} | **DOI:** {p.get('doi')}\n"
                f"**Evidence Tier:** {p.get('evidence_type', 'QUALITATIVE_ABSTRACT_MATCH')} | **URL:** {source_url}\n\n"
                f"## Abstract\n{p.get('abstract', '')}\n\n"
                f"## Empirical & Statistical Evaluation\n"
                f"- **Correlation (r):** {metrics.get('correlation_coefficient_r', 'N/A')}\n"
                f"- **p-value:** {metrics.get('p_value', 'N/A')}\n"
                f"- **Sample Size (N):** {metrics.get('sample_size_n', 'N/A')}\n"
                f"- **Agent Reasoning:** {p.get('agent_reasoning_note', '')}\n"
            )

            try:
                file_path.write_text(content, encoding="utf-8")
                ingested_files.append(str(file_path))
                manifest_records.append({
                    "artifact_kind": "raw_document",
                    "file_name": file_name,
                    "source_url": source_url,
                    "source_type": "academic_paper",
                    "platform": str(p.get("repository") or "academic").lower(),
                    "title": str(p.get("title") or file_name),
                    "target_passages_count": 0,
                })
            except Exception as e:
                logger.warning(f"Could not write academic paper {file_path}: {e}")

        if manifest_records:
            try:
                from who.vault.source_lifecycle import SourceLifecycleManager

                SourceLifecycleManager(target_name, dirs).record_ingested_sources(manifest_records)
            except Exception as e:
                logger.warning(f"Could not register academic papers in source manifest: {e}")

        logger.info(f"Ingested {len(ingested_files)} academic papers into raw corpus for {target_name}")
        return ingested_files


# Backward Compatibility Alias
AcademicResearcher = AutonomousAcademicResearcher
