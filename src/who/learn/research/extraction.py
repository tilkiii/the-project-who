"""Statistic extraction from paper text (explicit regex, LLM and heuristic paths)."""

from __future__ import annotations

import datetime
import json
import re
from datetime import timezone
from typing import Any, Dict, List, Optional, Tuple

from who.config import call_llm
from who.utils.logger import get_logger

logger = get_logger("who.learn.autonomous_researcher")


class MetricExtractionMixin:
    """Extraction of correlation statistics from papers and linking findings to papers."""

    @staticmethod
    def _normalize_p(val: Any) -> str:
        """Canonical form of a p-value string for equality checks ('p < .001' == '<0.001')."""
        txt = str(val).lower().replace("p", "").replace(" ", "")
        txt = re.sub(r"(?<![0-9])\.", "0.", txt).lstrip("=")
        return txt

    @staticmethod
    def _extract_explicit_stats_with_status(text: str) -> Dict[str, Any]:
        """
        Extract explicitly reported r, p-value, and sample size N with ambiguity/multi-study guard.
        If multiple distinct r/N values or distinct study labels with cross-sentence (r, N) appear,
        mark pairing_status='NEEDS_REVIEW' and omit ambiguous numeric pooling.
        """
        if not text:
            return {"r": None, "p": None, "n": None, "pairing_status": "INCOMPLETE"}

        r_pat = re.compile(r"(?<![A-Za-z0-9_])[rR]\s*=\s*([+-]?(?:0?\.\d+|1(?:\.0+)?|0))(?![A-Za-z0-9_])")
        p_pat = re.compile(r"(?<![A-Za-z0-9_])[pP]\s*([<=])\s*([0-9]+(?:\.[0-9]+)?)")
        n_patterns = [
            re.compile(r"(?<![A-Za-z0-9_])[nN]\s*=\s*([0-9][0-9,]*)"),
            re.compile(r"([0-9][0-9,]*)\s+(?:participants|subjects|individuals|users|tweets|posts)\b", re.IGNORECASE),
            re.compile(r"sample\s*(?:of|size\s*(?:of|:)?)\s*([0-9][0-9,]*)", re.IGNORECASE),
        ]

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()] or [text]
        r_hits: List[Tuple[int, float]] = []
        n_hits: List[Tuple[int, int]] = []

        for s_idx, sent in enumerate(sentences):
            for m_r in r_pat.finditer(sent):
                try:
                    cand_r = float(m_r.group(1))
                    if -1.0 <= cand_r <= 1.0:
                        r_hits.append((s_idx, cand_r))
                except ValueError:
                    continue

            sent_n_found: Optional[int] = None
            for pat in n_patterns:
                for m_n in pat.finditer(sent):
                    try:
                        cand_n = int(m_n.group(1).replace(",", ""))
                        if cand_n >= 1:
                            n_hits.append((s_idx, cand_n))
                            if sent_n_found is None:
                                sent_n_found = cand_n
                    except ValueError:
                        continue
                if sent_n_found is not None:
                    break

        p_val: Optional[str] = None
        p_match = p_pat.search(text)
        if p_match:
            p_val = f"p {p_match.group(1)} {p_match.group(2)}"

        distinct_r = {round(val, 6) for _, val in r_hits}
        distinct_n = {val for _, val in n_hits}
        study_labels = {
            m.group(1).lower()
            for m in re.finditer(r"\b(?:study|experiment|deney|çalışma)\s*([1-9]|[a-c])\b", text, re.IGNORECASE)
        }

        if len(distinct_r) > 1 or len(distinct_n) > 1:
            return {"r": None, "p": p_val, "n": None, "pairing_status": "NEEDS_REVIEW"}

        r_val = r_hits[0][1] if r_hits else None
        n_val = n_hits[0][1] if n_hits else None
        if len(study_labels) >= 2 and r_hits and n_hits and r_hits[0][0] != n_hits[0][0]:
            return {"r": None, "p": p_val, "n": None, "pairing_status": "NEEDS_REVIEW"}

        status = "PAIRED" if (r_val is not None and n_val is not None) else "INCOMPLETE"
        return {"r": r_val, "p": p_val, "n": n_val, "pairing_status": status}

    @classmethod
    def _extract_explicit_stats_from_text(cls, text: str) -> Tuple[Optional[float], Optional[str], Optional[int]]:
        """Extract ONLY explicitly reported r, p-value, and sample size N from paper text."""
        stats = cls._extract_explicit_stats_with_status(text)
        return stats["r"], stats["p"], stats["n"]

    def extract_metrics_from_papers(
        self,
        papers: List[Dict[str, Any]],
        anomalies: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Use structured LLM extraction and regex synthesis to parse explicitly reported
        correlation coefficients (r), significance levels (p), and sample sizes (N),
        strictly separating quantitative empirical extractions from qualitative matches
        and reference baseline priors.
        """
        extracted_findings: List[Dict[str, Any]] = []

        # Map markers to primary academic contexts
        marker_map = {a["marker"]: a for a in anomalies}

        for paper in papers:
            title = paper.get("title", "")
            abstract = paper.get("abstract", "")
            doi = paper.get("doi") or paper.get("doi_or_url") or ""
            doi_url = paper.get("doi_or_url", "")
            query = paper.get("query_matched", "")

            # Match to corresponding behavioral marker
            matched_marker = "baseline_linguistic_inquiry"
            matched_phenomenon = "Empirical linguistic modeling"
            for m_key, a_info in marker_map.items():
                if any(kw.lower() in (title + " " + query).lower() for kw in a_info.get("academic_keywords", [])):
                    matched_marker = m_key
                    matched_phenomenon = a_info.get("phenomenon", "")
                    break

            if paper.get("is_reference_prior") or paper.get("evidence_type") in (
                "REFERENCE_BASELINE_PRIOR",
                "THEORETICAL_BACKGROUND_NO_EFFECT_SIZE",
                "VERIFIED_PUBLISHED_EFFECT",
            ):
                # Reference-catalog entries are background, not retrieved findings: never turn them into
                # findings with r / N (they live in the weights catalog with their verified values).
                continue

            # 1. Attempt structured LLM extraction (verified against source text)
            findings = self._llm_metric_extraction(
                paper_title=title,
                paper_abstract=abstract,
                behavioral_marker=matched_marker,
                phenomenon=matched_phenomenon,
                doi=doi,
                doi_url=doi_url,
            )

            # 2. Deterministic regex synthesis (never fabricates r or N)
            if not findings:
                findings = self._heuristic_metric_extraction(
                    paper_title=title,
                    paper_abstract=abstract,
                    behavioral_marker=matched_marker,
                    doi=doi,
                    doi_url=doi_url,
                )

            extracted_findings.extend(findings)

        return extracted_findings

    @staticmethod
    def _normalize_paper_id(val: Any) -> str:
        """Normalize DOI or repository URL into a canonical lowercase paper identifier."""
        s = str(val or "").strip().lower()
        if not s:
            return ""
        for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
            if s.startswith(prefix):
                s = s[len(prefix):].strip()
        return s.rstrip("/")

    @classmethod
    def _finding_matches_paper(cls, paper: Dict[str, Any], finding: Dict[str, Any]) -> bool:
        """Strict paper-to-finding provenance check by canonical DOI/URL ID or exact normalized title."""
        p_id = cls._normalize_paper_id(paper.get("doi")) or cls._normalize_paper_id(paper.get("doi_or_url"))
        f_id = cls._normalize_paper_id(finding.get("evidence_source")) or cls._normalize_paper_id(finding.get("doi_url"))
        if p_id and f_id:
            return p_id == f_id
        p_title = " ".join(str(paper.get("title") or "").strip().lower().split())
        f_title = " ".join(str(finding.get("paper_title") or "").strip().lower().split())
        return bool(p_title and f_title and p_title == f_title)

    @classmethod
    def _attach_findings_to_papers(cls, papers: List[Dict[str, Any]], findings: List[Dict[str, Any]]) -> None:
        """Attach each statistical finding strictly to the paper it was extracted from."""
        for p in papers:
            for f in findings:
                if cls._finding_matches_paper(p, f):
                    if f.get("correlation_coefficient_r") is not None or f.get("sample_size_n") is not None:
                        p["statistical_metrics"] = {
                            "correlation_coefficient_r": f.get("correlation_coefficient_r"),
                            "p_value": f.get("p_value"),
                            "sample_size_n": f.get("sample_size_n"),
                            "confidence_score": f.get("confidence_score"),
                            "evidence_type": f.get("evidence_type", "QUALITATIVE_ABSTRACT_MATCH"),
                        }
                    p["evidence_type"] = f.get("evidence_type", "QUALITATIVE_ABSTRACT_MATCH")
                    p["agent_reasoning_note"] = f.get("agent_reasoning_note")
                    break

    def _llm_metric_extraction(
        self,
        paper_title: str,
        paper_abstract: str,
        behavioral_marker: str,
        phenomenon: str,
        doi: str,
        doi_url: str,
    ) -> List[Dict[str, Any]]:
        """Prompt configured LLM for statistical extraction, verifying extracted numbers against source text."""
        stats_info = self._extract_explicit_stats_with_status(f"{paper_title} {paper_abstract}")
        if stats_info["pairing_status"] == "NEEDS_REVIEW":
            return []
        text_r, text_p, text_n = stats_info["r"], stats_info["p"], stats_info["n"]

        system_prompt = (
            "You are the Lead Psychoinformatics Meta-Analyst for who?? framework.\n"
            "Your task is to analyze the provided academic title and abstract and extract ONLY statistics "
            "explicitly reported in the text.\n"
            "STRICT EPISTEMIC STANDARD:\n"
            "- NEVER invent or guess correlation_coefficient_r, p_value, or sample_size_n.\n"
            "- If r, p, or N are NOT explicitly written in the abstract, return null for those fields and set "
            'evidence_type to "QUALITATIVE_ABSTRACT_MATCH".\n'
            "- Formulate 'Agent Scientific Reasoning Note' in clear, concise English.\n"
            "- Return a valid JSON array matching the requested schema.\n"
        )

        user_prompt = (
            f"PAPER TITLE: {paper_title}\n"
            f"PAPER ABSTRACT: {paper_abstract[:1400]}\n"
            f"BEHAVIORAL MARKER UNDER STUDY: {behavioral_marker} ({phenomenon})\n"
            f"EVIDENCE DOI: {doi}\n\n"
            "Return ONLY a JSON array with one object matching this structure:\n"
            "[\n"
            "  {\n"
            f'    "behavioral_marker": "{behavioral_marker}",\n'
            '    "correlated_psychometric": "e.g. Neuroticism | Cognitive Closure | Social Cohesion",\n'
            '    "correlation_coefficient_r": 0.38 or null,\n'
            '    "p_value": "< 0.001" or null,\n'
            '    "sample_size_n": 1450 or null,\n'
            '    "evidence_type": "QUANTITATIVE_EXTRACTED" or "QUALITATIVE_ABSTRACT_MATCH",\n'
            '    "methodology": "e.g. Longitudinal digital phenotyping",\n'
            '    "confidence_score": 0.88,\n'
            f'    "evidence_source": "{doi}",\n'
            f'    "doi_url": "{doi_url}",\n'
            '    "agent_reasoning_note": "Agent Scientific Reasoning Note: ..."\n'
            "  }\n"
            "]"
        )

        try:
            raw_response = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.1)
            json_match = re.search(r"\[\s*\{.*\}\s*\]", raw_response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
                if isinstance(parsed, list) and len(parsed) > 0:
                    sanitized_items = []
                    for item in parsed:
                        if not isinstance(item, dict):
                            continue

                        # Strict grounding: the source text is the only authority for r, N and p.
                        # The model may only echo them; any disagreement is flagged and the
                        # finding is excluded from weight updates (NEEDS_REVIEW).
                        mismatches: List[str] = []
                        raw_r = item.get("correlation_coefficient_r")
                        if text_r is None:
                            item["correlation_coefficient_r"] = None
                        else:
                            if raw_r is not None:
                                try:
                                    if abs(float(raw_r) - float(text_r)) > 0.005:
                                        mismatches.append("r")
                                except (ValueError, TypeError):
                                    mismatches.append("r")
                            item["correlation_coefficient_r"] = round(text_r, 2)

                        raw_n = item.get("sample_size_n")
                        if text_n is None or text_n < 10:
                            item["sample_size_n"] = None
                        else:
                            if raw_n is not None:
                                try:
                                    if int(raw_n) != int(text_n):
                                        mismatches.append("N")
                                except (ValueError, TypeError):
                                    mismatches.append("N")
                            item["sample_size_n"] = text_n

                        raw_p = item.get("p_value")
                        if raw_p and text_p is not None and self._normalize_p(raw_p) != self._normalize_p(text_p):
                            mismatches.append("p")
                        item["p_value"] = text_p

                        has_r = item["correlation_coefficient_r"] is not None
                        has_valid_n = item["sample_size_n"] is not None and item["sample_size_n"] >= 10
                        item["evidence_type"] = "QUANTITATIVE_EXTRACTED" if has_r else "QUALITATIVE_ABSTRACT_MATCH"
                        item["verification_status"] = "NEEDS_REVIEW" if mismatches else "SOURCE_VERIFIED"
                        item["source_mismatch_fields"] = mismatches
                        item["eligible_for_bayesian_update"] = bool(has_r and has_valid_n and not mismatches)

                        raw_conf = item.get("confidence_score")
                        default_conf = 0.85 if (has_r and has_valid_n) else (0.55 if has_r else 0.40)
                        try:
                            model_conf = float(raw_conf) if raw_conf is not None else default_conf
                        except (ValueError, TypeError):
                            model_conf = default_conf
                        # Model-reported confidence can lower, never raise, the deterministic default.
                        item["confidence_score"] = max(0.0, min(model_conf, default_conf))
                        if mismatches:
                            item["confidence_score"] = min(item["confidence_score"], 0.30)
                        if not has_r:
                            item["confidence_score"] = min(float(item["confidence_score"]), 0.45)

                        note_txt = str(item.get("agent_reasoning_note") or "").strip()
                        if "Agent Scientific Reasoning Note" not in note_txt:
                            note_txt = (
                                f"Agent Scientific Reasoning Note: '{paper_title[:80]}' "
                                f"({item['evidence_type']}): {note_txt}".strip()
                            )
                        item["agent_reasoning_note"] = note_txt
                        item["paper_title"] = paper_title
                        item["evidence_source"] = doi
                        item["doi_url"] = doi_url or (f"https://doi.org/{doi.replace('DOI:', '')}" if doi.startswith("DOI:") else "")
                        item["extracted_at"] = datetime.datetime.now(timezone.utc).isoformat()
                        sanitized_items.append(item)
                    if sanitized_items:
                        return sanitized_items
        except Exception as e:
            logger.debug(f"LLM statistical metric parsing note: {e}")

        return []

    def _heuristic_metric_extraction(
        self,
        paper_title: str,
        paper_abstract: str,
        behavioral_marker: str,
        doi: str,
        doi_url: str,
    ) -> List[Dict[str, Any]]:
        """Fallback extraction using strict explicit regex parsing (never invents r or N)."""
        stats_info = self._extract_explicit_stats_with_status(f"{paper_title} {paper_abstract}")
        r_val, p_val, n_val = stats_info["r"], stats_info["p"], stats_info["n"]
        pairing_status = stats_info["pairing_status"]

        trait_labels = {
            "high_pronoun_density_I": "Neuroticism & Self-Attentional Bias",
            "high_pronoun_density_we": "Collective Orientation & Social Integration",
            "epistemic_overconfidence_dogmatism": "Cognitive Closure & Dogmatic Rigidity",
            "high_epistemic_doubt_calibration": "Analytical Reflection & Epistemic Calibration",
            "circadian_cognitive_drift_night": "Nocturnal Executive Control Relaxation",
            "epistemic_gaslighting_dogmatism": "Rhetorical Dominance & Dogmatic Invariance",
            "elevated_critical_affect": "Hostile Attribution & Negative Emotionality",
            "machiavellian_strategic_orientation": "Strategic Utility & Tactical Machiavellianism",
            "altruistic_cooperative_orientation": "Prosocial Altruism & Cooperative Integrity",
            "high_need_for_cognitive_closure": "Need for Cognitive Closure & Decisional Urgency",
            "high_ambiguity_exploration_tolerance": "Epistemic Curiosity & Openness to Nuance",
            "heightened_loss_aversion_threat_vigilance": "Prospect Theory & Threat Vigilance",
            "opportunity_oriented_risk_tolerance": "Asymmetric Opportunity & Risk Orientation",
            "affective_volatility_reactivity": "Affective Volatility & Emotional Surge",
            "high_stoic_emotional_regulation": "Emotion Regulation & Stoic Equanimity",
            "moral_foundation_individual_fairness": "Moral Foundations: Individualizing Fairness/Care",
            "moral_foundation_binding_institutional_loyalty": "Moral Foundations: Binding Authority/Loyalty",
        }
        default_trait = trait_labels.get(behavioral_marker, "Analytical Systematization")
        resolved_doi_url = doi_url or (f"https://doi.org/{doi.replace('DOI:', '')}" if doi.startswith("DOI:") else "")

        if pairing_status == "NEEDS_REVIEW":
            evidence_type = "NEEDS_REVIEW"
            eligible = False
            final_r = None
            sample_size_n = None
            confidence = 0.35
            reasoning = (
                f"Agent Scientific Reasoning Note [Needs Review]: '{paper_title[:80]}' contains multiple "
                f"or cross-sentence correlation/sample-size reports that cannot be deterministically paired; "
                f"excluded from automated Bayesian pooling."
            )
        elif r_val is not None:
            has_valid_n = n_val is not None and n_val >= 10
            sample_size_n = n_val if has_valid_n else None
            final_r = round(r_val, 2)
            evidence_type = "QUANTITATIVE_EXTRACTED"
            eligible = has_valid_n
            confidence = round(min(0.96, 0.65 + (min(n_val, 4000) / 4000.0) * 0.25), 2) if has_valid_n else 0.55
            n_desc = f"N={sample_size_n}" if has_valid_n else "N not reported"
            p_desc = f", {p_val}" if p_val else ""
            reasoning = (
                f"Agent Scientific Reasoning Note [Quantitative Extracted]: In '{paper_title[:80]}' "
                f"({n_desc}), reported correlation r={final_r}{p_desc} mapped to '{default_trait}' "
                f"(Methodological confidence: {int(confidence * 100)}%)."
            )
        else:
            evidence_type = "QUALITATIVE_ABSTRACT_MATCH"
            eligible = False
            final_r = None
            sample_size_n = n_val if (n_val is not None and n_val >= 10) else None
            confidence = 0.40
            reasoning = (
                f"Agent Scientific Reasoning Note [Qualitative Match]: '{paper_title[:80]}' was retrieved as "
                f"conceptual background for '{behavioral_marker}', but no explicit correlation coefficient (r) "
                f"was reported in the abstract; reference baseline priors were NOT attributed to this paper."
            )

        return [{
            "behavioral_marker": behavioral_marker,
            "correlated_psychometric": default_trait,
            "correlation_coefficient_r": final_r,
            "p_value": p_val,
            "sample_size_n": sample_size_n,
            "pairing_status": pairing_status,
            "evidence_type": evidence_type,
            "eligible_for_bayesian_update": eligible,
            "methodology": "Empirical computational corpus analysis and psychometric assessment",
            "confidence_score": confidence,
            "evidence_source": doi,
            "doi_url": resolved_doi_url,
            "agent_reasoning_note": reasoning,
            "paper_title": paper_title,
            "extracted_at": datetime.datetime.now(timezone.utc).isoformat(),
        }]
