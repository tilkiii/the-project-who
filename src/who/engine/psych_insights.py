"""
Psychological and behavioral insights reporter for who??.
Generates comprehensive behavioral reports backed by target quotes AND peer-reviewed academic literature.
Incorporates Cognitive Chronomics, Graph-Driven Cognitive Dissonance, and Epistemic Manipulation Index.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from who.config import call_llm
from who.harvest.social_context_ingestor import load_cultural_signals
from who.learn.research.benchmarks import RETRACTED_CATALOG_DOIS, THEORETICAL_BACKGROUND, upgrade_weights
from who.utils.logger import get_logger

logger = get_logger("who.engine.psych_insights")


class PsychInsights:
    """Generates dual-grounded psychological and behavioral reports with innovative psychoinformatic metrics."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs

    def generate_report(self) -> Dict[str, Any]:
        """Generate behavioral insight report pairing observed target quotes with academic DOIs and psychoinformatic indicators."""
        logger.info(f"Generating behavioral insight report for {self.target_name}")

        # 1. Load academic literature & calibrated scientific weights
        lit_file = self.dirs.learned_skills_dir / "retrieved_academic_literature.json"
        literature = []
        if lit_file.exists():
            try:
                with open(lit_file, "r", encoding="utf-8") as f:
                    literature = json.load(f)
            except Exception:
                pass
        if not isinstance(literature, list):
            literature = []
        # Older runs padded this file with reference "priors" whose r/N were not in the cited papers.
        # Only genuinely retrieved records are shown or allowed as citations.
        literature = [
            lit for lit in literature
            if isinstance(lit, dict)
            and not lit.get("is_reference_prior")
            and lit.get("evidence_type") != "REFERENCE_BASELINE_PRIOR"
            and not any(bad in json.dumps(lit, ensure_ascii=False) for bad in RETRACTED_CATALOG_DOIS)
        ]

        # Load scientific weights (dynamically calibrated by Autonomous Academic Research Agent)
        weights_file = self.dirs.learned_skills_dir / "scientific_weights.json"
        global_weights_file = (
            self.dirs.base_dir.parent / "scientific_weights.json"
            if hasattr(self.dirs, "base_dir")
            else Path("profiles/scientific_weights.json")
        )

        scientific_weights_catalog: Dict[str, Any] = {}
        if weights_file.exists():
            try:
                with open(weights_file, "r", encoding="utf-8") as f:
                    scientific_weights_catalog = json.load(f)
            except Exception:
                pass
        elif global_weights_file.exists():
            try:
                with open(global_weights_file, "r", encoding="utf-8") as f:
                    scientific_weights_catalog = json.load(f)
            except Exception:
                pass

        calibrated_weights = scientific_weights_catalog.get("calibrated_weights", {}) or {}
        if calibrated_weights:
            # Stores written before 1.5.2 carry reference priors with numbers the cited papers never
            # reported; read them through the verified catalog instead (the file itself is not changed).
            calibrated_weights = upgrade_weights(
                calibrated_weights, (scientific_weights_catalog.get("meta") or {}).get("schema_version")
            )
        agent_reasoning_items = []
        for key, w in calibrated_weights.items():
            if len(agent_reasoning_items) >= 5:
                break
            if not isinstance(w, dict):
                continue
            blob = json.dumps(w, ensure_ascii=False)
            if any(bad in blob for bad in RETRACTED_CATALOG_DOIS):
                # Stale entry from an older weights store; its numbers were never in the cited paper.
                continue
            marker = w.get("behavioral_marker", "")
            trait = w.get("correlated_psychometric", "")
            raw_r = w.get("correlation_coefficient_r")
            raw_n = w.get("sample_size_total")
            raw_conf = w.get("confidence_score")
            evidence_type = w.get("evidence_type", THEORETICAL_BACKGROUND)
            legacy_prior = evidence_type == "REFERENCE_BASELINE_PRIOR"
            # Only verified published effects and effects extracted from retrieved papers carry numbers.
            show_numbers = raw_r is not None and not legacy_prior
            doi = w.get("evidence_source", "")
            doi_url = w.get("doi_url") or (f"https://doi.org/{doi.replace('DOI:', '')}" if doi.startswith("DOI:") else "")

            agent_reasoning_items.append({
                "marker": marker,
                "trait": trait,
                "r": raw_r if show_numbers else None,
                "ci_95": w.get("correlation_ci_95") if show_numbers else None,
                "confidence_pct": int(float(raw_conf) * 100) if (show_numbers and raw_conf is not None) else None,
                "doi": doi,
                "doi_url": doi_url,
                "citation": w.get("citation", ""),
                "evidence_sources": [str(x) for x in (w.get("evidence_sources") or []) if x],
                "sample_size": raw_n if show_numbers else None,
                "evidence_type": THEORETICAL_BACKGROUND if legacy_prior else evidence_type,
                "note": w.get("agent_reasoning_note", "") if not legacy_prior else "",
            })

        # 2. Load learned features (includes chronomics and epistemic manipulation index)
        features_file = self.dirs.learned_skills_dir / "features.json"
        features: Dict[str, Any] = {}
        if features_file.exists():
            try:
                with open(features_file, "r", encoding="utf-8") as f:
                    features = json.load(f)
            except Exception:
                pass

        # Also check chronomics.json if not present in features
        chronomics = features.get("chronomics", {})
        if not chronomics:
            chron_file = self.dirs.learned_skills_dir / "chronomics.json"
            if chron_file.exists():
                try:
                    with open(chron_file, "r", encoding="utf-8") as f:
                        chronomics = json.load(f)
                except Exception:
                    pass

        # Epistemic manipulation index & Public vs. Private Persona divergence
        manipulation = features.get("epistemic_manipulation_index", {})
        pub_priv = features.get("public_vs_private_divergence", {})
        cultural_signals = load_cultural_signals(self.dirs.vault_dir)

        # 3. Load graph metrics (includes cognitive dissonance clusters)
        graph_metrics_file = self.dirs.vault_dir / "graph_metrics.json"
        graph_metrics: Dict[str, Any] = {}
        if graph_metrics_file.exists():
            try:
                with open(graph_metrics_file, "r", encoding="utf-8") as f:
                    graph_metrics = json.load(f)
            except Exception:
                pass

        dissonance = graph_metrics.get("cognitive_dissonance", {})

        # 4. Read sample quotes from raw data or character.json
        character_file = self.dirs.vault_dir / "character.json"
        quotes = []
        if character_file.exists():
            try:
                with open(character_file, "r", encoding="utf-8") as f:
                    cdata = json.load(f)
                    quotes = cdata.get("postExamples", [])
            except Exception:
                pass

        epistemic = features.get("epistemic_markers", {})
        cal_ratio = epistemic.get("epistemic_calibration_ratio", 1.0)
        ttr = features.get("corpus_stats", {}).get("type_token_ratio", 0.5)

        # 5. Extract Canonical Statements without fabricating default percentages when features are absent
        # a. Chronomics
        chronomics_stmt = chronomics.get("probabilistic_statement") or (
            "Circadian Drift: No timestamped circadian feature data available yet (run 'who-twin learn' with timestamped logs)."
        )

        # b. Cognitive Dissonance (never claim 0% coherence when knowledge graph was never built)
        top_dissonance_clusters = dissonance.get("dissonance_clusters", [])
        if top_dissonance_clusters:
            first_c = top_dissonance_clusters[0]
            concepts_str = " and ".join(first_c.get("concepts", [])[:2])
            dissonance_pct = int(first_c.get("mean_dissonance_score", 0.75) * 100)
            dissonance_stmt = f"Cognitive Dissonance Cluster: Conflicting belief pattern detected between [{concepts_str}] at {dissonance_pct}% likelihood."
        elif not graph_metrics_file.exists():
            dissonance_stmt = "Cognitive Dissonance Cluster: Not yet computed (run 'who-twin build-vault' to build knowledge graph)."
        elif not dissonance:
            dissonance_stmt = (
                "Cognitive Dissonance Cluster: Not computed for this knowledge graph (legacy graph_metrics.json "
                "without dissonance analysis; rebuild with 'who-twin build-vault' to compute it)."
            )
        else:
            dissonance_stmt = dissonance.get(
                "probabilistic_statement",
                "Cognitive Dissonance Cluster: No pronounced contradiction detected across extracted graph relationships.",
            )

        # c. Epistemic Manipulation Index
        manipulation_stmt = manipulation.get("probabilistic_statement") or (
            "Epistemic Manipulation Index: Not yet computed from corpus features (run 'who-twin learn')."
        )

        # d. Public vs. Private Persona Divergence
        public_vs_private_stmt = pub_priv.get("summary") or (
            "Public vs. Private Persona: Provide both public social/web records and private dialogue logs to quantify divergence."
        )

        cultural_cue = ""
        if cultural_signals:
            top_artists = [a.get("name", "") for a in cultural_signals.get("top_artists", [])[:4] if a.get("name")]
            themes = [str(t) for t in cultural_signals.get("cultural_themes", [])[:4] if t]
            if top_artists or themes:
                cultural_cue = f"- Cultural Showcase Context (Supporting Only): artists={top_artists}, themes={themes}\n"

        system_prompt = (
            f"You are the Scientific Behavioral Intelligence Engine for {self.target_name}.\n"
            "STRICT EPISTEMIC STANDARD:\n"
            "- Ground every claim in: 1) Primary target quotes, and 2) ONLY the literature and weights listed in the prompt.\n"
            "- NEVER cite a paper, author, year, journal, DOI or URL that is not listed verbatim in the prompt.\n"
            "- NEVER state a statistic (correlation r, p-value, sample size N, effect size) unless that exact value is listed in the prompt.\n"
            "- If no literature or weights are listed, write 'No retrieved literature is available for this profile.' instead of filling the gap from memory.\n"
            "- Never assert deterministic psychological profiles.\n"
            "- Use: 'Based on observed evidence...', 'The data suggests a plausible alignment with...'\n"
            "- Do not invent percentages or confidence scores; describe confidence in words unless a number is listed in the prompt.\n"
            "- Entries marked THEORETICAL_BACKGROUND_NO_EFFECT_SIZE explain why a marker is measured; they report no effect size, so never attach a number to them.\n"
            "- Include exact psychoinformatic metrics: Circadian Epistemic Drift, Cognitive Dissonance Tensions, and Manipulation Risk Index.\n"
        )

        user_prompt = (
            f"TARGET OBSERVED SIGNALS:\n"
            f"- Epistemic Calibration Ratio: {cal_ratio}\n"
            f"- Lexical Density (TTR): {ttr}\n"
            f"- Cognitive Chronomics (Circadian Epistemic Shift): {json.dumps(chronomics.get('circadian_drift_summary', {}))}\n"
            f"- Epistemic Manipulation Index: {json.dumps(manipulation)}\n"
            f"- Graph-Driven Cognitive Dissonance Clusters: {json.dumps(top_dissonance_clusters[:2])}\n"
            f"- Public vs. Private Persona Divergence: {public_vs_private_stmt}\n"
            f"{cultural_cue}"
            f"- Primary Quotes: {json.dumps(quotes[:4])}\n\n"
            f"CANONICAL PSYCHOINFORMATIC FINDINGS:\n"
            f"- {chronomics_stmt}\n"
            f"- {dissonance_stmt}\n"
            f"- {manipulation_stmt}\n\n"
            f"REFERENCE LITERATURE (verified; r/N present only where the cited paper reports them):\n"
            f"{json.dumps(agent_reasoning_items, indent=2)}\n\n"
            f"RETRIEVED SCIENTIFIC LITERATURE:\n{json.dumps(literature[:4])}\n\n"
            "Generate a structured Behavioral Science Report containing:\n"
            "1. Cognitive Architecture & Reasoning Stance (with primary quote citations)\n"
            "2. Academic Literature Mapping & Autonomous Agent Calibration (cite only the DOIs/URLs listed above; report an r value only if it is listed above; include any 'Agent Scientific Reasoning Note' verbatim)\n"
            "3. Cognitive Chronomics & Circadian Epistemic Drift Analysis\n"
            "4. Graph-Driven Cognitive Dissonance Tensions\n"
            "5. Epistemic Manipulation & Rhetorical Dogmatism Assessment\n"
            "6. Stress & Decision Heuristics\n"
            "7. Epistemic Confidence Summary (%)\n\n"
            "Include the canonical statements verbatim under sections 3, 4, and 5 (they already start with their own label; do not repeat the label)."
        )

        try:
            report_content = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.2)
        except Exception as e:
            logger.warning(f"Psychological report LLM synthesis failed ({e}), using empirical fallback synthesis.")
            report_content = (
                f"# Scientific Behavioral Report: {self.target_name}\n\n"
                f"## 1. Cognitive Architecture & Reasoning Stance\n"
                f"Based on observed corpus signals, target exhibits epistemic calibration of {cal_ratio:.2f} and lexical density (TTR) of {ttr:.2f}.\n\n"
                f"## 2. Academic Literature Mapping & Autonomous Calibration\n"
                f"Empirical behavioral signals mapped to peer-reviewed literature.\n\n"
                f"## 3. Cognitive Chronomics & Circadian Epistemic Drift\n- {chronomics_stmt}\n\n"
                f"## 4. Graph-Driven Cognitive Dissonance Tensions\n- {dissonance_stmt}\n\n"
                f"## 5. Epistemic Manipulation & Rhetorical Dogmatism Assessment\n- {manipulation_stmt}\n"
            )

        report_content, removed_items = _strip_unverified_scholarship(report_content, agent_reasoning_items, literature)
        if removed_items:
            logger.warning(f"Removed {removed_items} unverified statistic(s)/citation(s) from the generated report.")

        # Guarantee inclusion of canonical statements and academic agent notes in final markdown
        academic_segment = ""
        if agent_reasoning_items:
            notes_lines = []
            for it in agent_reasoning_items:
                if it["r"] is not None:
                    ci = it.get("ci_95")
                    ci_txt = f", 95% CI [{ci[0]}, {ci[1]}]" if ci else ""
                    n_txt = f", N={it['sample_size']}" if it.get("sample_size") is not None else ""
                    ci_txt = f", 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
                    effect = f"Published effect: `r={float(it['r']):.2f}{ci_txt}{n_txt}`"
                else:
                    effect = "No verified effect size (theoretical basis only)"
                source = it.get("citation") or it["doi"]
                line = (
                    f"- **{it['marker']}** -> **{it['trait']}** ({effect}; Tier: `{it['evidence_type']}`)\n"
                    f"  * **Source:** {source} [{it['doi']}]({it['doi_url']})"
                )
                if it.get("note"):
                    line += f"\n  * {it['note']}"
                notes_lines.append(line)
            notes_block = "\n".join(notes_lines)
            academic_segment = (
                f"\n\n---\n\n### 📚 Reference Literature (theoretical background)\n"
                f"{notes_block}\n"
            )

        if "Reference Literature (theoretical background)" not in report_content and academic_segment:
            report_content += academic_segment

        if chronomics_stmt not in report_content and "Circadian Drift" not in report_content:
            report_content += (
                f"\n\n---\n\n### 🔬 Cognitive Chronomics & Epistemic Tension Indicators\n"
                f"- **{chronomics_stmt}**\n"
                f"- **{dissonance_stmt}**\n"
                f"- **{manipulation_stmt}**\n"
            )

        if pub_priv.get("available") and "Public vs. Private Persona" not in report_content:
            report_content += (
                f"\n\n---\n\n### 🎭 Public Persona vs. Private Dialogue Divergence\n"
                f"- **{public_vs_private_stmt}**\n"
            )

        if (
            cultural_signals
            and (
                cultural_signals.get("playlists")
                or cultural_signals.get("top_artists")
                or cultural_signals.get("visual_showcase_observations")
            )
            and "Cultural & Visual Showcase Context" not in report_content
        ):
            artists_str = ", ".join(
                a.get("name", "") for a in cultural_signals.get("top_artists", [])[:5] if a.get("name")
            ) or "None"
            themes_str = ", ".join(str(t) for t in cultural_signals.get("cultural_themes", [])[:6]) or "None"
            disclaimer = cultural_signals.get("scientific_disclaimer", "")
            report_content += (
                f"\n\n---\n\n### 🎵 Cultural & Visual Showcase Context (Supporting Signals)\n"
                f"- **Top Artists:** {artists_str}\n"
                f"- **Observable Cultural Themes:** {themes_str}\n"
            )
            if disclaimer:
                report_content += f"- *Methodological Note:* {disclaimer}\n"

        # Evidence-weighted report confidence (0.0 on empty profiles, never fixed 0.88)
        has_any_evidence = bool(quotes or features or literature or graph_metrics)
        if not has_any_evidence:
            report_confidence = 0.0
            evidence_status = "INSUFFICIENT_DATA"
        else:
            quote_part = min(0.35, len(quotes) * 0.12)
            word_cnt = float(features.get("corpus_stats", {}).get("total_words", 0)) if features else 0.0
            feat_part = min(0.25, (word_cnt / 150.0) * 0.25) if features else 0.0
            lit_part = min(0.20, len(literature) * 0.07)
            graph_part = 0.15 if graph_metrics else 0.0
            report_confidence = round(min(0.92, quote_part + feat_part + lit_part + graph_part), 2)
            evidence_status = "EVIDENCE_GROUNDED"

        return {
            "target_name": self.target_name,
            "report_markdown": report_content,
            "academic_citations": [lit.get("doi_or_url") for lit in literature[:4]],
            "observed_quotes_cited": quotes[:3],
            "chronomics_statement": chronomics_stmt,
            "dissonance_statement": dissonance_stmt,
            "manipulation_statement": manipulation_stmt,
            "public_vs_private_divergence": pub_priv,
            "public_vs_private_statement": public_vs_private_stmt,
            "cultural_signals": cultural_signals,
            "scientific_weights": _displayable_weights(calibrated_weights),
            "agent_reasoning_items": agent_reasoning_items,
            "innovative_metrics": {
                "chronomics": chronomics,
                "cognitive_dissonance": dissonance,
                "epistemic_manipulation": manipulation,
                "public_vs_private_divergence": pub_priv,
            },
            "evidence_status": evidence_status,
            "confidence_score": report_confidence,
            "unverified_items_removed": removed_items,
        }


def _displayable_weights(calibrated_weights: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Weights safe to show: retracted-DOI entries dropped, numbers kept only where they are verified."""
    out: List[Dict[str, Any]] = []
    for w in calibrated_weights.values():
        if not isinstance(w, dict):
            continue
        if any(bad in json.dumps(w, ensure_ascii=False) for bad in RETRACTED_CATALOG_DOIS):
            continue
        item = dict(w)
        if item.get("evidence_type") == "REFERENCE_BASELINE_PRIOR":
            # Legacy prior from an old weights store: its numbers were never in the cited paper.
            item.update({
                "correlation_coefficient_r": None,
                "sample_size_total": None,
                "confidence_score": None,
                "agent_reasoning_note": "",
                "evidence_type": THEORETICAL_BACKGROUND,
            })
        out.append(item)
    return out


_R_VALUE_RE = re.compile(r"\$?\s*\br\s*=\s*\$?\s*(-?\d*\.\d+)\s*\$?")
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\)\]\"'>,;]+", re.IGNORECASE)


def _strip_unverified_scholarship(
    text: str,
    weight_items: List[Dict[str, Any]],
    literature: List[Dict[str, Any]],
) -> Tuple[str, int]:
    """
    Remove correlation coefficients and DOIs that do not come from retrieved literature / calibrated weights.
    The report may only repeat statistics and citations the research pipeline actually retrieved.
    """
    allowed_r = set()
    allowed_doi = set()
    for it in weight_items:
        if isinstance(it.get("r"), (int, float)):
            allowed_r.add(round(float(it["r"]), 2))
        for key in ("doi", "doi_url", "evidence_sources"):
            for m in _DOI_RE.findall(str(it.get(key) or "")):
                allowed_doi.add(m.lower().rstrip("."))
    for lit in literature:
        blob = json.dumps(lit, ensure_ascii=False)
        for m in _DOI_RE.findall(blob):
            allowed_doi.add(m.lower().rstrip("."))
        for key in ("correlation_coefficient_r", "r", "effect_size_r"):
            val = lit.get(key) if isinstance(lit, dict) else None
            if isinstance(val, (int, float)):
                allowed_r.add(round(float(val), 2))

    removed = 0

    def _r_sub(m: "re.Match[str]") -> str:
        nonlocal removed
        try:
            val = round(float(m.group(1)), 2)
        except ValueError:
            return m.group(0)
        if val in allowed_r:
            return m.group(0)
        removed += 1
        return "[unverified statistic removed]"

    def _doi_sub(m: "re.Match[str]") -> str:
        nonlocal removed
        if m.group(0).lower().rstrip(".") in allowed_doi:
            return m.group(0)
        removed += 1
        return "[unverified citation removed]"

    text = _R_VALUE_RE.sub(_r_sub, text)
    text = _DOI_RE.sub(_doi_sub, text)
    return text, removed
