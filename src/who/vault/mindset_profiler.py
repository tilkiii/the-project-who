"""
Mindset and persona synthesis.
Generates structured persona character configurations, mindset summaries,
and calibrated evidence reports.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from who import __version__
from who.config import ProfileSlugCollisionError
from who.harvest.social_context_ingestor import load_cultural_signals
from who.utils.logger import get_logger
from who.utils.text_cleaner import is_boilerplate_or_junk

logger = get_logger("who.vault.mindset")


class MindsetProfiler:
    """Combines graph metrics, vector quotes, and learned skills into cognitive twin artifacts."""

    def __init__(self, target_name: str, vault_dir: Optional[Path] = None):
        self.target_name = target_name
        self.vault_dir = vault_dir

    def build_profile(
        self,
        mapping_skill: Dict[str, Any],
        graph_metrics: Dict[str, Any],
        sample_quotes: List[str],
        features: Optional[Dict[str, Any]] = None,
        preserve_existing_quotes: bool = False,
    ) -> Dict[str, Any]:
        """Synthesize character.json, mindset_summary.md, and evidence reports."""
        logger.info(f"Synthesizing cognitive digital twin mindset profile for {self.target_name}.")

        # Load features early so persona style adapts cleanly to dialogue vs formal essay cadence
        if features is None and self.vault_dir:
            f_file = self.vault_dir.parent / "learned_skills" / "features.json"
            if f_file.exists():
                try:
                    with open(f_file, "r", encoding="utf-8") as f:
                        features = json.load(f)
                except Exception:
                    pass

        behavioral = mapping_skill.get("behavioral_profile", {})
        cog_style = behavioral.get("cognitive_style", "Empirical")
        social = behavioral.get("social_orientation", "Balanced")
        cal_ratio = behavioral.get("calibration_ratio", 1.0)
        rules = mapping_skill.get("generation_rules", [])

        # Top concepts from graph metrics & real target quotes (never interlocutor or metadata lines)
        top_concepts = [c.get("node") for c in graph_metrics.get("top_influential_concepts", [])[:6] if c.get("node") != self.target_name]
        cleaned_quotes: List[str] = []
        for raw_q in sample_quotes:
            q = (raw_q or "").strip()
            if not q or q.startswith("---") or q.lower().startswith(("file_name:", "source_type:", "source_url:", "title:")):
                continue
            if "[INTERLOCUTOR_CONTEXT]" in q.upper():
                continue
            q = re.sub(r"^(?:\[[^\]]+\]\s*)*\[TARGET_PRIMARY\]:\s*", "", q).strip()
            if len(q) > 20 and not is_boilerplate_or_junk(q) and q not in cleaned_quotes:
                cleaned_quotes.append(q)
            if len(cleaned_quotes) >= 8:
                break

        f_dict = features if isinstance(features, dict) else {}
        pub_priv = f_dict.get("public_vs_private_divergence", {}) or {}
        priv_metrics = pub_priv.get("private_metrics", {}) or {}
        priv_words = int(pub_priv.get("private_word_count") or 0)
        priv_sent_len = float(priv_metrics.get("avg_sentence_length") or 0.0)
        corpus_stats = f_dict.get("corpus_stats", {}) or {}
        overall_sent_len = float(corpus_stats.get("avg_sentence_length") or 0.0)
        rhet = f_dict.get("rhetorical_syntax", {}) or {}
        intensity_ratio = float(rhet.get("intensity_ratio") or 0.0)

        quote_lens = sorted(len(q.split()) for q in cleaned_quotes)
        med_quote_len = quote_lens[len(quote_lens) // 2] if quote_lens else 0
        lowercase_quote_ratio = (
            sum(1 for q in cleaned_quotes if q and q[0].islower()) / len(cleaned_quotes)
            if cleaned_quotes else 0.0
        )
        is_casual_dialogue = bool(
            (priv_words >= 15 and 0.0 < priv_sent_len <= 12.0)
            or (0.0 < overall_sent_len <= 10.0 and intensity_ratio < 5.0 and len(cleaned_quotes) >= 3)
            or (len(cleaned_quotes) >= 3 and 0 < med_quote_len <= 11 and lowercase_quote_ratio >= 0.5)
        )

        if is_casual_dialogue:
            style_block = {
                "all": [
                    "informal",
                    "casual",
                    "gündelik / samimi",
                    cog_style.lower(),
                ],
                "chat": [
                    "kısa mesaj",
                    "samimi",
                    "doğal sohbet tonu",
                ],
                "post": [
                    "concise",
                    "conversational",
                    "unforced",
                ],
            }
            adjectives_list = ["casual", "conversational", "direct", "calibrated"]
        else:
            style_block = {
                "all": [
                    "probabilistic framing",
                    "evidence-grounded citations",
                    "epistemic humility",
                    cog_style.lower(),
                ],
                "chat": [
                    "direct",
                    "analytical",
                    "unambiguous",
                ],
                "post": [
                    "concise",
                    "substantive",
                    "evidential",
                ],
            }
            adjectives_list = [
                "probabilistic",
                "evidence-based",
                "calibrated",
                "analytical",
                "systematic",
            ]

        sample_reply = (
            cleaned_quotes[0][:240]
            if (is_casual_dialogue and cleaned_quotes)
            else (
                f'Based on documented corpus statements: "{cleaned_quotes[0][:240]}"'
                if cleaned_quotes
                else f"Observed corpus focuses on {top_concepts[0] if top_concepts else 'evidence-grounded evaluation'} (limited primary sample)."
            )
        )

        # 1. Generate ElizaOS Compliant character.json
        character_data = {
            "name": self.target_name,
            "clients": ["cli"],
            "modelProvider": "openai",
            "settings": {
                "secrets": {},
                "voice": {"model": "en_US-male-medium"}
            },
            "bio": [
                f"Probabilistic digital twin of {self.target_name}.",
                f"Exhibits observed reasoning pattern: {cog_style} with {social} orientation.",
                "Frames all complex assertions with quantified uncertainty and primary evidence citations.",
            ],
            "lore": [
                f"Analyzed across primary corpus documents, extracted quotes, and dialogue records.",
                f"Core intellectual anchors: {', '.join(top_concepts) if top_concepts else 'empirical systems'}.",
                f"Linguistic calibration ratio: {cal_ratio}.",
            ],
            "messageExamples": [
                [
                    {"user": "{{user1}}", "content": {"text": f"What is your view on {top_concepts[0] if top_concepts else 'this concept'}?"}},
                    {
                        "user": self.target_name,
                        "content": {
                            "text": sample_reply
                        }
                    }
                ]
            ],
            "postExamples": cleaned_quotes,
            "topics": top_concepts or ["systems", "research", "methodology"],
            "style": style_block,
            "adjectives": adjectives_list,
        }

        # 2. Generate mindset_summary.md
        mindset_markdown = self._generate_mindset_summary(
            cog_style=cog_style,
            social=social,
            cal_ratio=cal_ratio,
            top_concepts=top_concepts,
            rules=rules,
            sample_quotes=sample_quotes,
            features=features,
            graph_metrics=graph_metrics,
        )

        # 3. Generate cognitive_evidence_report.md
        evidence_report = self._generate_evidence_report(
            mapping_skill=mapping_skill,
            graph_metrics=graph_metrics,
            sample_quotes=sample_quotes,
        )

        # 4. Generate profile_confidence_report.md
        confidence_report = self._generate_confidence_report(
            sample_quotes=sample_quotes,
            graph_metrics=graph_metrics,
            cal_ratio=cal_ratio,
        )

        # Persist all files (protect tracked Target X demo profile from accidental writes)
        if self.vault_dir:
            import os
            vault_path = Path(self.vault_dir)
            is_demo_write_locked = (
                vault_path.parent.name == "target_x"
                and (vault_path.parent / "raw_data" / "systems_doctrine.md").exists()
                and os.getenv("WHO_ALLOW_DEMO_WRITE", "").strip().lower() not in ("1", "true", "yes")
            )
            if is_demo_write_locked:
                raise ProfileSlugCollisionError(
                    "Refusing to overwrite tracked read-only 'Target X' demo vault artifacts. "
                    "Use a distinct target name or set WHO_ALLOW_DEMO_WRITE=1."
                )
            self.vault_dir.mkdir(parents=True, exist_ok=True)
            # Only reuse previous postExamples when caller explicitly opts in and no fresh quotes were supplied
            existing_char_file = self.vault_dir / "character.json"
            if preserve_existing_quotes and not cleaned_quotes and existing_char_file.exists():
                try:
                    with open(existing_char_file, "r", encoding="utf-8") as f:
                        existing_char = json.load(f)
                    existing_examples = existing_char.get("postExamples", [])
                    if len(existing_examples) > 3 and len(existing_examples[0]) > 60:
                        character_data["postExamples"] = existing_examples
                        logger.info(f"Preserved {len(existing_examples)} existing postExamples from corpus.")
                except Exception:
                    pass
            with open(self.vault_dir / "character.json", "w", encoding="utf-8") as f:
                json.dump(character_data, f, indent=2, ensure_ascii=False)

            with open(self.vault_dir / "mindset_summary.md", "w", encoding="utf-8") as f:
                f.write(mindset_markdown)

            with open(self.vault_dir / "cognitive_evidence_report.md", "w", encoding="utf-8") as f:
                f.write(evidence_report)

            with open(self.vault_dir / "profile_confidence_report.md", "w", encoding="utf-8") as f:
                f.write(confidence_report)

            logger.info("Saved character.json, mindset_summary.md, cognitive_evidence_report.md, and profile_confidence_report.md.")

        return {
            "character": character_data,
            "mindset_summary": mindset_markdown,
            "cognitive_evidence_report": evidence_report,
            "profile_confidence_report": confidence_report,
        }

    def _generate_mindset_summary(
        self,
        cog_style: str,
        social: str,
        cal_ratio: float,
        top_concepts: List[str],
        rules: List[str],
        sample_quotes: List[str],
        features: Optional[Dict[str, Any]] = None,
        graph_metrics: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Construct structured mindset_summary.md adhering strictly to probabilistic epistemology."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        quotes_block = "\n".join(f"> \"{q}\"" for q in sample_quotes[:5]) if sample_quotes else "> [Analysis derived from structured corpus]"
        concepts_block = "\n".join(f"- **{c}** (High GDS Graph Influence)" for c in top_concepts) or "- Core domain principles"
        rules_block = "\n".join(f"- {r}" for r in rules)

        features = features or {}
        graph_metrics = graph_metrics or {}

        # 1. Cognitive Chronomics
        chronomics = features.get("chronomics", {})
        chron_drift = chronomics.get("circadian_drift_summary", {})
        chron_decay = chron_drift.get("epistemic_filter_decay_pct", 0.0)
        chron_lex = chron_drift.get("lexical_diversity_decay_pct", 0.0)
        chron_stmt = chronomics.get("probabilistic_statement") or (
            "Circadian Drift: No timestamped circadian feature data available yet (run 'who learn' with timestamped logs)."
        )

        # 2. Cognitive Dissonance
        dissonance = graph_metrics.get("cognitive_dissonance", {})
        dissonance_clusters = dissonance.get("dissonance_clusters", [])
        if dissonance_clusters:
            first_c = dissonance_clusters[0]
            concepts_str = " and ".join(first_c.get("concepts", [])[:2])
            dissonance_pct = int(first_c.get("mean_dissonance_score", 0.75) * 100)
            dissonance_stmt = f"Cognitive Dissonance Cluster: Conflicting belief pattern detected between [{concepts_str}] at {dissonance_pct}% likelihood."
            clusters_block = "\n".join(
                f"- **Cluster #{c.get('cluster_id')}:** [{', '.join(c.get('concepts', []))}] (Dissonance Score: {int(c.get('mean_dissonance_score', 0) * 100)}%, Focus: {c.get('primary_conflict', '')})"
                for c in dissonance_clusters[:3]
            )
        else:
            dissonance_stmt = dissonance.get(
                "probabilistic_statement",
                "Cognitive Dissonance Cluster: No pronounced contradiction detected; conceptual coherence is high (0% dissonance).",
            )
            clusters_block = "- No pronounced contradiction clusters detected (high conceptual coherence)."

        # 3. Epistemic Manipulation Index
        manipulation = features.get("epistemic_manipulation_index", {})
        manip_score_pct = manipulation.get("score_pct", "N/A")
        manip_tier = manipulation.get("risk_tier", "NOT_COMPUTED")
        manip_dogmatic = manipulation.get("dogmatic_density_per_k", 0.0)
        manip_evidence = manipulation.get("evidence_density_per_k", 0.0)
        manip_stmt = manipulation.get("probabilistic_statement") or (
            "Epistemic Manipulation Index: Not yet computed from corpus features (run 'who learn')."
        )

        # 4. Public vs. Private Persona Divergence & Supporting Cultural Context
        pub_priv = features.get("public_vs_private_divergence", {})
        pub_priv_line = ""
        if pub_priv.get("available"):
            pub_priv_line = f"\n- **Public vs. Private Persona Divergence:** {pub_priv.get('summary')}"

        cultural_signals = load_cultural_signals(self.vault_dir)
        cultural_section = ""
        if cultural_signals and (
            cultural_signals.get("playlists") or cultural_signals.get("visual_showcase_observations")
        ):
            artists_str = ", ".join(
                a.get("name", "") for a in cultural_signals.get("top_artists", [])[:6] if a.get("name")
            ) or "None extracted"
            genres_str = ", ".join(
                g.get("name", "") for g in cultural_signals.get("top_genres", [])[:5] if g.get("name")
            ) or "None specified"
            themes_str = ", ".join(
                str(t) for t in cultural_signals.get("cultural_themes", [])[:8] if t
            ) or "None observed"
            pl_count = len(cultural_signals.get("playlists", []))
            vis_obs = cultural_signals.get("visual_showcase_observations", [])
            vis_lines = "\n".join(
                f"- **[{obs.get('platform', 'social')}] {obs.get('file_name', '')}:** "
                f"Themes: {', '.join(obs.get('observed_themes', [])) or 'N/A'} | "
                f"Presentation: {obs.get('presentation_style', 'N/A')}"
                for obs in vis_obs[:5]
            )
            disclaimer = cultural_signals.get("scientific_disclaimer", "")
            cultural_section = (
                f"\n---\n\n"
                f"## 9. Cultural & Visual Showcase Context (Supporting Signals)\n"
                f"- **Playlists Ingested:** `{pl_count}` (`{cultural_signals.get('total_tracks_analyzed', 0)}` tracks isolated from speech corpus)\n"
                f"- **Top Musical Artists:** {artists_str}\n"
                f"- **Genres:** {genres_str}\n"
                f"- **Observable Cultural Themes:** {themes_str}\n"
            )
            if vis_lines:
                cultural_section += f"{vis_lines}\n"
            if disclaimer:
                cultural_section += f"\n> [!NOTE]\n> {disclaimer}\n"

        return f"""# Evidence-Based Cognitive & Mindset Profile: {self.target_name}
*Generated on {timestamp} by who?? v{__version__}*

> [!NOTE]
> This behavioral model adheres strictly to probabilistic reasoning and quantified uncertainty.
> Deterministic claims regarding human motives or future actions are scientifically unfounded.

---

## 1. Observed Reasoning Patterns
- **Cognitive Stance:** The data suggests a plausible alignment with a **{cog_style}** reasoning architecture.
- **Social & Interlocutor Orientation:** Observed corpus indicates a **{social}** communication mode.
- **Epistemic Calibration Ratio:** `{cal_ratio}` (Ratio of tentative uncertainty qualifiers to rigid certainty assertions).{pub_priv_line}

---

## 2. Core Epistemic & Decision Heuristics
Based on observed evidence from verified source transcripts and documents:
{rules_block}

---

## 3. Knowledge Graph Structural Anchors
Entities exhibiting highest Graph Data Science (GDS) PageRank and betweenness centrality:
{concepts_block}

---

## 4. Grounding Primary Quotes
Direct primary evidence anchors:
{quotes_block}

---

## 5. Cognitive Chronomics (Circadian Drift)
- **Circadian Drift:** {chron_stmt}
- **Nocturnal vs. Daytime Epistemic Filter Shift:** `{chron_decay}%`
- **Lexical Diversity (TTR) Circadian Shift:** `{chron_lex}%`

---

## 6. Graph-Driven Cognitive Dissonance
- **Cognitive Dissonance Cluster:** {dissonance_stmt}
{clusters_block}

---

## 7. Epistemic Manipulation & Rhetorical Dogmatism Index
- **Epistemic Manipulation Index:** {manip_stmt}
- **Dogmatic / Absolutist Density:** `{manip_dogmatic}` / 1000 words
- **Evidence-Calibrated Caution Density:** `{manip_evidence}` / 1000 words
- **Probabilistic Risk Tier:** `{manip_tier}`

---

## 8. Epistemic Constraints & Simulation Directives
- **Required Output Phrasing:**
  * "Based on observed evidence from [Source X]..."
  * "The data suggests a plausible alignment with [Pattern Y]..."
  * "Confidence Score: X% (Derived from [N] supporting primary quotes)"
- **Forbidden Claims:** Deterministic assertions of intent, psychic certainty, ungrounded speculation.
{cultural_section}"""

    def _generate_evidence_report(
        self,
        mapping_skill: Dict[str, Any],
        graph_metrics: Dict[str, Any],
        sample_quotes: List[str],
    ) -> str:
        """Construct cognitive_evidence_report.md tracing all inferences to primary sources."""
        lit = mapping_skill.get("supported_evidence_models", [])
        lit_block = "\n".join(
            f"- **{item.get('scientific_basis')}** ({item.get('domain')}): [Citation Link]({item.get('citation')})\n  *Application:* {item.get('applied_insight')}"
            for item in lit
        ) or "- Empirical baseline linguistics (Pennebaker et al.)"

        quotes_block = "\n".join(f"- Quotation: *\"{q}\"*" for q in sample_quotes[:5])
        return f"""# Cognitive Evidence Report: {self.target_name}
*Traceability Matrix & Epistemic Audit*

## 1. Primary Corpus Evidence
Total primary quotes verified: **{len(sample_quotes)}**

### Sample Supporting Citations:
{quotes_block}

## 2. Peer-Reviewed Academic Corroboration
Literature backing the behavioral interpretations:
{lit_block}

## 3. Graph Network Evidence
- Total Verified Graph Nodes: {graph_metrics.get('total_nodes', 0)}
- Total Verified Relationships: {graph_metrics.get('total_relationships', 0)}
- Network Density: {graph_metrics.get('density', 0.0)}
"""

    def _generate_confidence_report(
        self,
        sample_quotes: List[str],
        graph_metrics: Dict[str, Any],
        cal_ratio: float,
    ) -> str:
        """Construct profile_confidence_report.md detailing uncertainty quantification."""
        num_quotes = len(sample_quotes)
        num_nodes = graph_metrics.get("total_nodes", 0)

        # Calculate quantified overall confidence score
        quote_factor = min(1.0, num_quotes / 10.0) * 0.4
        graph_factor = min(1.0, num_nodes / 8.0) * 0.35
        calibration_factor = min(1.0, cal_ratio) * 0.25
        total_score = round(quote_factor + graph_factor + calibration_factor, 2)
        score_pct = int(total_score * 100)

        return f"""# Profile Confidence & Uncertainty Report: {self.target_name}

## Overall Confidence Rating: {score_pct}%
**Derivation:** Computed from {num_quotes} primary quotes, {num_nodes} graph entities, and linguistic calibration.

### Factor Breakdown:
| Metric | Weight | Value | Contribution |
| :--- | :--- | :--- | :--- |
| Primary Quote Citations | 40% | {num_quotes} quotes | {int(quote_factor * 100)}% |
| Graph Knowledge Density | 35% | {num_nodes} nodes | {int(graph_factor * 100)}% |
| Epistemic Calibration | 25% | Ratio {cal_ratio} | {int(calibration_factor * 100)}% |

### Uncertainty Boundaries:
1. Behavioral traits reflect public and direct dialogue records available in the corpus.
2. Changes in context, novel environments, or unobserved factors will introduce variance.
3. All simulations generated by the engine must be treated as plausible scenario models, not predetermined actions.
"""
