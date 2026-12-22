"""
Mindset and persona synthesis.
Generates structured persona character configurations, mindset summaries,
and calibrated evidence reports.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from who import __version__
from who.config import ProfileSlugCollisionError
from who.harvest.social_context_ingestor import load_cultural_signals
from who.learn.skill_synthesizer import PLAIN_STYLES
from who.utils.logger import get_logger
from who.utils.text_cleaner import is_boilerplate_or_junk

logger = get_logger("who.vault.mindset")


_NOT_COUNTED = "not counted yet (run `who-twin learn`, then `who-twin build-vault`)"


def _counted_words(features: Dict[str, Any]) -> int:
    """The number of own words that `learn` counted; 0 when it has not run yet."""
    return int((features.get("corpus_stats") or {}).get("total_words") or 0)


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
        # None when the texts are too short to show a style: then no style is written anywhere.
        cog_style = behavioral.get("cognitive_style") or None
        if cog_style not in PLAIN_STYLES:
            # A label from a profile learned before 1.7.0 (e.g. "Decisive / Assertive"): it was not measured.
            cog_style = None
        style_note = behavioral.get("cognitive_style_note") or "not enough data"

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

        # Only what the texts show: short casual sentences, and the writing style when there is enough text.
        shown_style = [cog_style.lower()] if cog_style else []
        if is_casual_dialogue:
            style_block = {
                "all": ["informal", "casual", "gündelik / samimi", *shown_style],
                "chat": ["kısa mesaj", "samimi", "doğal sohbet tonu"],
                "post": ["concise", "conversational", "unforced"],
            }
            adjectives_list = ["casual", "conversational", "direct"]
        else:
            style_block = {"all": ["close to the person's own sentences", *shown_style], "chat": [], "post": []}
            adjectives_list = []

        sample_reply = cleaned_quotes[0][:240] if cleaned_quotes else "My texts say nothing about that."
        own_words = _counted_words(f_dict)

        # 1. Generate ElizaOS Compliant character.json
        character_data = {
            "name": self.target_name,
            "clients": ["cli"],
            "modelProvider": "openai",
            "settings": {
                "secrets": {},
                "voice": {}
            },
            "bio": [f"Digital twin of {self.target_name}, built from their own texts."]
            + ([f"Writing style in the texts: {cog_style.lower()}."] if cog_style else []),
            "lore": [
                f"Built from {own_words} words of the person's own texts." if own_words else "Built from the person's own texts.",
                f"Main ideas: {', '.join(top_concepts) if top_concepts else 'none found'}.",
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
            "topics": top_concepts or [],
            "style": style_block,
            "adjectives": adjectives_list,
        }

        # 2. Generate mindset_summary.md
        mindset_markdown = self._generate_mindset_summary(
            cog_style=cog_style,
            style_note=style_note,
            top_concepts=top_concepts,
            sample_quotes=cleaned_quotes or sample_quotes,
            features=f_dict,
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
            own_words=own_words,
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
        cog_style: Optional[str],
        style_note: str,
        top_concepts: List[str],
        sample_quotes: List[str],
        features: Optional[Dict[str, Any]] = None,
        graph_metrics: Optional[Dict[str, Any]] = None,
    ) -> str:
        """mindset_summary.md: what the texts show, and nothing they do not. Answers and chat read it."""
        from who.learn.feature_extractor import MIN_WORDS_RECOMMENDED
        from who.learn.indicators import indicator_rows

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        features = features or {}
        graph_metrics = graph_metrics or {}
        words = _counted_words(features)
        quotes_block = "\n".join(f'> "{q}"' for q in sample_quotes[:5]) or "> (no quotes yet)"
        concepts_block = "\n".join(f"- {c}" for c in top_concepts) or "- (none found)"
        indicators_block = "\n".join(f"- **{name}:** {value}" for name, value in indicator_rows(features, graph_metrics))
        thin = (
            f"\n\nThis is little text (below {MIN_WORDS_RECOMMENDED} words), so most indicators are not shown."
            if 0 < words < MIN_WORDS_RECOMMENDED
            else ""
        )
        amount = f"{words} words of the person's own text." if words else _NOT_COUNTED

        cultural_signals = load_cultural_signals(self.vault_dir)
        cultural_section = ""
        if cultural_signals and (cultural_signals.get("playlists") or cultural_signals.get("visual_showcase_observations")):
            artists_str = ", ".join(a.get("name", "") for a in cultural_signals.get("top_artists", [])[:6] if a.get("name")) or "none"
            genres_str = ", ".join(g.get("name", "") for g in cultural_signals.get("top_genres", [])[:5] if g.get("name")) or "none"
            themes_str = ", ".join(str(t) for t in cultural_signals.get("cultural_themes", [])[:8] if t) or "none"
            vis_lines = "\n".join(
                f"- **[{obs.get('platform', 'social')}] {obs.get('file_name', '')}:** "
                f"themes: {', '.join(obs.get('observed_themes', [])) or 'none'}"
                for obs in cultural_signals.get("visual_showcase_observations", [])[:5]
            )
            cultural_section = (
                "\n## Music and pictures (context only)\n"
                f"- **Playlists:** {len(cultural_signals.get('playlists', []))} ({cultural_signals.get('total_tracks_analyzed', 0)} tracks)\n"
                f"- **Artists:** {artists_str}\n"
                f"- **Genres:** {genres_str}\n"
                f"- **Themes:** {themes_str}\n"
                + (f"{vis_lines}\n" if vis_lines else "")
            )

        return f"""# Profile summary: {self.target_name}
*Made on {timestamp} by who?? v{__version__} from the person's own texts.*

> This summary only describes what is in the texts. It is not a psychological assessment, and it does not
> say how the person will act.

## The texts
- {amount}{thin}

## Writing style
- {cog_style if cog_style else f"Not shown: {style_note}."}

## Main ideas in the concept graph
{concepts_block}

## The person's own words
{quotes_block}

## Other indicators
{indicators_block}

## Rules for answers
- Base every statement on the person's own words and cite them.
- Do not state traits, motives or plans that the texts do not show.
- Do not give percentages of certainty.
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
        ) or "- none (literature search was not run)"

        quotes_block = "\n".join(f"- Quotation: *\"{q}\"*" for q in sample_quotes[:5])
        return f"""# Cognitive Evidence Report: {self.target_name}
*Where the profile's statements come from*

## 1. The person's own words
Quotes kept in the profile: **{len(sample_quotes)}**

### Examples:
{quotes_block}

## 2. Background literature
Papers on the general topic. They do not describe this person:
{lit_block}

## 3. Concept graph
- Ideas in the concept graph: {graph_metrics.get('total_nodes', 0)}
- Relations between ideas: {graph_metrics.get('total_relationships', 0)}
"""

    def _generate_confidence_report(
        self,
        sample_quotes: List[str],
        graph_metrics: Dict[str, Any],
        own_words: int,
    ) -> str:
        """profile_confidence_report.md (name kept): what the profile is built from. Counts only, no score."""
        return f"""# What this profile is built from: {self.target_name}

| Item | Count |
| :--- | :--- |
| Words of the person's own text | {own_words or _NOT_COUNTED} |
| Quotes kept in the profile | {len(sample_quotes)} |
| Ideas in the concept graph | {graph_metrics.get("total_nodes", 0)} |
| Relations between ideas | {graph_metrics.get("total_relationships", 0)} |

These are amounts of data. None of them says how accurately the twin answers. Answers and simulations
describe how the person might respond, based on these texts; the real person may act differently.
"""
