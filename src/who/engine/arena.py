"""
Debates between digital twins (`who-twin arena`).

Each twin speaks in turn, written by the AI provider from that person's own quotes and topics, and the provider
then sums up where they agree and disagree. Without a provider the arena does not run; a failed call stops the
debate instead of filling in a template.

The older agreement scores with hand-set axis weights were removed in 1.8.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from who import __version__
from who.config import ProviderCallError, call_llm, settings
from who.engine.provider_gate import provider_failed, provider_missing, requires_provider
from who.learn.feature_extractor import FeatureExtractor
from who.utils.logger import get_logger

logger = get_logger("who.engine.arena")


class SwarmArena:
    """Orchestrates structured multi-agent debates between digital twins, scored with heuristic agreement metrics."""

    def __init__(
        self,
        participant_names: List[str],
        topic: str,
        rounds: int = 2,
        output_dir: Optional[Path] = None,
    ):
        self.participant_names = [p.strip() for p in participant_names if p.strip()]
        self.topic = topic
        self.rounds = max(1, min(rounds, 5))
        self.output_dir = output_dir or (settings.profiles_dir / "arena_debates")
        self.participants_data: Dict[str, Dict[str, Any]] = {}
        self.feature_extractor = FeatureExtractor()

    def load_participants(self) -> Dict[str, Dict[str, Any]]:
        """Load character.json, mindset summary, features.json, and graph physics for all participants."""
        for name in self.participant_names:
            dirs = settings.get_target_dirs(name, create=False)
            has_profile = dirs.base_dir.exists() and any(
                p.is_file() for sub in (dirs.raw_data_dir, dirs.vault_dir) if sub.exists() for p in sub.rglob("*")
            )
            if not has_profile:
                # Zero-Substitution: never invent a debate voice for a participant without a profile.
                raise ValueError(f"Target profile '{name}' not found; cannot add it to the arena.")
            char_file = dirs.vault_dir / "character.json"
            mindset_file = dirs.vault_dir / "mindset_summary.md"
            features_file = dirs.learned_skills_dir / "features.json"
            graph_metrics_file = dirs.vault_dir / "graph_metrics.json"

            character_data: Dict[str, Any] = {}
            if char_file.exists():
                try:
                    with open(char_file, "r", encoding="utf-8") as f:
                        character_data = json.load(f)
                except Exception:
                    pass

            mindset_text = ""
            if mindset_file.exists():
                try:
                    mindset_text = mindset_file.read_text(encoding="utf-8")
                except Exception:
                    pass

            features_data: Dict[str, Any] = {}
            if features_file.exists():
                try:
                    with open(features_file, "r", encoding="utf-8") as f:
                        features_data = json.load(f)
                except Exception:
                    pass

            graph_metrics: Dict[str, Any] = {}
            if graph_metrics_file.exists():
                try:
                    with open(graph_metrics_file, "r", encoding="utf-8") as f:
                        graph_metrics = json.load(f)
                except Exception:
                    pass

            quotes = character_data.get("postExamples", [])
            topics = character_data.get("topics", [])
            style = character_data.get("style", {})

            self.participants_data[name] = {
                "name": name,
                "character": character_data,
                "mindset_summary": mindset_text[:1500],
                "features": features_data,
                "graph_metrics": graph_metrics,
                "quotes": quotes[:3],
                "topics": topics[:5],
                "style": style,
                "dirs": dirs,
            }
            logger.info(f"Loaded arena profile for participant: {name}")

        return self.participants_data

    def run_debate(self) -> Dict[str, Any]:
        """Run the rounds and the summary. Status REQUIRES_LLM_PROVIDER or PROVIDER_FAILED when nothing could be written."""
        base = {"topic": self.topic, "participants": self.participant_names, "rounds": self.rounds}
        # Profiles first: a missing participant is refused even before the provider is asked (no invented voices).
        if not self.participants_data:
            self.load_participants()
        if len(self.participants_data) < 2:
            raise ValueError("The arena needs at least 2 participants with existing profiles.")
        if provider_missing():
            return {**base, **requires_provider("arena")}

        logger.info(f"Starting arena debate on '{self.topic}' with {len(self.participants_data)} participants.")

        debate_transcript: List[Dict[str, Any]] = []
        try:
            for round_idx in range(1, self.rounds + 1):
                for p_data in self.participants_data.values():
                    debate_transcript.append(
                        self._generate_turn(speaker=p_data, round_num=round_idx, transcript=debate_transcript)
                    )
            synthesis = self._synthesize_debate(debate_transcript)
        except ProviderCallError as exc:
            return {**base, **provider_failed(exc), "transcript": debate_transcript}

        report_markdown = self._build_report_markdown(debate_transcript, synthesis)
        self._persist_report(report_markdown, synthesis)

        return {
            **base,
            "status": "OK",
            "transcript": debate_transcript,
            "synthesis": synthesis,
            "report_markdown": report_markdown,
        }

    def _generate_turn(
        self,
        speaker: Dict[str, Any],
        round_num: int,
        transcript: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """One turn, written by the AI provider from the speaker's own quotes. Raises ProviderCallError on failure."""
        speaker_name = speaker["name"]
        quotes_block = "\n".join(f'- "{q}"' for q in speaker["quotes"]) or "- (no quotes)"
        topics_str = ", ".join(speaker["topics"]) or "(none found)"

        history_text = ""
        if transcript:
            history_text = "EARLIER TURNS:\n" + "\n".join(
                f"- [{t['speaker']} (round {t['round']})]: {t['statement']}" for t in transcript[-4:]
            )

        system_prompt = (
            f"You speak as the digital twin of '{speaker_name}' in a debate, using only what their own words show.\n"
            "RULES:\n"
            "- Speak in the first person.\n"
            "- Base your points on your own quotes and topics below; do not invent views, facts or numbers.\n"
            "- If your texts say nothing about the topic, say so instead of guessing.\n"
            "- Answer the previous speaker's points: where you agree and where you do not.\n"
            "- Do not give percentages.\n"
            "- Length: 2 to 4 short paragraphs, in the language of the debate topic."
        )

        user_prompt = (
            f"DEBATE TOPIC: {self.topic}\n"
            f"ROUND: {round_num}/{self.rounds}\n"
            f"YOUR FREQUENT TOPICS: {topics_str}\n"
            f"YOUR OWN WORDS:\n{quotes_block}\n\n"
            f"{history_text}\n\n"
            f"It is your turn to speak ({speaker_name})."
        )

        statement = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.3, fallback=False)
        return {
            "round": round_num,
            "speaker": speaker_name,
            "statement": statement.strip(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _synthesize_debate(self, transcript: List[Dict[str, Any]]) -> Dict[str, Any]:
        """The provider's summary: points of agreement and disagreement. No scores; nothing is made up on failure."""
        all_text = "\n\n".join(f"[{t['speaker']}]: {t['statement']}" for t in transcript)
        prompt = (
            f"Summarize this debate on '{self.topic}' between {', '.join(self.participant_names)}.\n\n"
            f"TRANSCRIPT:\n{all_text}\n\n"
            "Return ONLY valid JSON with these keys (string values in the language of the debate topic, keys in English). "
            "Do not give percentages or scores.\n"
            "{\n"
            '  "common_ground_points": ["string"],\n'
            '  "irreconcilable_frictions": ["string"],\n'
            '  "emergent_synthesis": "string",\n'
            '  "most_persuasive_pivot": "string"\n'
            "}"
        )
        res = call_llm(prompt, temperature=0.1, fallback=False)
        m = re.search(r"\{.*\}", res or "", re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                return {
                    "status": "OK",
                    "common_ground_points": [str(x) for x in parsed.get("common_ground_points") or []],
                    "irreconcilable_frictions": [str(x) for x in parsed.get("irreconcilable_frictions") or []],
                    "emergent_synthesis": str(parsed.get("emergent_synthesis") or ""),
                    "most_persuasive_pivot": str(parsed.get("most_persuasive_pivot") or ""),
                }
        # The provider answered, but not in the asked form: show its words as they are.
        return {"status": "UNSTRUCTURED", "emergent_synthesis": (res or "").strip(),
                "common_ground_points": [], "irreconcilable_frictions": [], "most_persuasive_pivot": ""}

    def _build_report_markdown(self, transcript: List[Dict[str, Any]], synthesis: Dict[str, Any]) -> str:
        """The debate as markdown: the summary, then every turn."""
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            f"# Arena: {' vs '.join(self.participant_names)}",
            f"*Topic: {self.topic}*",
            f"*Made on {now_str} by who?? v{__version__}*\n",
            "> Every turn was written by an AI model from the person's own quotes. It shows how they might argue,",
            "> not what they said.\n",
            "## Summary",
        ]
        if synthesis.get("common_ground_points"):
            lines.append("\n### Where they agree")
            lines.extend(f"- {cg}" for cg in synthesis["common_ground_points"])
        if synthesis.get("irreconcilable_frictions"):
            lines.append("\n### Where they disagree")
            lines.extend(f"- {f}" for f in synthesis["irreconcilable_frictions"])
        if synthesis.get("emergent_synthesis"):
            lines.extend(["\n### Outcome", synthesis["emergent_synthesis"]])
        if synthesis.get("most_persuasive_pivot"):
            lines.extend(["\n### Strongest point", synthesis["most_persuasive_pivot"]])
        lines.extend(["\n## The debate\n"])
        for t in transcript:
            lines.extend([f"### Round {t['round']}: {t['speaker']}", f"{t['statement']}\n"])
        return "\n".join(lines)

    def _persist_report(self, markdown: str, synthesis: Dict[str, Any]) -> None:
        """Save arena debate report to output directory."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_topic = "".join(c if c.isalnum() else "_" for c in self.topic[:30])
        filename = f"debate_{safe_topic}_{int(datetime.now().timestamp())}.md"
        report_path = self.output_dir / filename

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(markdown)

        logger.info(f"Saved Swarm Arena report to: {report_path}")
