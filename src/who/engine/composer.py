"""
Adversarial outreach composer for who??.
Generates tailored communications calibrated to target rhetoric with adversarial rejection testing.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from who.config import ProviderCallError, call_llm
from who.engine.provider_gate import provider_failed, provider_missing, requires_provider
from who.harvest.social_context_ingestor import load_cultural_signals
from who.learn.skill_synthesizer import writing_style
from who.utils.logger import get_logger

logger = get_logger("who.engine.composer")


class Composer:
    """Composes hyper-tailored outreach drafts with simulated adversarial rejection stress-testing."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs

    def compose_outreach(self, goal: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Draft an outreach letter tailored to target cognitive style,
        adversarially simulate target's rejection reflex, and optimize.
        """
        logger.info(f"Composing tailored outreach for {self.target_name} to achieve: '{goal}'")
        if provider_missing():
            return {"target_name": self.target_name, "goal": goal, **requires_provider("compose")}

        # Load learned features & skill
        features_file = self.dirs.learned_skills_dir / "features.json"
        features: Dict[str, Any] = {}
        if features_file.exists():
            try:
                with open(features_file, "r", encoding="utf-8") as f:
                    features = json.load(f)
            except Exception:
                pass

        terms = features.get("top_characteristic_terms", [])
        style, _ = writing_style(features)

        cultural_signals = load_cultural_signals(self.dirs.vault_dir)
        cultural_hooks: List[str] = []
        seen_hooks = set()
        raw_hooks = (
            list(cultural_signals.get("cultural_themes", [])[:4])
            + [a.get("name", "") for a in cultural_signals.get("top_artists", [])[:3]]
            + [g.get("name", "") for g in cultural_signals.get("top_genres", [])[:3]]
        )
        for hook in raw_hooks:
            h_clean = str(hook).strip()
            if h_clean and h_clean.lower() not in seen_hooks:
                seen_hooks.add(h_clean.lower())
                cultural_hooks.append(h_clean)
            if len(cultural_hooks) >= 4:
                break

        cultural_cue_line = (
            f"- Cultural resonance cues (optional subtle tone context): {', '.join(cultural_hooks)}\n"
            if cultural_hooks
            else ""
        )

        mindset_excerpt = self._load_mindset_excerpt()
        evidence = self._load_evidence_quotes(goal if not context else f"{goal} {context}")
        quotes_block = (
            "\n".join(f"  [Q{i}] \"{q['text'][:300]}\"" for i, q in enumerate(evidence, 1))
            if evidence
            else "  (no relevant primary passages found)"
        )
        grounding_block = (
            "WHO THE RECIPIENT IS:\n"
            f"- {self.target_name} is an individual person, not a company or organization. "
            "Address them as a person; never write as if they were a firm or as if you worked there.\n"
            f"MINDSET SUMMARY (derived from their own texts):\n{mindset_excerpt or '(no mindset summary available)'}\n\n"
            f"THEIR OWN WORDS (primary passages relevant to the goal):\n{quotes_block}\n\n"
            "GROUNDING RULES:\n"
            "- Base every claim about the recipient's priorities on the mindset summary or the passages above; "
            "do not attribute views to them that these do not support, and never contradict them.\n"
            "- Do not invent statistics, percentages, studies, citations, names or past events. "
            "If a number or source is not in the GOAL or CONTEXT, leave it out.\n"
        )

        # Step 1: Initial Draft Generation
        draft_prompt = (
            f"Write an outreach message/email to {self.target_name}.\n"
            f"GOAL: {goal}\n"
            f"ADDITIONAL CONTEXT: {context or 'Direct professional engagement'}\n"
            f"{grounding_block}\n"
            f"TARGET RHETORIC PROFILE:\n"
            f"- Characteristic terms to resonate with: {', '.join(terms[:5]) or '(none extracted)'}\n"
            + (f"- Writing style in their texts: {style.lower()}\n" if style else "")
            + f"{cultural_cue_line}\n"
            "Produce a compelling, concise outreach letter in the same language as the GOAL."
        )

        try:
            initial_draft = call_llm(draft_prompt, temperature=0.3, fallback=False)

            # Step 2: Adversarial Rejection Stress-Test
            adversarial_prompt = (
                f"You are simulating the critical internal perspective of {self.target_name}, an individual person.\n"
                f"Judge only from this profile and their own words:\n{grounding_block}\n"
                "Review this incoming outreach proposal:\n"
                f"\"\"\"\n{initial_draft}\n\"\"\"\n\n"
                "Critically analyze:\n"
                "1. Why would you immediately delete or reject this? Point to the passage [Qn] or mindset trait behind each reason.\n"
                "2. What buzzwords, assumptions, unsupported numbers or friction points trigger skepticism?\n"
                "3. What exact adjustment would make it compelling?\n"
                "Respond in the same language as the outreach proposal."
            )

            adversarial_critique = call_llm(adversarial_prompt, temperature=0.3, fallback=False)

            # Step 3: Hardened Final Optimization
            refine_prompt = (
                f"You are finalizing the outreach message for {self.target_name}.\n"
                f"{grounding_block}\n"
                f"INITIAL DRAFT:\n{initial_draft}\n\n"
                f"ADVERSARIAL CRITIQUE / REJECTION RISKS:\n{adversarial_critique}\n\n"
                "Rewrite and produce the hardened, optimized final version in the same language as the INITIAL DRAFT that neutralizes every identified friction point. "
                "Remove any statistic, citation or claim about the recipient that the grounding above does not support."
            )

            final_outreach = call_llm(refine_prompt, temperature=0.2, fallback=False)
        except ProviderCallError as exc:
            return {"target_name": self.target_name, "goal": goal, **provider_failed(exc)}

        return {
            "target_name": self.target_name,
            "goal": goal,
            "status": "OK",
            "initial_draft": initial_draft,
            "adversarial_rejection_analysis": adversarial_critique,
            "optimized_final_pitch": final_outreach,
            "calibrated_terms_used": terms[:5],
            "cultural_hooks_used": cultural_hooks,
            "grounding": {
                "mindset_summary_used": bool(mindset_excerpt),
                "evidence_passages": evidence,
            },
        }

    def _load_mindset_excerpt(self, max_chars: int = 1800) -> str:
        path = self.dirs.vault_dir / "mindset_summary.md"
        if not path.exists():
            return ""
        try:
            text = path.read_text(encoding="utf-8").strip()
        except Exception:
            return ""
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars].rsplit("\n", 1)[0]
        return cut + "\n…"

    def _load_evidence_quotes(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Primary (TARGET_PRIMARY) passages relevant to the goal; empty when none are found."""
        try:
            from who.engine.ensemble_simulator import EnsembleSimulator

            pool = EnsembleSimulator(self.target_name, self.dirs).retrieve_evidence_pool(query, pool_size=limit)
        except Exception as e:
            logger.debug(f"Could not retrieve evidence passages for compose: {e}")
            return []
        return [{"text": p["text"], "source_id": p.get("source_id", "corpus")} for p in pool[:limit]]
