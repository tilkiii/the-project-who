"""
Interactive digital twin chat engine.
Simulates real-time dialogue using persona lore, active behavioral guardrails,
CAPS situational context rules, Two-Stage Stylometric JSD Referee Gate, and memory retrieval.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from who.config import call_llm
from who.engine.evaluator import ProfileEvaluator
from who.harvest.social_context_ingestor import load_cultural_signals
from who.learn.feature_extractor import CAPS_CONTEXT_MARKERS
from who.utils.logger import get_logger
from who.utils.text_cleaner import is_boilerplate_or_junk, search_raw_corpus_paragraphs
from who.vault.vector_embedder import VectorEmbedder

logger = get_logger("who.engine.twin_chat")


class TwinChat:
    """Simulates real-time interactive dialogue with the digital twin with dynamic tone modes and Stylometric Referee Gate."""

    def __init__(self, target_name: str, target_dirs: Any, mode: str = "autodetect"):
        self.target_name = target_name
        self.dirs = target_dirs
        self.mode = mode.lower()  # 'autodetect', 'formal', 'informal'
        self.history: List[Dict[str, str]] = []
        self.last_turn_diagnostics: Dict[str, Any] = {}
        self.vector_store = VectorEmbedder(target_name, chroma_dir=self.dirs.chroma_dir)
        self.evaluator = ProfileEvaluator(target_name, target_dirs)

        # Load character config, mindset & operational boundary rules
        self.character = self._load_character()
        self.mindset_summary = self._load_mindset()
        self.operational_rules = self._load_operational_rules()
        self.cultural_signals = load_cultural_signals(self.dirs.vault_dir)

    INFORMAL_STYLE_MARKERS = (
        "küçük harf", "samimi", "gündelik", "casual", "informal",
        "kısa mesaj", "düşük noktalama", "sıfır ünlem", "colloquial",
    )
    FORMAL_QUERY_TERMS = {
        "teorem", "akademik", "metodoloji", "makale", "hipotez",
        "theoretical", "institutional", "equilibrium",
    }

    def _detect_caps_context(self, user_message: str) -> str:
        """Identify active Mischel CAPS situational context from user message."""
        words = set(re.findall(r"\b\w+\b", user_message.lower()))
        scores = {
            ctx: sum(1 for w in words if w in markers)
            for ctx, markers in CAPS_CONTEXT_MARKERS.items()
        }
        if any(scores.values()):
            return max(scores, key=scores.get)
        return "INTERPERSONAL_DIALOGUE"

    def _is_informal_persona(self) -> bool:
        """Detect whether character.json describes a casual/informal messaging voice."""
        style = self.character.get("style", {})
        tokens: List[str] = []
        if isinstance(style, dict):
            for key in ("all", "chat"):
                vals = style.get(key, [])
                if isinstance(vals, list):
                    tokens.extend(str(v).lower() for v in vals)
        adjectives = self.character.get("adjectives", [])
        if isinstance(adjectives, list):
            tokens.extend(str(a).lower() for a in adjectives)
        joined = " ".join(tokens)
        return any(marker in joined for marker in self.INFORMAL_STYLE_MARKERS)

    def _format_dialogue_examples(self, limit: int = 4) -> str:
        """Format character.json messageExamples into readable sample exchanges."""
        examples = self.character.get("messageExamples", [])
        if not isinstance(examples, list):
            return ""
        formatted_blocks: List[str] = []
        for thread in examples[:limit]:
            if not isinstance(thread, list):
                continue
            lines: List[str] = []
            for turn in thread:
                if not isinstance(turn, dict):
                    continue
                content = turn.get("content", {})
                text = content.get("text", "").strip() if isinstance(content, dict) else str(content).strip()
                if not text:
                    continue
                speaker = str(turn.get("user", "")).strip()
                label = "Interlocutor" if not speaker or speaker == "{{user1}}" or speaker != self.target_name else self.target_name
                lines.append(f"{label}: {text}")
            if lines:
                formatted_blocks.append("\n".join(lines))
        return "\n---\n".join(formatted_blocks)

    def _format_post_examples(self, limit: int = 5) -> str:
        """Format character.json postExamples as verbatim style samples."""
        posts = self.character.get("postExamples", [])
        if not isinstance(posts, list):
            return ""
        items = [f'- "{str(p).strip()}"' for p in posts[:limit] if str(p).strip()]
        return "\n".join(items)

    def build_system_prompt(
        self,
        user_message: str,
        active_tone: Optional[str] = None,
        active_caps_context: Optional[str] = None,
    ) -> str:
        """Assemble a persona-grounded system prompt dynamically from character.json and operational rules."""
        resolved_tone = active_tone or self._resolve_tone(user_message)
        resolved_caps = active_caps_context or self._detect_caps_context(user_message)

        style = self.character.get("style", {})
        style_all = style.get("all", []) if isinstance(style, dict) else []
        style_chat = style.get("chat", []) if isinstance(style, dict) else []
        adjectives = self.character.get("adjectives", [])

        style_parts: List[str] = []
        if style_all:
            style_parts.append(f"General Style: {', '.join(str(s) for s in style_all)}")
        if style_chat:
            style_parts.append(f"Chat Style: {', '.join(str(s) for s in style_chat)}")
        if adjectives:
            style_parts.append(f"Traits: {', '.join(str(a) for a in adjectives)}")
        style_summary = " | ".join(style_parts) or "natural, consistent, and faithful to the subject's authentic voice"

        tone_instruction = (
            "TONE: Structured and analytical conversational tone, while remaining faithful to the subject's style profile and sample dialogues."
            if resolved_tone == "formal"
            else "TONE: Natural 1-on-1 conversational rhythm. Preserve the subject's authentic pacing, brevity, capitalization, and punctuation habits; avoid stiff formality or generic corporate phrasing."
        )

        sections = [
            f"You are the cognitive digital twin of {self.target_name}.",
            "The user is conducting a live interactive conversation with you.",
            f"ACTIVE SITUATIONAL CONTEXT (CAPS): {resolved_caps} | {tone_instruction}",
            "",
            "DIALOGUE RULES:",
            (
                f"1. NEVER respond as a third-person intelligence report or meta-analysis "
                f"('Corpus Evidence Analysis', 'Target profile indicates')! "
                f"Speak directly in first person ('I') as {self.target_name}."
            ),
            (
                f"2. Style & Voice Fidelity ({style_summary}): "
                "Mirror the rhythm, casing, punctuation preferences, sentence length, and emotional tone "
                "from the authentic expression samples and dialogues below. Avoid artificial formal greetings, "
                "stilted politeness formulas, or robotic corporate phrasing not present in the subject's samples."
            ),
            (
                "3. Language: Reply in the same language the user writes in (e.g., natural English for English prompts, "
                "natural Turkish for Turkish prompts), preserving authentic code-switching or casing habits observed in the profile."
            ),
        ]

        bio_items = self.character.get("bio", [])
        lore_items = self.character.get("lore", [])[:5]
        post_block = self._format_post_examples()
        dialogue_block = self._format_dialogue_examples()

        profile_lines: List[str] = []
        if bio_items:
            profile_lines.append(f"- Bio: {' '.join(str(b) for b in bio_items)}")
        if lore_items:
            profile_lines.append("- Background & Identity Anchors:\n" + "\n".join(f"  * {l}" for l in lore_items))
        if post_block:
            profile_lines.append(f"- Authentic Expression Samples (postExamples):\n{post_block}")
        if dialogue_block:
            profile_lines.append(f"- Sample Dialogues (messageExamples):\n{dialogue_block}")

        if profile_lines:
            sections.append("4. Identity & Authentic Voice Profile (character.json):\n" + "\n".join(profile_lines))

        if self.operational_rules:
            rules_text = "\n".join(f"- {r}" for r in self.operational_rules[:4])
            sections.append(
                "5. Behavioral Decision Boundaries (the subject's character.json style and real voice samples "
                f"take precedence over generic corporate phrasing for tone, address, and diction):\n{rules_text}"
            )

        if self.cultural_signals:
            artists = [a.get("name", "") for a in self.cultural_signals.get("top_artists", [])[:5] if a.get("name")]
            genres = [g.get("name", "") for g in self.cultural_signals.get("top_genres", [])[:4] if g.get("name")]
            themes = [str(t) for t in self.cultural_signals.get("cultural_themes", [])[:5] if t]
            bg_parts = []
            if artists:
                bg_parts.append(f"Music/Artists: {', '.join(artists)}")
            if genres:
                bg_parts.append(f"Genres: {', '.join(genres)}")
            if themes:
                bg_parts.append(f"Observable Themes: {', '.join(themes)}")
            if bg_parts:
                sections.append(
                    "6. Cultural & Interest Background (supporting context only; use naturally when relevant):\n- "
                    + " | ".join(bg_parts)
                )

        return "\n".join(sections)

    def respond(self, user_message: str) -> str:
        """
        Generate twin response conforming to character lore, epistemic rules, CAPS context,
        and Two-Stage Stylometric JSD Referee Gate.
        """
        # 1. Determine active tone & CAPS situational context
        active_tone = self._resolve_tone(user_message)
        active_caps_context = self._detect_caps_context(user_message)

        # 2. Retrieve relevant context quotes (filter out boilerplate & web junk)
        quotes_ctx = ""
        user_msg_clean = user_message.strip()
        msg_tokens = set(re.findall(r"\b\w+\b", user_msg_clean.lower()))
        is_greeting_or_chatter = len(msg_tokens) <= 4 and (
            bool(msg_tokens & {"selam", "merhaba", "hey", "hi", "hello", "naber", "günaydın"})
            or "iyi günler" in user_msg_clean.lower()
        )

        valid_quotes: List[str] = []
        if not is_greeting_or_chatter:
            context_chunks = self.vector_store.search_similar(user_message, top_k=6)
            for c in context_chunks:
                if (c.get("metadata") or {}).get("speaker", "TARGET_PRIMARY") != "TARGET_PRIMARY":
                    continue
                text = (c.get("text") or "").strip()
                if text and len(text) > 35 and not is_boilerplate_or_junk(text):
                    valid_quotes.append(text)
            if not valid_quotes and self.dirs.raw_data_dir.exists():
                for c in search_raw_corpus_paragraphs(self.dirs.raw_data_dir, user_message, top_k=2):
                    text = (c.get("text") or "").strip()
                    if text and len(text) > 25 and not is_boilerplate_or_junk(text):
                        valid_quotes.append(text)
            if valid_quotes:
                quotes_ctx = "\n".join(f'- Quotation: "{q[:250]}"' for q in valid_quotes[:2])

            # Pre-generation Evidence Gate for factual non-greeting turns when corpus has zero target text
            corpus_probe = self.evaluator.verify_stylometric_and_epistemic_fidelity("corpus availability check")
            if corpus_probe.get("status") == "INSUFFICIENT_DATA" and not valid_quotes:
                abstention = (
                    f"[{self.target_name}]: Insufficient verified primary corpus evidence to answer this factual prompt."
                )
                self.last_turn_diagnostics = {
                    "active_tone": active_tone,
                    "active_caps_context": active_caps_context,
                    "status": "INSUFFICIENT_DATA",
                    "stylometric_jsd": None,
                    "stylometric_fidelity_score": None,
                    "referee_gate_passed": False,
                    "evidence_ledger": [],
                    "history_committed": False,
                    "provider_invoked": False,
                }
                return abstention

        # 3. Assemble Dynamic Persona-Grounded System Prompt
        system_prompt = self.build_system_prompt(
            user_message,
            active_tone=active_tone,
            active_caps_context=active_caps_context,
        )

        # Conversation memory
        conv_memory = "\n".join(f"{h['role'].upper()}: {h['content']}" for h in self.history[-6:])

        user_prompt_parts = []
        if quotes_ctx:
            user_prompt_parts.append(f"Primary Source Quotes from Memory:\n{quotes_ctx}\n")
        if conv_memory:
            user_prompt_parts.append(f"Previous Conversation History:\n{conv_memory}\n")
        user_prompt_parts.append(f"USER: {user_message}\n\n{self.target_name} Reply:")

        user_prompt = "\n".join(user_prompt_parts)

        # Stage 1: Candidate Persona Generation
        response_text = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.4)

        # Clean any accidental offline note leak if offline was used
        if "> [!NOTE]" in response_text and ("offline mode" in response_text.lower() or "offline modda" in response_text.lower()):
            lines = [
                l for l in response_text.splitlines()
                if not l.startswith(">")
                and "offline mode" not in l.lower()
                and "offline modda" not in l.lower()
                and "corpus evidence analysis" not in l.lower()
                and "corpus kanıt" not in l.lower()
            ]
            response_text = "\n".join(lines).strip()

        # Stage 2: Stylometric Fingerprint & Epistemic Referee Gate
        referee_audit = self.evaluator.verify_stylometric_and_epistemic_fidelity(response_text)
        if referee_audit.get("boundary_violations"):
            cleaned_lines = [
                line for line in response_text.splitlines()
                if "corpus evidence analysis" not in line.lower()
                and "target profile" not in line.lower()
                and "corpus kanıt analizi" not in line.lower()
                and "hedef profil" not in line.lower()
            ]
            response_text = "\n".join(cleaned_lines).strip() or response_text
            referee_audit = self.evaluator.verify_stylometric_and_epistemic_fidelity(response_text)

        if not is_greeting_or_chatter and not referee_audit.get("referee_gate_passed", False) and valid_quotes:
            grounded_candidate = f'Based on my documented statements: "{valid_quotes[0][:220]}"'
            retry_audit = self.evaluator.verify_stylometric_and_epistemic_fidelity(grounded_candidate)
            if retry_audit.get("referee_gate_passed", False):
                response_text = grounded_candidate
                referee_audit = retry_audit

        gate_passed = bool(referee_audit.get("referee_gate_passed", False))
        commit_history = bool(is_greeting_or_chatter or gate_passed)

        if not commit_history:
            response_text = (
                f"[{self.target_name}]: Unable to verify response against primary corpus evidence."
            )

        self.last_turn_diagnostics = {
            "active_tone": active_tone,
            "active_caps_context": active_caps_context,
            "status": referee_audit.get("status", "EVALUATED"),
            "stylometric_jsd": referee_audit.get("stylometric_jsd"),
            "stylometric_fidelity_score": referee_audit.get("stylometric_fidelity_score"),
            "referee_gate_passed": gate_passed,
            "evidence_ledger": referee_audit.get("evidence_ledger", []),
            "history_committed": commit_history,
            "provider_invoked": True,
        }

        if commit_history:
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "twin", "content": response_text})

        return response_text

    def _resolve_tone(self, user_message: str) -> str:
        """Resolve tone mode if set to autodetect."""
        if self.mode in ("formal", "informal"):
            return self.mode

        msg_lower = user_message.lower()
        msg_tokens = set(re.findall(r"\b\w+\b", msg_lower))
        if self._is_informal_persona() and not (msg_tokens & self.FORMAL_QUERY_TERMS):
            return "informal"

        informal_markers = {"hey", "hi", "yo", "sup", "gonna", "wanna", "lol", "dude", "bro", "cool", "lan", "ya", "yok", "naber", "selam"}
        if any(m in msg_lower.split() for m in informal_markers) or len(user_message.split()) < 6:
            return "informal"
        return "formal"

    def _load_character(self) -> Dict[str, Any]:
        """Load character.json if available."""
        char_file = self.dirs.vault_dir / "character.json"
        if char_file.exists():
            try:
                with open(char_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"name": self.target_name, "bio": [f"Digital twin of {self.target_name}"], "style": {}}

    def _load_mindset(self) -> str:
        """Load mindset summary markdown."""
        mindset_file = self.dirs.vault_dir / "mindset_summary.md"
        if mindset_file.exists():
            try:
                return mindset_file.read_text(encoding="utf-8")
            except Exception:
                pass
        return ""

    def _load_operational_rules(self) -> List[str]:
        """Load derived empirical and behavioral rules from generated skill."""
        skill_file = self.dirs.learned_skills_dir / "generated_mapping_skill.json"
        if skill_file.exists():
            try:
                with open(skill_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    rules = data.get("generation_rules", [])
                    return [r for r in rules if r.startswith("[") or "Ground all" not in r]
            except Exception:
                pass
        return []
