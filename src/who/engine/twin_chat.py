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
from who.engine.evaluation.fidelity import PERSONAL_CLAIM_RE
from who.engine.evaluator import ProfileEvaluator
from who.harvest.social_context_ingestor import load_cultural_signals
from who.learn.feature_extractor import CAPS_CONTEXT_MARKERS, FeatureExtractor
from who.utils.abstention import abstention_sentences, introduces_specifics
from who.utils.logger import get_logger
from who.utils.provenance import is_turkish_message
from who.utils.text_cleaner import is_boilerplate_or_junk
from who.utils.translation import search_across_languages
from who.vault.vector_embedder import VectorEmbedder

logger = get_logger("who.engine.twin_chat")

_CONFIDENCE_PHRASE_RE = re.compile(
    r"[ \t]*[\(\[]?\**\b(?:confidence(?:\s+(?:score|level))?|güven\s+(?:skoru|puanı|düzeyi|seviyesi))\**\s*[:=]\s*\**\s*"
    r"%?\s*\d+(?:[.,]\d+)?\s*%?\**[\)\]]?\.?",
    re.IGNORECASE,
)


def _strip_confidence_phrases(text: str) -> str:
    """Remove "Confidence Score: 95%" style phrases: the model has no basis for such a number."""
    return _CONFIDENCE_PHRASE_RE.sub("", str(text or "")).strip()


_BIO_QUESTION_RE = re.compile(
    r"\b(?:where\s+(?:do|did|were|are)\s+you\s+(?:live|born|from|grow)|how\s+old\s+are\s+you|"
    r"are\s+you\s+(?:married|single|divorced)|(?:your|any|have)\s+(?:wife|husband|spouse|kids|children|siblings|"
    r"brothers?|sisters?|sons?|daughters?|family|hometown|birthday|birthplace))\b"
    r"|\b(?:nereli(?:sin|siniz)?|nerede\s+(?:yaş|yas|otur|doğ|dog)\w*|kaç\s+yaş\w*|kac\s+yas\w*|ne\s+zaman\s+do[ğg]\w*|"
    r"evli\s+mi\w*|bekar\s+m[ıi]\w*|çocu[ğk]\w*|cocu[gk]\w*|eşin(?:iz)?|kardeş\w*|kardes\w*|ailen(?:iz)?|memleket\w*)\b",
    re.IGNORECASE,
)
# Below this ledger weight a reply only shares a few words with the corpus.
_MIN_BIO_SUPPORT = 0.5


# How much of the person's own text a chat reply sees.
CHAT_QUOTES = 4
CHAT_QUOTE_CHARS = 500
_MIN_QUOTE_CHARS = 8  # "Et yemem." is a statement too


def _excerpt_at_word_boundary(text: str, limit: int) -> str:
    """Shorten a quote to at most `limit` chars without cutting a word in half (adds an ellipsis)."""
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:") + "…"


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
    FACTUAL_QUERY_TOKENS = {
        "nerede", "nereli", "nereye", "nereden", "hangi", "okul", "okulun", "okuyorsun",
        "okudun", "üniversite", "universite", "bölüm", "bolum", "iş", "işin", "çalışıyorsun",
        "calisiyorsun", "meslek", "oturuyorsun", "yaşıyorsun", "yasiyorsun", "adres",
        "ev", "şehir", "sehir", "yaş", "kaç", "kac", "kim", "kimsin", "kimin",
        "alışkanlık", "aliskanlik", "geçmiş", "gecmis", "stance", "policy", "position",
        "audit", "audits", "governance", "work", "live", "study", "school", "college",
        "career", "job", "city", "where", "which", "what", "who", "whom", "when", "why",
    }
    GREETING_TOKENS = {
        "selam", "merhaba", "slm", "hey", "hi", "hello", "naber", "günaydın", "gunaydin",
        "nasılsın", "nasilsin", "iyiyim", "sup", "yo",
    }

    @classmethod
    def _classify_turn_intent(cls, user_message: str) -> Dict[str, bool]:
        """Separate pure social pleasantries/invitations from factual/biographical/stance queries."""
        msg_low = str(user_message or "").replace("İ", "i").lower().strip()
        tokens = set(re.findall(r"[^\W_]+", msg_low, re.UNICODE))
        asks_factual = bool(tokens & cls.FACTUAL_QUERY_TOKENS)
        has_question = "?" in msg_low or bool(tokens & {"mi", "mı", "mu", "mü"})

        # Simple short greeting without any factual keyword
        is_brief_greeting = (
            len(tokens) <= 4
            and not asks_factual
            and (bool(tokens & cls.GREETING_TOKENS) or "iyi günler" in msg_low or "good morning" in msg_low)
        )
        # Open social planning/check-in ("Selam naber, bu akşam plan yapalım mı?") with zero factual query markers
        is_social_invitation = (
            len(tokens) <= 10
            and not asks_factual
            and bool(tokens & {"selam", "merhaba", "naber", "nasılsın", "nasilsin", "plan", "buluşalım", "bulusalim", "takılalım"})
            and bool(tokens & {"selam", "merhaba", "naber", "nasılsın", "nasilsin", "hey", "hi", "hello"})
        )
        is_pure_social = bool((is_brief_greeting or is_social_invitation) and not asks_factual)
        # Mixed message: contains factual query AND social greeting/invitation
        is_mixed_factual_social = bool(asks_factual and bool(tokens & {"plan", "buluşalım", "bulusalim", "görüşelim"}))
        return {
            "is_pure_social": is_pure_social,
            "asks_factual": asks_factual or (has_question and not is_pure_social),
            "is_mixed_factual_social": is_mixed_factual_social,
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
            tone_instruction,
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
                "3. Language & Honesty: Reply in the same language the user writes in "
                "(natural Turkish for Turkish prompts, natural English for English prompts), preserving authentic "
                "casing/punctuation habits. NEVER invent ungrounded cities, neighborhoods, schools, workplaces, or "
                "recurring habits (e.g. weekly cafe routines) that are absent from corpus records. If asked a personal/"
                "biographical question mixed with a social invitation, honestly state what cannot be verified from records "
                "while keeping the social part natural."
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
            profile_lines.append("- Background & Identity Anchors:\n" + "\n".join(f"  * {item}" for item in lore_items))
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
        and Two-Stage Stylometric + Factual Referee Gate.
        """
        # 1. Determine active tone, CAPS situational context & language/intent
        active_tone = self._resolve_tone(user_message)
        active_caps_context = self._detect_caps_context(user_message)
        intent = self._classify_turn_intent(user_message)
        is_pure_social = intent["is_pure_social"]
        is_turkish = is_turkish_message(user_message)

        # 2. Retrieve relevant context quotes (enforce similarity threshold & strip target name noise)
        quotes_ctx = ""
        valid_quotes: List[str] = []
        if not is_pure_social:
            context_chunks = self.vector_store.search_similar(user_message, top_k=6)
            for c in context_chunks:
                if (c.get("metadata") or {}).get("speaker", "TARGET_PRIMARY") != "TARGET_PRIMARY":
                    continue
                if float(c.get("similarity_score", 0.0)) < 0.35:
                    continue
                text = (c.get("text") or "").strip()
                if not is_boilerplate_or_junk(text, min_length=_MIN_QUOTE_CHARS):
                    valid_quotes.append(text)
            if not valid_quotes and self.dirs.raw_data_dir.exists():
                for c in search_across_languages(self.dirs.raw_data_dir, user_message, self.target_name, top_k=CHAT_QUOTES):
                    text = (c.get("text") or "").strip()
                    if not is_boilerplate_or_junk(text, min_length=_MIN_QUOTE_CHARS):
                        valid_quotes.append(text)
            # Up to four passages, each up to 500 characters and cut at a word: the reply can rest on the
            # person's own words instead of two short fragments. Repeated passages are shown once.
            valid_quotes = list(dict.fromkeys(valid_quotes))
            if valid_quotes:
                quotes_ctx = "\n".join(
                    f'- Quotation: "{_excerpt_at_word_boundary(q, CHAT_QUOTE_CHARS)}"' for q in valid_quotes[:CHAT_QUOTES]
                )

            # Pre-generation Evidence Gate for factual/non-pure-social turns on empty corpus
            corpus_probe = self.evaluator.verify_stylometric_and_epistemic_fidelity("corpus availability check")
            if corpus_probe.get("status") == "INSUFFICIENT_DATA" and not valid_quotes:
                abstention = (
                    f"[{self.target_name}]: Korpustaki doğrulanmış birincil kayıtlarda bu soruyu yanıtlayacak kanıt bulunmuyor."
                    if is_turkish
                    else f"[{self.target_name}]: Insufficient verified primary corpus evidence to answer this factual prompt."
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
                    "index_status": getattr(self.vector_store, "last_search_status", "IDLE"),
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
        # The history may be in another language; the current message decides the reply language.
        user_prompt_parts.append(f"(Reply language: {'Turkish' if is_turkish else 'English'})")
        user_prompt_parts.append(f"USER: {user_message}\n\n{self.target_name} Reply:")

        user_prompt = "\n".join(user_prompt_parts)

        # Stage 1: Candidate Persona Generation
        response_text = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.4)

        # Clean any accidental offline note leak if offline was used
        if "> [!NOTE]" in response_text and ("offline mode" in response_text.lower() or "offline modda" in response_text.lower()):
            lines = [
                ln for ln in response_text.splitlines()
                if not ln.startswith(">")
                and "offline mode" not in ln.lower()
                and "offline modda" not in ln.lower()
                and "corpus evidence analysis" not in ln.lower()
                and "corpus kanıt" not in ln.lower()
            ]
            response_text = "\n".join(lines).strip()

        response_text = _strip_confidence_phrases(response_text) or response_text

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

        epistemic_info = referee_audit.get("epistemic_claim_support", {}) or {}
        align_status = str(epistemic_info.get("alignment_status") or "UNSUPPORTED")
        unverified_claims = epistemic_info.get("unverified_personal_claims", []) or []
        style_ok = bool((referee_audit.get("stylometric_alignment") or {}).get("style_gate_passed", False))
        no_violations = len(referee_audit.get("boundary_violations", [])) == 0

        # Separate tone vs factual integrity:
        # On pure social turns or casual conversational phrasing with ZERO unverified personal/factual claims
        # and ZERO corpus contradictions, do not reject natural speech merely for lacking lexical quote echoes.
        if is_pure_social:
            gate_passed = bool(
                no_violations
                and align_status != "CONTRADICTED_BY_CORPUS"
                and not unverified_claims
            )
            if unverified_claims and referee_audit.get("status") != "INSUFFICIENT_DATA":
                # Strip unverified personal/habitual claim sentences if a safe social remainder exists
                stripped_sents = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+|\n+", response_text)
                    if s.strip() and all(s.strip()[:60] not in uc and uc[:60] not in s.strip() for uc in unverified_claims)
                ]
                if stripped_sents:
                    cand_stripped = " ".join(stripped_sents)
                    recheck = self.evaluator.verify_stylometric_and_epistemic_fidelity(cand_stripped)
                    if not (recheck.get("epistemic_claim_support", {}) or {}).get("unverified_personal_claims"):
                        response_text = cand_stripped
                        referee_audit = recheck
                        gate_passed = True
        else:
            gate_passed = bool(referee_audit.get("referee_gate_passed", False))
            # If natural informal chat reply passed style check, had zero contradictions & zero unverified facts,
            # and the user wasn't asking for an unsupported biographical claim, permit natural phrasing on conversational turns
            if (
                not gate_passed
                and active_tone == "informal"
                and not intent["asks_factual"]
                and style_ok
                and no_violations
                and align_status not in ("CONTRADICTED_BY_CORPUS", "UNSUPPORTED_FACTUAL_CLAIM")
                and not unverified_claims
            ):
                gate_passed = True

        # An honest "my records do not say" makes no claim, so keep it instead of replacing it with an
        # unrelated quote. Only the abstaining sentences survive; anything else in the reply failed the gate.
        abstained = False
        if not gate_passed and no_violations and align_status != "CONTRADICTED_BY_CORPUS":
            allowed = f"{user_message} {self.target_name}"
            honest = [s for s in abstention_sentences(response_text) if not introduces_specifics(s, allowed)]
            if honest:
                response_text = " ".join(honest)
                gate_passed = True
                abstained = True

        # Where the subject lives, family, age: sharing a few words with the corpus is not an answer, and a
        # quote about something else is not one either. Without a personal statement in the corpus, abstain.
        asks_bio_without_evidence = bool(
            _BIO_QUESTION_RE.search(user_message.replace("İ", "i"))
        ) and not self._corpus_has_personal_statement()
        if asks_bio_without_evidence and gate_passed and not abstained:
            top_support = max((e.get("match_weight", 0.0) for e in referee_audit.get("evidence_ledger", [])), default=0.0)
            if abstention_sentences(response_text):
                abstained = True
            elif top_support < _MIN_BIO_SUPPORT:
                gate_passed = False

        # A quote cannot repair an invented personal fact: it would answer a different question.
        if (
            not is_pure_social
            and not gate_passed
            and valid_quotes
            and not unverified_claims
            and not asks_bio_without_evidence
        ):
            quote_excerpt = _excerpt_at_word_boundary(valid_quotes[0], 220)
            grounded_candidate = (
                f'Kayıtlardaki kendi ifadelerime göre: "{quote_excerpt}"'
                if is_turkish
                else f'Based on my documented statements: "{quote_excerpt}"'
            )
            retry_audit = self.evaluator.verify_stylometric_and_epistemic_fidelity(grounded_candidate)
            if retry_audit.get("referee_gate_passed", False):
                response_text = grounded_candidate
                referee_audit = retry_audit
                gate_passed = True

        commit_history = bool(gate_passed)

        if not commit_history and asks_bio_without_evidence:
            response_text = (
                f"[{self.target_name}]: Kayıtlarımda bu soruya dayanak olacak bir bilgi yok."
                if is_turkish
                else f"[{self.target_name}]: My records contain nothing that answers this question."
            )
        elif not commit_history:
            response_text = (
                f"[{self.target_name}]: Bu yanıt korpustaki doğrulanmış birincil ifadelerle doğrulanamadı."
                if is_turkish
                else f"[{self.target_name}]: Unable to verify response against primary corpus evidence."
            )

        self.last_turn_diagnostics = {
            "active_tone": active_tone,
            "active_caps_context": active_caps_context,
            "is_pure_social_turn": is_pure_social,
            "asks_factual": intent["asks_factual"],
            "status": referee_audit.get("status", "EVALUATED"),
            "alignment_status": (
                "ABSTAINED"
                if abstained
                else "NO_PERSONAL_EVIDENCE"
                if asks_bio_without_evidence and not gate_passed
                else (referee_audit.get("epistemic_claim_support") or {}).get("alignment_status")
            ),
            "stylometric_jsd": referee_audit.get("stylometric_jsd"),
            "stylometric_fidelity_score": referee_audit.get("stylometric_fidelity_score"),
            "referee_gate_passed": gate_passed,
            "evidence_ledger": [] if abstained or (asks_bio_without_evidence and not gate_passed) else referee_audit.get("evidence_ledger", []),
            "history_committed": commit_history,
            "provider_invoked": True,
            "index_status": getattr(self.vector_store, "last_search_status", "IDLE"),
        }

        if commit_history:
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "twin", "content": response_text})

        return response_text

    def _corpus_has_personal_statement(self) -> bool:
        """True when the subject's own passages contain at least one personal/biographical statement."""
        for source_id, text in self.evaluator._load_raw_documents():
            if PERSONAL_CLAIM_RE.search(FeatureExtractor._extract_target_body(text, source_id=source_id)):
                return True
        return False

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
