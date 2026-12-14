"""
Translate a short question or claim into the language of the corpus, so that it can be searched and
compared lexically. Only the user's own question or claim is sent to the provider, never corpus text.
Returns None offline or on any failure: callers then say that the check was not possible.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from who.config import call_llm, settings
from who.engine.stance import normalize_text
from who.utils.logger import get_logger
from who.utils.provenance import detect_passage_language, extract_target_primary_passages, is_turkish_message
from who.utils.text_cleaner import search_raw_corpus_paragraphs

logger = get_logger("who.translation")

_NAMES = {"tr": "Turkish", "en": "English"}

# Their meaning is not that of the adjective ("hardly" / "hard").
_NOT_PLAIN_ADVERBS = {"hardly", "barely", "scarcely", "nearly", "lately", "rarely", "shortly", "merely", "largely"}

# Dictionary translations of frequent Turkish nouns that a provider often gives only one of. A group is used
# only when its Turkish word is in the original claim.
_TR_EN_NOUNS = {
    "iyi niyet": ("goodwill", "good faith", "good intention", "good intentions"),
    "güvence": ("safeguard", "safeguards", "assurance", "assurances", "guarantee", "guarantees"),
    "değişiklik": ("change", "changes", "modification", "modifications", "revision", "revisions", "amendment", "amendments"),
    "denetim": ("audit", "audits", "inspection", "inspections", "oversight"),
    "yönetim": ("management", "governance", "administration"),
    "sözleşme": ("contract", "contracts", "agreement", "agreements"),
    "şart": ("condition", "conditions", "term", "terms"),
    "kanıt": ("evidence", "proof"),
}


def without_name(text: str, target_name: str) -> str:
    """Remove the target's name, which says nothing about the language of the rest."""
    for part in re.findall(r"[^\W_]+", target_name or ""):
        text = re.sub(rf"\b{re.escape(part)}\b", " ", text, flags=re.IGNORECASE)
    return text


def message_language(text: str, target_name: str = "") -> str:
    """Language of a short user message: 'tr' or 'en'. A Turkish target name does not count."""
    return "tr" if is_turkish_message(without_name(text, target_name)) else "en"


def primary_texts(raw_data_dir: Path, target_name: str) -> List[str]:
    """The subject's own passages from raw_data (no third-party or interlocutor text)."""
    texts: List[str] = []
    if raw_data_dir.exists():
        for path in sorted([*raw_data_dir.glob("*.md"), *raw_data_dir.glob("*.txt")]):
            content = path.read_text(encoding="utf-8", errors="replace")
            passages = extract_target_primary_passages(content, target_name=target_name, source_id=path.name)
            texts.extend(str(p.get("text") or "") for p in passages)
    return texts


def _language_sizes(texts: Iterable[str]) -> Dict[str, int]:
    counts = {"tr": 0, "en": 0}
    for text in texts:
        lang = detect_passage_language(text)
        if lang in counts:
            counts[lang] += len(text)
    return counts


def is_mixed_corpus(texts: Iterable[str]) -> bool:
    """True when the subject wrote a relevant part in Turkish and another one in English."""
    counts = _language_sizes(texts)
    return min(counts.values()) > 0 and max(counts.values()) / sum(counts.values()) < 0.8


def corpus_language(texts: Iterable[str]) -> Optional[str]:
    """Dominant language of the given texts, or None when it is mixed or unknown."""
    counts = _language_sizes(texts)
    total = sum(counts.values())
    if not total:
        return None
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] / total >= 0.8 else None


@lru_cache(maxsize=256)
def _translate_cached(text: str, target_lang: str, provider_id: str) -> Optional[str]:
    answer = call_llm(
        f"Translate this sentence into {_NAMES[target_lang]}:\n{text}",
        system_prompt=(
            "You translate one sentence literally. Keep every negation, quantifier, number, name and the direction "
            "of every verb. Add nothing. Reply with the translation only, on one line, without quotes."
        ),
        temperature=0.0,
        max_tokens=256,
    )
    line = re.sub(r'^["“\']+|["”\']+$', "", str(answer or "").strip())
    # A translation is one short line; anything else is an explanation, an error text or a refusal.
    if not line or "\n" in line or len(line) > 4 * len(text) + 40 or "offline" in line.lower():
        return None
    return line


def translate(text: str, target_lang: str) -> Optional[str]:
    """Translate a short text to 'tr' or 'en' with the active provider; None when unavailable."""
    if target_lang not in _NAMES or not (text or "").strip() or settings.active_provider == "offline":
        return None
    try:
        return _translate_cached(text.strip(), target_lang, settings.active_provider)
    except Exception as exc:
        logger.debug(f"Translation failed: {type(exc).__name__}")
        return None


@lru_cache(maxsize=256)
def _alternatives_cached(text: str, translated: str, target_lang: str, provider_id: str) -> str:
    lang = _NAMES[target_lang]
    return str(
        call_llm(
            f"Original: {text}\n{lang} translation: {translated}",
            system_prompt=(
                f"For each noun, adjective and fixed noun phrase of the {lang} translation, list up to 8 other {lang} "
                "words or phrases that translate the same word or phrase of the original sentence equally well. Give "
                "multi-word expressions their own entry besides their single words. Same meaning only: no "
                "opposites, no broader or narrower terms, no related topics. Leave out verbs, names and numbers. "
                'Reply with one JSON object only: {"word of the translation": ["alternative", ...]}'
            ),
            temperature=0.0,
            max_tokens=1024,
        )
        or ""
    )


def translation_alternatives(text: str, translated: str, target_lang: str) -> Dict[str, List[str]]:
    """
    Other possible translations for the nouns and adjectives of a translated claim; {} when unavailable.

    "değişiklik" may be "modification", "change" or "revision", and a lexical comparison needs the word
    that the corpus uses. Like `translate`, this sends only the user's own claim, never corpus text.
    """
    if target_lang not in _NAMES or settings.active_provider == "offline":
        return {}
    data: Dict[str, Any] = {}
    try:
        answer = _alternatives_cached(text.strip(), translated, target_lang, settings.active_provider)
        data = json.loads(answer[answer.index("{") : answer.rindex("}") + 1])
    except Exception as exc:
        logger.debug(f"No translation alternatives: {type(exc).__name__}")
    result = {
        str(word).strip().lower(): [a.strip() for a in alts if isinstance(a, str) and a.strip()][:8]
        for word, alts in data.items()
        if isinstance(alts, list) and str(word).strip()
    }
    if target_lang == "en":
        # "working remotely" / "remote work": the plain form of the same word.
        for word in re.findall(r"[a-z]+", translated.lower()):
            if word in _NOT_PLAIN_ADVERBS:
                continue
            plain = []
            if word.endswith("ly") and len(word) >= 6:
                plain = [word[:-2]]
            elif word.endswith("ing") and len(word) >= 7:
                plain = [word[:-3], word[:-3] + "e"]
            if plain:
                result.setdefault(word, []).extend(p for p in plain if p not in result.get(word, []))
        original = normalize_text(text)
        for turkish, group in _TR_EN_NOUNS.items():
            # "değişiklik" softens to "değişikliği"
            if re.search(rf"\b{turkish[:-1]}(?:{turkish[-1]}|ğ)", original):
                for word in group:
                    if re.search(rf"\b{word}\b", translated, re.IGNORECASE):
                        known = result.setdefault(word, [])
                        known.extend(g for g in group if g != word and g not in known)
    return result


def search_across_languages(raw_data_dir: Path, query: str, target_name: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """
    Lexical corpus search that also works when the question and the corpus are in different languages.

    Used when vector search finds nothing (for example, the index was built with another embedding
    model). Falls back to the plain search when no translation is needed or possible.
    """
    results = search_raw_corpus_paragraphs(raw_data_dir, query, top_k=top_k, target_name=target_name)
    if results or settings.active_provider == "offline":
        return results
    texts = primary_texts(raw_data_dir, target_name)
    asked = message_language(query, target_name)
    lang = ("en" if asked == "tr" else "tr") if is_mixed_corpus(texts) else corpus_language(texts)
    if not lang or lang == asked:
        return results
    translated = translate(query, lang)
    if not translated:
        return results
    return search_raw_corpus_paragraphs(raw_data_dir, translated, top_k=top_k, target_name=target_name)
