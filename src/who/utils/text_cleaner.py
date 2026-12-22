"""
Text cleaning, normalization, speaker token parsing, and slug sanitization.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

_TURKISH_SLUG_TRANS = str.maketrans({
    "ı": "i",
    "İ": "I",
    "ğ": "g",
    "Ğ": "G",
    "ş": "s",
    "Ş": "S",
    "ç": "c",
    "Ç": "C",
    "ö": "o",
    "Ö": "O",
    "ü": "u",
    "Ü": "U",
})


def sanitize_slug(name: str) -> str:
    """Convert any target name or string into a filesystem and URL-safe slug."""
    if not name:
        return "unnamed_target"
    text = name.translate(_TURKISH_SLUG_TRANS)
    # Normalize unicode
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    # Lowercase and replace non-alphanumeric with underscores
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    slug = re.sub(r"[-\s]+", "_", text)
    return slug or "unnamed_target"


def clean_text(text: str) -> str:
    """Normalize whitespace, remove control chars, and clean markdown/html artifacts."""
    if not text:
        return ""
    # Normalize unicode
    text = unicodedata.normalize("NFKC", text)
    # Remove control characters except newlines/tabs
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or not unicodedata.category(ch).startswith("C"))
    # Replace carriage returns
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Condense horizontal whitespace per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Condense excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_diarized_segments(transcript: str) -> List[Dict[str, str]]:
    """
    Parse a transcript containing speaker attribution tokens:
    e.g., [TARGET_PRIMARY]: "..." or [INTERLOCUTOR_CONTEXT]: "..."
    Returns a list of dictionaries with 'speaker', 'role', and 'text'.
    """
    pattern = re.compile(r"\[(TARGET_PRIMARY|INTERLOCUTOR_CONTEXT|[\w\s_-]+)\]:\s*([^\n]+(?:\n(?!\[[\w\s_-]+\]:)[^\n]+)*)", re.IGNORECASE)
    segments = []
    matches = list(pattern.finditer(transcript))

    if matches:
        for m in matches:
            raw_speaker = m.group(1).strip()
            content = m.group(2).strip()
            role = "target" if "target" in raw_speaker.lower() or "primary" in raw_speaker.lower() else "interlocutor"
            segments.append({
                "speaker": raw_speaker,
                "role": role,
                "text": content,
            })
    else:
        # If no speaker markers exist, treat entire text as target document
        cleaned = clean_text(transcript)
        if cleaned:
            segments.append({
                "speaker": "TARGET_PRIMARY",
                "role": "target",
                "text": cleaned,
            })
    return segments


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    metadata: Dict[str, str] | None = None,
) -> List[Dict[str, str]]:
    """
    Split text into overlapping chunks, preserving sentence boundaries where possible.
    Returns list of chunk objects with content and inherited metadata.
    """
    meta = metadata or {}
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = []
    current_len = 0

    for sentence in sentences:
        s_len = len(sentence)
        if current_len + s_len > chunk_size and current_chunk:
            chunk_str = " ".join(current_chunk)
            chunks.append({
                "text": chunk_str,
                **meta,
            })
            # Overlap handling
            overlap_sentences = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) < chunk_overlap:
                    overlap_sentences.insert(0, s)
                    overlap_len += len(s)
                else:
                    break
            current_chunk = overlap_sentences
            current_len = overlap_len

        current_chunk.append(sentence)
        current_len += s_len

    if current_chunk:
        chunk_str = " ".join(current_chunk)
        chunks.append({
            "text": chunk_str,
            **meta,
        })
    return chunks


def redact_pii(text: str) -> str:
    """
    Scrub personally identifiable information (PII) from private chat logs:
    - Phone numbers (Turkish & International)
    - Email addresses
    - IBANs and 16-digit credit card numbers
    - National ID numbers (TCKN 11-digit)
    - Private WhatsApp/Telegram invite links
    """
    if not text:
        return ""

    sanitized = text

    # 1. Email Addresses
    sanitized = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "[REDACTED_EMAIL]",
        sanitized,
    )

    # 2. IBAN & Credit Cards
    sanitized = re.sub(
        r"\bTR\d{2}(?:\s*\d{4}){5}\s*\d{2}\b",
        "[REDACTED_IBAN]",
        sanitized,
        flags=re.IGNORECASE,
    )
    sanitized = re.sub(
        r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
        "[REDACTED_CARD]",
        sanitized,
    )

    # 3. WhatsApp & Telegram Invite Links
    sanitized = re.sub(
        r"https?://chat\.whatsapp\.com/[A-Za-z0-9]+",
        "[REDACTED_CHAT_LINK]",
        sanitized,
    )
    sanitized = re.sub(
        r"https?://t\.me/[A-Za-z0-9_+]+",
        "[REDACTED_TELEGRAM_LINK]",
        sanitized,
    )

    # 4. Phone Numbers (International and Turkish formats)
    # +90 5xx xxx xx xx, 05xx xxx xx xx, 5xx xxx xx xx
    sanitized = re.sub(
        r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{2}[-.\s]?\d{2}\b",
        "[REDACTED_PHONE]",
        sanitized,
    )

    # 5. National ID numbers (11 digits preceded by keyword or standalone)
    sanitized = re.sub(
        r"\b(?:tc|tckn|kimlik)?\s*([1-9]\d{10})\b",
        "[REDACTED_ID]",
        sanitized,
        flags=re.IGNORECASE,
    )

    return sanitized


def is_boilerplate_or_junk(text: str, min_length: int = 25) -> bool:
    """Detect whether a text snippet is web footer, copyright boilerplate, cookie policy, or UI junk."""
    if not text:
        return True
    t_clean = text.strip().lower()
    if len(t_clean) < min_length:
        return True

    junk_patterns = [
        r"all rights reserved",
        r"tüm hakları saklıdır",
        r"aboneliğiniz başarıyla tamamlandı",
        r"haber bültenine abone",
        r"çerez politikası",
        r"cookie policy",
        r"gizlilik politikası",
        r"privacy policy",
        r"kullanım koşulları",
        r"terms of use",
        r"terms of service",
        r"copyright\s*©",
        r"©\s*\d{4}",
        r"site haritası",
        r"bizi takip edin",
        r"follow us on",
        r"click here to subscribe",
        r"tebrikler\s*!",
        r"^\s*(?:[-*•]\s*)?\*{0,2}(?:speaker|turns|harvested at|source profile|protocol)\*{0,2}\s*:",
        r"\[target_primary\]\s+only",
        r"pii redacted,\s*media/copypasta filtered",
    ]
    for pat in junk_patterns:
        if re.search(pat, t_clean):
            return True

    letters = sum(1 for c in t_clean if c.isalpha())
    if letters / max(len(t_clean), 1) < 0.4:
        return True

    return False


def extract_quotes(text: str, query: str, max_quotes: int = 3) -> List[str]:
    """Find exact or highly relevant sentences in text matching query keywords."""
    if not text or not query:
        return []
    keywords = [k.lower() for k in query.split() if len(k) > 3]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    scored: List[Tuple[int, str]] = []

    for s in sentences:
        s_clean = s.strip()
        if len(s_clean) < 20:
            continue
        s_lower = s_clean.lower()
        score = sum(1 for kw in keywords if kw in s_lower)
        if score > 0:
            scored.append((score, s_clean))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [s[1] for s in scored[:max_quotes]]


def _tokenize_search_terms(text: str) -> List[str]:
    norm = unicodedata.normalize("NFC", str(text or "").replace("İ", "i")).lower()
    return re.findall(r"[^\W_]{3,}", norm, re.UNICODE)


def _search_words(text: str) -> List[str]:
    """Like `_tokenize_search_terms`, with two-letter words ("et", "su", "ev")."""
    norm = unicodedata.normalize("NFC", str(text or "").replace("İ", "i")).lower()
    return re.findall(r"[^\W\d_]{2,}|[^\W_]{3,}", norm, re.UNICODE)


def _derive_target_name_exclusions(target_name: str | None) -> set[str]:
    """Return lowercase target-name tokens to strip when target_name acts as a person reference in a query."""
    if not target_name:
        return set()
    return set(_tokenize_search_terms(target_name))


# Short words count in a search ("car", "eat", "çay"), except those that say nothing about the subject.
_SEARCH_STOPWORDS = set(
    "the and but for not are was were has had have does did his her him she they them their this that these those with from "
    "you your our its who whom what when where which why how can may will would than then too very own about into over "
    "bir için ile ama hem çok daha gibi kadar değil var yok ben sen biz siz onu ona onun onlar bunu buna bunun şey her "
    "hiç asla never always often only ve de da ki mi mı mu mü ne en ya bu şu of to in on at by or as is it be he we me my us "
    "an am no do if so up".split()
)


def search_terms(query: str, excluded: Iterable[str] = ()) -> set[str]:
    """The words of a query that say something: no stopwords and no part of the subject's name."""
    names = [ex for ex in excluded if len(ex) >= 3]
    return {
        tok
        for tok in _search_words(query)
        if tok not in _SEARCH_STOPWORDS and tok not in excluded and not any(tok.startswith(ex) for ex in names)
    }


def _matching_words(token: str, vocabulary: set[str]) -> set[str]:
    """The corpus words that are a form of the search word: "sells" / "sell", "arabasını" / "arabamı"."""
    from who.utils.word_forms import same_base

    return {
        w
        for w in vocabulary
        if w == token
        or (len(token) >= 5 and w.startswith(token[:5]))
        or (w[0] == token[0] and (same_base(token, w, "en") or same_base(token, w, "tr")))
    }


def search_raw_corpus_paragraphs(
    raw_data_dir: Path,
    query: str,
    top_k: int = 4,
    *,
    target_name: str | None = None,
    exclude_terms: set[str] | List[str] | Tuple[str, ...] | None = None,
    all_terms: bool = False,
) -> List[Dict[str, Any]]:
    """
    Lexical paragraph search across raw_data/*.md|*.txt strictly limited to TARGET_PRIMARY passages.

    With `all_terms`, only passages that contain every word of the query (in any form) are returned.
    """
    if not raw_data_dir or not raw_data_dir.exists() or not query.strip():
        return []

    from who.utils.provenance import extract_target_primary_passages

    excluded = _derive_target_name_exclusions(target_name)
    if exclude_terms:
        excluded.update(t.lower() for t in exclude_terms if t)

    q_tokens = search_terms(query, excluded)
    if not q_tokens:
        return []

    files = sorted(list(raw_data_dir.glob("*.md")) + list(raw_data_dir.glob("*.txt")))
    found: List[Tuple[str, set[str], str, Dict[str, Any]]] = []
    seen_texts: set[str] = set()

    for fpath in files:
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        target_passages = extract_target_primary_passages(content, target_name=target_name, source_id=fpath.name)
        for p in target_passages:
            block = re.sub(r"^(?:>|[-*]|\d+\.)\s*", "", str(p.get("text") or "")).strip()
            if len(block.split()) < 2 or is_boilerplate_or_junk(block, min_length=8):
                continue
            if block in seen_texts:
                continue
            seen_texts.add(block)
            found.append((block, set(_search_words(block)), fpath.name, p))

    vocabulary = set().union(*(words for _, words, _, _ in found)) if found else set()
    forms = [_matching_words(tok, vocabulary) for tok in q_tokens]
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for block, words, file_name, p in found:
        hits = sum(1 for form in forms if form & words)
        if not hits or (all_terms and hits < len(forms)):
            continue
        scored.append((
            hits,
            {
                "text": block,
                "metadata": {
                    "source_id": file_name,
                    "passage_id": p.get("passage_id", f"{file_name}#L1-L1"),
                    "line_start": int(p.get("line_start", 1)),
                    "line_end": int(p.get("line_end", 1)),
                    "speaker": "TARGET_PRIMARY",
                    "attribution_basis": p.get("attribution_basis", "unmarked_primary_prose"),
                    "language": p.get("language", "unknown"),
                },
                "similarity_score": round(min(0.85, 0.45 + (0.10 * hits)), 3),
            },
        ))

    scored.sort(key=lambda item: (item[0], item[1]["similarity_score"]), reverse=True)
    return [item[1] for item in scored[:top_k]]
