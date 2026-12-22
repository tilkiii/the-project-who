"""
Passage-level speaker attribution, language detection, indirect-speech filtering,
and line-span provenance utilities for who??.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VALID_AUTHORSHIP_MODES = {"auto", "self", "interview", "third_party", "unknown"}

_INTERVIEWER_ROLES = {
    "q", "question", "interviewer", "journalist", "moderator", "host",
    "reporter", "press", "anchor", "editor", "critic",
    "soru", "muhabir", "gazeteci", "sunucu", "moderatör", "moderator",
    "röportajcı", "roportajci", "editör", "editor",
}

_ANSWER_ROLES = {
    "a", "ans", "answer", "cevap", "yanıt", "yanit",
}

_NON_SPEAKER_STRUCTURAL_LABELS = {
    "note", "summary", "principle", "principles", "rule", "rules", "context",
    "section", "chapter", "abstract", "title", "conclusion", "example",
    "examples", "thesis", "claim", "evidence", "status", "result", "results",
    "warning", "tip", "important", "overview", "background", "method",
    "methodology", "observation", "hypotheses", "hypothesis", "step", "phase",
    "part", "axis", "tier", "source", "sources", "date", "published",
    "author", "file_name", "source_type", "source_url", "visibility",
    "authorship_mode", "speaker", "http", "https", "ftp", "mailto", "doi",
    "özet", "ozet", "sonuç", "sonuc", "not", "ilke", "ilkeler", "kural",
    "kurallar", "bölüm", "bolum", "başlık", "baslik", "örnek", "ornek",
    "kanıt", "kanit", "iddia", "madde", "adım", "adim", "yöntem", "yontem",
    "gözlem", "gozlem", "kaynak", "tarih",
}

_TR_DIACRITIC_CHARS = set("çğıöşüÇĞİÖŞÜ")
_TR_FUNCTION_WORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "için", "icin", "ama",
    "fakat", "ancak", "lakin", "değil", "degil", "asla", "hiç", "hic",
    "yok", "gibi", "kadar", "daha", "çünkü", "cunku", "göre", "gore",
    "üzerine", "uzerine", "ben", "biz", "onlar", "olan", "olarak", "kabul",
    "selam", "merhaba", "naber", "nasilsin", "gunaydin", "nerede", "nereli",
    "nereye", "nereden", "hangi", "neden", "nasil", "evet", "hayir", "tamam",
    "olur", "belki", "sanirim", "galiba", "herhalde", "bence", "yarin",
    "bugun", "aksam", "simdi", "zaten", "cok", "sen", "sana", "senin",
    "oturuyorsun", "yasiyorsun", "okuyorsun", "calisiyorsun", "kimsin",
}
_EN_FUNCTION_WORDS = {
    "the", "and", "or", "with", "this", "that", "these", "those", "for",
    "but", "however", "not", "never", "without", "because", "since",
    "according", "we", "they", "our", "their", "are", "was", "were", "have",
}

_SPEAKER_PREFIX_RE = re.compile(
    r"^\*{0,2}([A-ZÇĞİÖŞÜa-zçğıöşü][A-ZÇĞİÖŞÜa-zçğıöşü0-9 ._-]{0,35})\*{0,2}:\*{0,2}\s+(.+)$"
)

_REPORTED_SPEECH_PATTERNS = (
    # Turkish quoted + reported-speech verbs ("'...' dediğini aktardı" / "belirttiğini yazdı")
    re.compile(
        r"['\"“”‘’].+?['\"“”‘’]\s*(?:dediğini|dedigini|söylediğini|soyledigini|"
        r"belirttiğini|belirttigini|ifade ettiğini|ifade ettigini|"
        r"iddia ettiğini|iddia ettigini|savunduğunu|savundugunu)\s+"
        r"(?:aktardı|aktardi|söyledi|soyledi|belirtti|bildirdi|yazdı|yazdi|ileri sürdü|ileri surdu)\b",
        re.IGNORECASE,
    ),
    # Turkish 3rd-person possessive attribution around quoted clause
    re.compile(
        r"\b(?:onun|kendisinin|hedefin|konuşmacının|konusmacinin)\b.*?"
        r"['\"“”‘’].+?['\"“”‘’].*?\b(?:aktardı|aktardi|söyledi|soyledi|"
        r"belirtti|bildirdi|iddia etti|ifade etti|yazdı|yazdi)\b",
        re.IGNORECASE,
    ),
    # Turkish reporter/observer attribution framing
    re.compile(
        r"\b(?:muhabirin|gazetecinin|tanıkların|taniklarin|eleştirmenlerin|"
        r"elestirmenlerin|gözlemcilerin|gozlemcilerin|kaynakların|kaynaklarin)"
        r"\s+aktardığına\s+göre\b",
        re.IGNORECASE,
    ),
    # English indirect reported speech
    re.compile(
        r"\b(?:reporters?|journalists?|critics?|observers?|witnesses?|sources?|analysts?|he|she|they)\s+"
        r"(?:reported|claimed|alleged|wrote|relayed|noted|stated)\s+that\s+"
        r"(?:he|she|they)\s+(?:said|stated|claimed|argued|accepted|rejected|insisted)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bquoted\s+(?:him|her|them)\s+as\s+saying\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\baccording\s+to\s+(?:reporters?|journalists?|critics?|observers?|witnesses?|sources?|analysts?)\b",
        re.IGNORECASE,
    ),
)


def normalize_authorship_mode(authorship: Optional[str]) -> str:
    """Normalize and validate an ingestion authorship mode."""
    mode = str(authorship or "auto").strip().lower()
    if not mode:
        return "auto"
    if mode not in VALID_AUTHORSHIP_MODES:
        raise ValueError(
            f"Unsupported authorship mode '{authorship}'. "
            f"Choose one of: {', '.join(sorted(VALID_AUTHORSHIP_MODES))}."
        )
    return mode


def parse_yaml_frontmatter_and_body(text: str) -> Tuple[Dict[str, str], str, int]:
    """
    Parse optional leading YAML frontmatter, returning
    (metadata_dict_lowercase_keys, remaining_body, body_start_line_1_based).
    """
    raw = text or ""
    lines = raw.splitlines()
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                meta: Dict[str, str] = {}
                for fm_line in lines[1:idx]:
                    if ":" not in fm_line:
                        continue
                    k, v = fm_line.split(":", 1)
                    meta[k.strip().lower()] = v.strip()
                body = "\n".join(lines[idx + 1 :])
                return meta, body, idx + 2
    return {}, raw, 1


def detect_passage_language(text: str) -> str:
    """Detect whether a passage is Turkish ('tr'), English ('en'), or code-switched ('mixed')."""
    if not text or not text.strip():
        return "unknown"
    norm = unicodedata.normalize("NFC", text)
    has_tr_chars = any(ch in _TR_DIACRITIC_CHARS for ch in norm)
    tokens = set(re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", norm.replace("İ", "i").lower()))
    tr_hits = len(tokens & _TR_FUNCTION_WORDS)
    en_hits = len(tokens & _EN_FUNCTION_WORDS)
    if (has_tr_chars or tr_hits >= 1) and en_hits >= 2 and (has_tr_chars or tr_hits >= 2):
        return "mixed"
    if has_tr_chars or tr_hits > en_hits:
        return "tr"
    if en_hits > 0:
        return "en"
    return "en" if re.search(r"[a-zA-Z]", norm) else "unknown"


_TR_QUERY_TOKENS = {
    "selam", "merhaba", "slm", "naber", "nasilsin", "gunaydin",
    "nerede", "nereli", "nereye", "nereden", "hangi", "okul",
    "okulun", "okuyorsun", "okudun", "universite", "bolum",
    "calisiyorsun", "meslek", "oturuyorsun", "yasiyorsun",
    "sehir", "kac", "kim", "kimsin", "kimin", "bulusalim",
    "aksam", "yarin", "bugun", "evet", "hayir", "bence",
    "nasil", "neden", "nedir", "hakkinda", "dusunuyor", "mi", "mu",
    "misin", "musun", "misiniz", "musunuz", "nerelisin", "nerelisiniz", "yasindasin", "evli",
}


def has_english_function_word(text: str) -> bool:
    """True when the text contains at least one unambiguous English function word."""
    return bool(set(re.findall(r"[a-z]+", str(text or "").lower())) & _EN_FUNCTION_WORDS)


def is_turkish_message(text: str) -> bool:
    """True when a user's question or message is Turkish, including Turkish typed without diacritics."""
    msg = str(text or "")
    if detect_passage_language(msg) in ("tr", "mixed") or any(ch in _TR_DIACRITIC_CHARS for ch in msg):
        return True
    return bool(set(re.findall(r"[^\W_]+", msg.replace("İ", "i").lower())) & _TR_QUERY_TOKENS)


def is_reported_indirect_speech(text: str) -> bool:
    """
    Identify quoted/indirect/third-party reported speech lines that should not
    be silently attributed as first-person TARGET_PRIMARY authoring.
    """
    stripped = (text or "").strip()
    if not stripped:
        return False
    if stripped.startswith(">") and "[TARGET_PRIMARY]" not in stripped.upper():
        return True
    for pat in _REPORTED_SPEECH_PATTERNS:
        if pat.search(stripped):
            return True
    return False


def _normalize_speaker_label(label: str) -> str:
    norm = unicodedata.normalize("NFC", str(label or ""))
    return re.sub(r"\s+", " ", norm.replace("İ", "i").lower()).strip()


def _is_target_alias_match(prefix: str, target_name: Optional[str]) -> bool:
    if not target_name:
        return False
    from who.harvest.dialogue_harvester import DialogueHarvester

    return DialogueHarvester(target_alias=target_name).is_target_speaker(prefix)


_SPOOFED_BRACKET_PREFIX_RE = re.compile(
    r"^(?:\[(?:TARGET_PRIMARY|INTERLOCUTOR_CONTEXT|REPORTED_CONTEXT|"
    r"THIRD_PARTY_NARRATIVE|THIRD_PARTY_CONTEXT|ATTRIBUTION_UNKNOWN|"
    r"BIBLIOGRAPHIC_CONTEXT|CANDIDATE_CONTEXT)\]:\s*)+",
    re.IGNORECASE,
)

# Anchored internal diarization role prefix (optional leading [timestamp] brackets allowed)
_INTERNAL_ROLE_LINE_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)*\[(TARGET_PRIMARY|INTERLOCUTOR_CONTEXT|REPORTED_CONTEXT|"
    r"THIRD_PARTY_NARRATIVE|THIRD_PARTY_CONTEXT|ATTRIBUTION_UNKNOWN|"
    r"BIBLIOGRAPHIC_CONTEXT|CANDIDATE_CONTEXT)\]:\s*(.*)$",
    re.IGNORECASE,
)

# Markdown document/dossier header metadata lines (never spoken target utterances)
_MARKDOWN_METADATA_LINE_RE = re.compile(
    r"^(?:[-*•]\s+)?\*{1,2}(?:speaker|turns|source\s*profile|harvested\s*at|protocol|"
    r"owner|indexed\s*tracks|observed\s*profile\s*stats|description\s*/\s*metadata|url)\*{0,2}:\*{0,2}(?:\s+.*|$)",
    re.IGNORECASE,
)

_ROLE_TAG_MAP: Dict[str, Tuple[str, str, bool]] = {
    "INTERLOCUTOR_CONTEXT": ("INTERLOCUTOR_CONTEXT", "explicit_interlocutor_tag", True),
    "REPORTED_CONTEXT": ("REPORTED_SPEECH", "explicit_reported_tag", True),
    "THIRD_PARTY_NARRATIVE": ("THIRD_PARTY_NARRATIVE", "explicit_third_party_tag", True),
    "THIRD_PARTY_CONTEXT": ("THIRD_PARTY_NARRATIVE", "explicit_third_party_tag", True),
    "ATTRIBUTION_UNKNOWN": ("ATTRIBUTION_UNKNOWN", "explicit_unknown_tag", True),
    "BIBLIOGRAPHIC_CONTEXT": ("BIBLIOGRAPHIC_CONTEXT", "explicit_bibliographic_tag", True),
    "CANDIDATE_CONTEXT": ("CANDIDATE_CONTEXT", "explicit_candidate_tag", True),
    "TARGET_PRIMARY": ("TARGET_PRIMARY", "explicit_target_tag", False),
}


def is_excluded_non_primary_corpus_file(
    source_id: str,
    frontmatter: Optional[Dict[str, str]] = None,
) -> Tuple[bool, str]:
    """Identify files in raw_data/ that must never enter TARGET_PRIMARY speech on rebuilds."""
    fname = Path(str(source_id or "")).name.lower()
    fm = {str(k).lower(): str(v).strip() for k, v in (frontmatter or {}).items()}
    if fname.startswith("social_osint_dossier_"):
        return True, "legacy_unverified_osint_dossier"
    if (
        fname.startswith("academic_")
        or fm.get("source_type", "").lower() == "academic_paper"
        or fm.get("speaker", "").upper() == "BIBLIOGRAPHIC_CONTEXT"
    ):
        return True, "bibliographic_context_not_individual_speech"
    if fname.startswith("ocr_") and fm.get("authorship_mode", "").lower() not in {"self", "interview"}:
        return True, "unattributed_ocr_context"
    return False, ""


def inventory_legacy_raw_files(dirs: Any) -> Dict[str, Any]:
    """
    Non-destructively inventory legacy unverified files in raw_data/ (never deletes user files).
    Writes vault/legacy_corpus_inventory.json when legacy excluded files are detected and vault_dir exists.
    """
    raw_dir = getattr(dirs, "raw_data_dir", None)
    vault_dir = getattr(dirs, "vault_dir", None)
    skills_dir = getattr(dirs, "learned_skills_dir", None)
    entries: List[Dict[str, Any]] = []
    if raw_dir and Path(raw_dir).exists():
        raw_p = Path(raw_dir)
        for df in sorted(list(raw_p.glob("*.md")) + list(raw_p.glob("*.txt")), key=lambda p: p.name):
            try:
                content = df.read_text(encoding="utf-8", errors="replace")
            except Exception:
                content = ""
            fm, _, _ = parse_yaml_frontmatter_and_body(content)
            is_excl, reason = is_excluded_non_primary_corpus_file(df.name, fm)
            if is_excl:
                entries.append({
                    "file_name": df.name,
                    "reason": reason,
                    "excluded_from_primary_speech": True,
                })

    compiled_artifacts_present = bool(
        (vault_dir and (Path(vault_dir) / "character.json").exists())
        or (skills_dir and (Path(skills_dir) / "features.json").exists())
    )
    report: Dict[str, Any] = {
        "target": str(getattr(dirs, "target_slug", "") or ""),
        "legacy_excluded_files": entries,
        "compiled_artifacts_present": compiled_artifacts_present,
        "rebuild_recommended": bool(entries and compiled_artifacts_present),
    }
    if entries and vault_dir:
        v_path = Path(vault_dir)
        v_path.mkdir(parents=True, exist_ok=True)
        (v_path / "legacy_corpus_inventory.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return report


# "I", "we" and Turkish first-person verbs and possessives: signs that an unlabelled paragraph goes on with an answer.
_FIRST_PERSON_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|we|we're|we've|my|our|me|us|ben|biz|benim|bizim|bana|bize|beni|bizi|bence|kendim|kendimiz)\b"
)
# The past tense is "-tım" only after a voiceless consonant ("yaptım"), else "-dım": "eğitim" and "artık" are no verbs.
_FIRST_PERSON_TR_VERB_RE = re.compile(
    r"\w{2,}(?:[ıiuü]yor(?:um|uz)|[ae]r[ıi]m|[ıiuü]r[ıiuü]m|[ae]r[ıi]z|[ıiuü]r[ıiuü]z|m[ae]m|m[ae]y[ıi]z|"
    r"(?:(?<=[çfhkpsşt])t|(?<![çfhkpsşt])d)[ıiuü][mk]|[ae]c[ae]ğ[ıi][mz])"
)
# Nouns and adjectives that still look like such a verb.
_TR_NOT_FIRST_PERSON_RE = re.compile(
    r"tamam|hamam|yardım|yatırım|indirim|bildirim|kaldırım|yıldırım|oturum|tasarım|aktarım|onarım|çıkarım|"
    r"sandık|fındık|tanıdık|\w*(?:istik|astik|ostik|ustik|aktik|optik|eptik)"
)


def _is_label(prefix: str, times_seen: int, mode: str) -> bool:
    """True when the words before a colon name a speaker: "Ali: ..." and not "He explained the situation: ..."."""
    if times_seen > 1:
        return True
    # A text the person wrote alone has colons too; there only a label that comes back is a speaker.
    words = prefix.split()
    return mode != "self" and (len(words) == 1 or (len(words) <= 4 and all(w[0].isupper() or w[0].isdigit() for w in words)))


def _sounds_first_person(text: str) -> bool:
    """True when somebody speaks about themselves outside quotation marks."""
    outside = re.sub(r"[\"“”«»][^\"“”«»]*[\"“”«»]", " ", text.replace("’", "'"))
    if _FIRST_PERSON_RE.search(outside.replace("İ", "i").lower()):
        return True
    # "Acele etmem." is too short to be recognised as Turkish, but it has no English word either.
    if detect_passage_language(text) != "tr" and has_english_function_word(text):
        return False
    # The Turkish verb ends its clause; elsewhere the same endings belong to nouns ("yönetim anlayışı").
    for sentence in re.split(r"[.!?…;,\n]+", outside.replace("İ", "i").replace("I", "ı").lower()):
        last = re.findall(r"\w+", sentence)[-1:]
        if last and _FIRST_PERSON_TR_VERB_RE.fullmatch(last[0]) and not _TR_NOT_FIRST_PERSON_RE.fullmatch(last[0]):
            return True
    return False


def segment_passages_with_provenance(
    text: str,
    *,
    target_name: Optional[str] = None,
    authorship: str = "auto",
    source_id: str = "corpus",
    trust_internal_tags: bool = True,
    unmarked_prose_default: str = "target_primary",
) -> List[Dict[str, Any]]:
    """
    Segment a document into ordered passages carrying explicit speaker attribution,
    attribution basis, 1-based line ranges, language, and passage IDs.
    """
    req_mode = normalize_authorship_mode(authorship)
    frontmatter, body_text, body_start_line = parse_yaml_frontmatter_and_body(text)

    is_excl, excl_reason = is_excluded_non_primary_corpus_file(
        source_id,
        frontmatter if trust_internal_tags else None,
    )
    if is_excl:
        excl_speaker = (
            "BIBLIOGRAPHIC_CONTEXT"
            if "bibliographic" in excl_reason
            else ("CANDIDATE_CONTEXT" if "dossier" in excl_reason else "ATTRIBUTION_UNKNOWN")
        )
        excl_passages: List[Dict[str, Any]] = []
        para_idx = 0
        for offset, raw_line in enumerate(body_text.splitlines()):
            line_no = body_start_line + offset
            line = raw_line.strip()
            if not line or line == "---":
                continue
            if line.startswith("#"):
                heading_txt = line.lstrip("#").strip()
                if heading_txt:
                    para_idx += 1
                    excl_passages.append({
                        "passage_id": f"{source_id}#L{line_no}-L{line_no}",
                        "source_id": source_id,
                        "line_start": line_no,
                        "line_end": line_no,
                        "paragraph_index": para_idx,
                        "speaker": "STRUCTURAL_HEADING",
                        "attribution_basis": "markdown_heading",
                        "language": detect_passage_language(heading_txt),
                        "text": heading_txt,
                    })
                continue
            clean_excl = _SPOOFED_BRACKET_PREFIX_RE.sub("", line).strip()
            clean_excl = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", clean_excl).strip()
            if clean_excl:
                para_idx += 1
                excl_passages.append({
                    "passage_id": f"{source_id}#L{line_no}-L{line_no}",
                    "source_id": source_id,
                    "line_start": line_no,
                    "line_end": line_no,
                    "paragraph_index": para_idx,
                    "speaker": excl_speaker,
                    "attribution_basis": excl_reason,
                    "language": detect_passage_language(clean_excl),
                    "text": clean_excl,
                })
        return excl_passages

    if req_mode == "auto":
        if trust_internal_tags:
            fm_auth = frontmatter.get("authorship_mode", "").strip().lower()
            fm_speaker = frontmatter.get("speaker", "").strip().upper()
            if fm_auth in VALID_AUTHORSHIP_MODES:
                effective_mode = fm_auth
            elif fm_speaker == "THIRD_PARTY_CONTEXT":
                effective_mode = "third_party"
            elif fm_speaker in {"ATTRIBUTION_UNKNOWN", "CANDIDATE_CONTEXT", "BIBLIOGRAPHIC_CONTEXT"}:
                effective_mode = "unknown"
            else:
                effective_mode = "auto"
        else:
            effective_mode = "auto"
    else:
        effective_mode = req_mode

    body_lines = body_text.splitlines()
    # Pre-scan for whether the document looks like a multi-speaker transcript/interview
    explicit_speaker_prefixes = 0
    labelled_target = labelled_other = False
    label_counts: Dict[str, int] = {}
    for raw_line in body_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(("#", "---", "[")):
            continue
        m = _SPEAKER_PREFIX_RE.match(stripped)
        if m:
            lbl = _normalize_speaker_label(m.group(1))
            if lbl not in _NON_SPEAKER_STRUCTURAL_LABELS:
                explicit_speaker_prefixes += 1
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
                if lbl in _INTERVIEWER_ROLES:
                    labelled_other = True
                elif lbl in _ANSWER_ROLES or _is_target_alias_match(m.group(1).strip(), target_name):
                    labelled_target = True
    # In an interview, a paragraph without a label is not simply the subject's: it may be the introduction, the
    # reporter's narration or the rest of a question.
    is_interview = effective_mode == "interview" or (effective_mode == "auto" and labelled_other and explicit_speaker_prefixes >= 2)
    has_labels = labelled_target or labelled_other
    name_words = re.findall(r"[^\W_]+", target_name or "")
    full_name_re = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name_words)) + r"(?!\w)") if len(name_words) > 1 else None

    passages: List[Dict[str, Any]] = []
    in_non_target_block = False
    active_non_target_tag = "INTERLOCUTOR_CONTEXT"
    active_non_target_basis = "interlocutor_block"
    para_idx = 0
    turn_seq = 0
    contiguous_target_group = 0
    prev_emitted_speaker: Optional[str] = None
    last_turn: Optional[str] = None  # who had the last labelled turn: "target", "other" or nobody yet

    def _emit_passage(
        *,
        line_no: int,
        speaker: str,
        attribution_basis: str,
        text_val: str,
    ) -> None:
        nonlocal para_idx, turn_seq, contiguous_target_group, prev_emitted_speaker
        para_idx += 1
        turn_seq += 1
        group_id: Optional[int] = None
        if speaker == "TARGET_PRIMARY":
            if prev_emitted_speaker != "TARGET_PRIMARY":
                contiguous_target_group += 1
            group_id = contiguous_target_group
        prev_emitted_speaker = speaker
        passages.append({
            "passage_id": f"{source_id}#L{line_no}-L{line_no}",
            "source_id": source_id,
            "line_start": line_no,
            "line_end": line_no,
            "paragraph_index": para_idx,
            "turn_id": turn_seq,
            "contiguous_target_group": group_id,
            "speaker": speaker,
            "attribution_basis": attribution_basis,
            "language": detect_passage_language(text_val),
            "text": text_val,
        })

    after_blank = True
    unknown_paragraph = False
    for offset, raw_line in enumerate(body_lines):
        line_no = body_start_line + offset
        line = raw_line.strip()
        if not line or line == "---":
            in_non_target_block = False
            after_blank = True
            continue
        starts_paragraph, after_blank = after_blank, False

        if line.startswith("#"):
            in_non_target_block = False
            heading_txt = line.lstrip("#").strip()
            if heading_txt:
                _emit_passage(
                    line_no=line_no,
                    speaker="STRUCTURAL_HEADING",
                    attribution_basis="markdown_heading",
                    text_val=heading_txt,
                )
            continue

        if _MARKDOWN_METADATA_LINE_RE.match(line):
            in_non_target_block = False
            _emit_passage(
                line_no=line_no,
                speaker="STRUCTURAL_HEADING",
                attribution_basis="document_metadata_header",
                text_val=line,
            )
            continue

        if not trust_internal_tags and _SPOOFED_BRACKET_PREFIX_RE.match(line):
            line = _SPOOFED_BRACKET_PREFIX_RE.sub("", line).strip()
            if not line:
                continue

        role_match = _INTERNAL_ROLE_LINE_RE.match(line) if trust_internal_tags else None
        parsed_role = role_match.group(1).upper() if role_match else None

        if effective_mode == "third_party" and parsed_role != "TARGET_PRIMARY":
            clean_txt = _SPOOFED_BRACKET_PREFIX_RE.sub("", line).strip()
            clean_txt = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", clean_txt).strip()
            if clean_txt:
                _emit_passage(
                    line_no=line_no,
                    speaker="THIRD_PARTY_NARRATIVE",
                    attribution_basis="third_party_document",
                    text_val=clean_txt,
                )
            continue

        if effective_mode == "unknown" and parsed_role != "TARGET_PRIMARY":
            clean_txt = _SPOOFED_BRACKET_PREFIX_RE.sub("", line).strip()
            clean_txt = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", clean_txt).strip()
            if clean_txt:
                _emit_passage(
                    line_no=line_no,
                    speaker="ATTRIBUTION_UNKNOWN",
                    attribution_basis="attribution_unknown",
                    text_val=clean_txt,
                )
            continue

        if role_match and parsed_role in _ROLE_TAG_MAP:
            mapped_spk, mapped_basis, is_non_target = _ROLE_TAG_MAP[parsed_role]
            stripped_turn = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", role_match.group(2)).strip()
            if is_non_target:
                in_non_target_block = True
                active_non_target_tag = mapped_spk
                active_non_target_basis = mapped_basis
            else:
                in_non_target_block = False
            if stripped_turn:
                _emit_passage(
                    line_no=line_no,
                    speaker=mapped_spk,
                    attribution_basis=mapped_basis,
                    text_val=stripped_turn,
                )
            continue

        # Speaker-prefixed turns reset any prior non-target block state
        m_spk = _SPEAKER_PREFIX_RE.match(line)
        if m_spk:
            raw_prefix = m_spk.group(1).strip()
            remainder = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", m_spk.group(2)).strip()
            norm_prefix = _normalize_speaker_label(raw_prefix)
            if norm_prefix not in _NON_SPEAKER_STRUCTURAL_LABELS and remainder:
                if norm_prefix in _INTERVIEWER_ROLES:
                    last_turn, unknown_paragraph = "other", False
                    in_non_target_block = True
                    active_non_target_tag = "INTERLOCUTOR_CONTEXT"
                    active_non_target_basis = "interviewer_question"
                    _emit_passage(
                        line_no=line_no,
                        speaker="INTERLOCUTOR_CONTEXT",
                        attribution_basis="interviewer_question",
                        text_val=remainder,
                    )
                    continue

                if norm_prefix in _ANSWER_ROLES:
                    last_turn, unknown_paragraph = "target", False
                    in_non_target_block = False
                    _emit_passage(
                        line_no=line_no,
                        speaker="TARGET_PRIMARY",
                        attribution_basis="interview_answer_turn",
                        text_val=remainder,
                    )
                    continue

                if target_name and _is_target_alias_match(raw_prefix, target_name):
                    last_turn, unknown_paragraph = "target", False
                    in_non_target_block = False
                    _emit_passage(
                        line_no=line_no,
                        speaker="TARGET_PRIMARY",
                        attribution_basis="explicit_target_turn",
                        text_val=remainder,
                    )
                    continue

                if target_name and (
                    effective_mode == "interview"
                    or (explicit_speaker_prefixes >= 2 and _is_label(raw_prefix, label_counts.get(norm_prefix, 0), effective_mode))
                ):
                    # "Two things matter: ..." looks like a label once; the label of a speaker comes back.
                    if label_counts.get(norm_prefix, 0) > 1:
                        last_turn, unknown_paragraph = "other", False
                    in_non_target_block = True
                    active_non_target_tag = "INTERLOCUTOR_CONTEXT"
                    active_non_target_basis = "other_named_speaker"
                    _emit_passage(
                        line_no=line_no,
                        speaker="INTERLOCUTOR_CONTEXT",
                        attribution_basis="other_named_speaker",
                        text_val=remainder,
                    )
                    continue

        if in_non_target_block:
            clean_cont = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", line).strip()
            if clean_cont:
                _emit_passage(
                    line_no=line_no,
                    speaker=active_non_target_tag,
                    attribution_basis=active_non_target_basis,
                    text_val=clean_cont,
                )
            continue

        clean_txt = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", line).strip()
        if not clean_txt:
            continue

        if is_reported_indirect_speech(clean_txt):
            clean_quote_stripped = re.sub(r"^>\s*", "", clean_txt).strip() or clean_txt
            _emit_passage(
                line_no=line_no,
                speaker="REPORTED_SPEECH",
                attribution_basis="reported_indirect_speech",
                text_val=clean_quote_stripped,
            )
            continue

        if is_interview:
            if starts_paragraph:
                if last_turn == "target":
                    named = bool(full_name_re and full_name_re.search(clean_txt))  # "Ada Kaya then left."
                    unknown_paragraph = named or not _sounds_first_person(clean_txt)
                else:
                    # The introduction, the rest of a question, or an interview without any label. Only where no
                    # answer has a label can the paragraph after a question be the answer.
                    unknown_paragraph = labelled_target or last_turn is None or not has_labels
            if unknown_paragraph:
                rest_of_question = last_turn == "other"
                _emit_passage(
                    line_no=line_no,
                    speaker="INTERLOCUTOR_CONTEXT" if rest_of_question else "ATTRIBUTION_UNKNOWN",
                    attribution_basis="unlabelled_after_question" if rest_of_question else "unlabelled_in_interview",
                    text_val=clean_txt,
                )
                continue

        if effective_mode == "unknown" or (effective_mode == "auto" and unmarked_prose_default == "unknown"):
            spk_default = "ATTRIBUTION_UNKNOWN"
            basis_default = "attribution_unknown"
        else:
            spk_default = "TARGET_PRIMARY"
            basis_default = "explicit_self_authored" if effective_mode == "self" else "unmarked_primary_prose"
        _emit_passage(
            line_no=line_no,
            speaker=spk_default,
            attribution_basis=basis_default,
            text_val=clean_txt,
        )

    return passages


def format_provenance_markdown(passages: List[Dict[str, Any]]) -> str:
    """Serialize passages with explicit speaker/provenance tags for downstream isolation."""
    lines: List[str] = []
    for p in passages:
        spk = p.get("speaker", "TARGET_PRIMARY")
        txt = str(p.get("text") or "").strip()
        if not txt:
            continue
        if spk == "STRUCTURAL_HEADING":
            lines.append(f"# {txt}")
        elif spk == "TARGET_PRIMARY":
            lines.append(f"[TARGET_PRIMARY]: {txt}")
        elif spk == "REPORTED_SPEECH":
            lines.append(f"[REPORTED_CONTEXT]: {txt}")
        elif spk == "THIRD_PARTY_NARRATIVE":
            lines.append(f"[THIRD_PARTY_NARRATIVE]: {txt}")
        elif spk == "ATTRIBUTION_UNKNOWN":
            lines.append(f"[ATTRIBUTION_UNKNOWN]: {txt}")
        elif spk in ("BIBLIOGRAPHIC_CONTEXT", "CANDIDATE_CONTEXT"):
            lines.append(f"[{spk}]: {txt}")
        else:
            lines.append(f"[INTERLOCUTOR_CONTEXT]: {txt}")
    return "\n\n".join(lines)


def extract_target_primary_passages(
    text: str,
    *,
    target_name: Optional[str] = None,
    authorship: str = "auto",
    source_id: str = "corpus",
) -> List[Dict[str, Any]]:
    """Return only verified TARGET_PRIMARY passages (excluding headings, interlocutors, reported speech, and third-party narrative)."""
    return [
        p
        for p in segment_passages_with_provenance(
            text,
            target_name=target_name,
            authorship=authorship,
            source_id=source_id,
        )
        if p.get("speaker") == "TARGET_PRIMARY"
    ]
