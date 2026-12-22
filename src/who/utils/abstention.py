"""
Detect honest "the records do not say" statements in generated text (English and Turkish).

An abstention makes no claim about the subject, so it must be neither rejected as unsupported nor
rewarded with the confidence of a real answer. Detection is per sentence and deliberately narrow: a
sentence that also carries a contrasting statement ("... not in my records, but I live in X") is not
an abstention.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

_EN_SOURCE = (
    r"(?:records?|corpus|data|information|documents?|texts?|sources?|evidence|passages?|quotes?|logs?|parameters?|"
    r"knowledge\s+(?:graph|base)|files?|materials?)"
)
_EN_GAP = r"(?:\W+\w+){0,4}?\W+"

_EN_PATTERNS = [
    # "there is no mention / data / information ..."
    r"\bno\s+(?:\w+\s+){0,2}(?:mention|data|information|records?|details?|evidence|documentation|reference|indication)\b",
    # "my records / the corpus do(es) not say / mention / contain ..."
    rf"\b{_EN_SOURCE}\b{_EN_GAP}(?:do|does|did)(?:\s+not|n't)\s+(?:\w+\s+)?"
    r"(?:say|mention|contain|include|specify|indicate|cover|show|state|provide|reveal|address|answer|disclose|record|document)\b",
    # "that is not in my records", "not mentioned in the corpus"
    rf"\b(?:not|isn't|aren't|never)\s+(?:\w+\s+)?(?:mentioned|specified|documented|recorded|stated|available|present|found|covered|represented)\b"
    rf"(?:\W+\w+){{0,3}}?\W+{_EN_SOURCE}\b",
    rf"\b(?:not|isn't|aren't)\s+in\s+(?:\w+\s+){{0,2}}{_EN_SOURCE}\b",
    # "I cannot verify that from my records"
    rf"\b(?:cannot|can't|unable\s+to)\s+(?:verify|confirm|determine|answer)\b(?:\W+\w+){{0,8}}?\W+{_EN_SOURCE}\b",
]

_TR_SOURCE = r"(?:kay[ıi]t|korpus|veri|bilgi|metin|metn|kaynak|kaynağ|belge|kan[ıi]t|al[ıi]nt[ıi]|pasaj)\w*"
_TR_ABSENT = (
    r"(?:yok|yoktur|bulunmuyor|bulunmamaktad[ıi]r|bulunmad[ıi]|bulunamad[ıi]|"
    r"yer\s+alm[ıi]yor|yer\s+almamaktad[ıi]r|geçmiyor|gecmiyor|geçmemektedir|"
    r"içermiyor|icermiyor|içermemektedir|belirtilmiyor|belirtilmemiş|belirtilmemis|belirtilmemektedir)"
)
_TR_PATTERNS = [
    # "bilgi yok", "kayıtlarımda yok": the source word directly precedes the absence word, so
    # "kayıtlarıma göre çocuğum yok" (a claim) does not match.
    rf"\b{_TR_SOURCE}\s+(?:mevcut\s+)?{_TR_ABSENT}\b",
    rf"\b{_TR_SOURCE}\s+(?:mevcut\s+)?değil(?:dir)?\b",
    # "kayıtlarımda nerede yaşadığım belirtilmiyor": passive absence verbs are unambiguous at a distance.
    rf"\b{_TR_SOURCE}\b.*\b(?:bulunmuyor|bulunmamaktad[ıi]r|yer\s+alm[ıi]yor|yer\s+almamaktad[ıi]r|"
    r"geçmiyor|gecmiyor|içermiyor|icermiyor|belirtilmiyor|belirtilmemiş|belirtilmemektedir)\b",
    # "Verilen pasajlar bu soruyu yanıtlamıyor": the sources are the subject of the sentence.
    rf"^\W*(?:(?:verilen|verdiğiniz|sunulan|eldeki|mevcut|bu|yukar[ıi]daki|incelenen)\s+){{0,2}}{_TR_SOURCE}\b.*\b"
    r"(?:yan[ıi]tla|cevapla|(?:yan[ıi]t|cevap)\s+ver|söyle|değin|söz\s+et|bahset|aç[ıi]kla|göster)"
    r"m(?:[ıiuü]yor|emektedir|amaktad[ıi]r)\b",
    rf"\b{_TR_SOURCE}\b.*\b(?:doğrulayam[ıi]yorum|dogrulayamiyorum|doğrulanam[ıi]yor|dogrulanamiyor)\b",
]

_ABSTENTION_RE = re.compile("|".join(_EN_PATTERNS + _TR_PATTERNS), re.IGNORECASE)
_CONTRAST_RE = re.compile(
    r";|\b(?:but|however|although|though|yet|still|nevertheless|except|rather|instead|"
    r"ama|fakat|ancak|lakin|yine\s+de|bununla\s+birlikte|aksine|oysa)\b",
    re.IGNORECASE,
)
# Conjunctions that can attach an independent first-person claim to the abstention.
_ATTACHED_CLAIM_RE = re.compile(
    r"\b(?:and|so)\s+(?:i|we|he|she|they|my|his|her|their)\b|[,:—–]\s*(?:i|we|he|she|they)\s+\w+",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    """Split text into non-empty trimmed sentences."""
    return [s.strip() for s in _SENTENCE_RE.split(str(text or "")) if s and s.strip()]


def is_abstention_sentence(sentence: str) -> bool:
    """True when the sentence only says that the sources do not contain the requested information."""
    norm = unicodedata.normalize("NFC", str(sentence or "")).replace("İ", "i").replace("’", "'")
    if not _ABSTENTION_RE.search(norm):
        return False
    return not (_CONTRAST_RE.search(norm) or _ATTACHED_CLAIM_RE.search(norm))


def abstention_sentences(text: str) -> List[str]:
    """Return the abstaining sentences of a reply, in order."""
    return [s for s in split_sentences(text) if is_abstention_sentence(s)]


_NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "iki", "üç", "uc", "dört", "dort", "beş", "bes", "altı", "alti", "yedi", "sekiz", "dokuz", "on",
}


def introduces_specifics(sentence: str, allowed_text: str = "") -> bool:
    """
    True when a sentence contains a number or a proper name that `allowed_text` does not.

    "My records do not mention my daughter Ayşe" abstains and leaks an invented fact at the same time.
    """
    allowed = {t.lower() for t in re.findall(r"[^\W_]+", allowed_text or "")} | {"i"}
    for pos, tok in enumerate(re.findall(r"[^\W_]+", sentence or "")):
        low = tok.lower()
        if low in allowed:
            continue
        if any(ch.isdigit() for ch in tok) or (pos > 0 and low in _NUMBER_WORDS and low != "on"):
            return True
        if pos > 0 and tok[:1].isupper():
            return True
    return False


_CITED_TURN_RE = re.compile(
    r"^\W*(?:however|nevertheless|that\s+said|still|ancak|fakat|bununla\s+birlikte|yine\s+de)\b", re.IGNORECASE
)


_SOURCE_FIRST_RE = re.compile(rf"^\W*(?:(?:the|these|this|bu)\s+)?(?:{_EN_SOURCE}\b|{_TR_SOURCE})", re.IGNORECASE)


def _abstains_then_describes_source(sentence: str) -> bool:
    """"... yer almamaktadır; metin yalnızca X'i anlatmaktadır": says what the text is about, not an answer."""
    head, sep, rest = sentence.partition(";")
    return bool(sep) and is_abstention_sentence(head) and bool(_SOURCE_FIRST_RE.match(rest))


def is_abstaining_answer(text: str) -> bool:
    """
    True when an answer opens by saying the sources do not cover the question.

    If a later sentence turns around ("However, ... [P1]") and cites a passage, the answer does give
    evidence after all and is not treated as an abstention.
    """
    sents = split_sentences(text)
    if not sents or not (is_abstention_sentence(sents[0]) or _abstains_then_describes_source(sents[0])):
        return False
    return not any(
        _CITED_TURN_RE.search(s) and re.search(r"\[P\d+[^\]]*\]", s, re.IGNORECASE) for s in sents[1:]
    )
