"""
Clause-scoped stance analysis shared by the chat referee and the explainability engine.

A contradiction is only reported when two sentences talk about the same thing (strong content-term
overlap) AND either their stance verbs point in opposite directions, or a negation applies to one of
the shared terms in one sentence but not in the other. Sharing two words while one sentence happens to
contain "never" somewhere else is NOT a contradiction.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional, Set

NEGATION_TOKENS = {
    "never", "not", "no", "none", "neither", "nor", "without", "cannot",
    "cant", "can't", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
    "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't", "isnt", "isn't",
    "arent", "aren't", "wasnt", "wasn't",
    "asla", "değil", "degil", "yok", "yoktur", "hayır", "hayir", "olmaz", "olmayan", "hiç", "hic",
}

TR_NEG_SUFFIXES = (
    "mez", "maz", "miyor", "mıyor", "muyor", "müyor", "miyorum", "mıyorum",
    "medi", "madı", "medim", "madım", "mem", "mam", "meyiz", "mayız",
    "mezler", "mazlar", "miyoruz", "mıyoruz", "muyoruz", "müyoruz", "muyorum", "müyorum",
    "miyorlar", "mıyorlar", "muyorlar", "müyorlar", "medik", "madık", "mediler", "madılar",
    "meyecek", "mayacak", "meyeceğim", "mayacağım", "meyeceğiz", "mayacağız",
)
# These only look like a negative verb.
_TR_NOT_NEGATED = {"tamam", "namaz", "hamam", "komedi", "yaramaz"}

POSITIVE_VERBS = {
    "support", "supports", "supported", "supporting", "accept", "accepts", "accepted",
    "approve", "approves", "approved", "allow", "allows", "allowed", "trusts",
    "endorse", "endorses", "endorsed", "advocate", "advocates", "favor", "favors",
    "embrace", "embraces", "agree", "agrees", "welcome", "welcomes", "sign", "signs",
    "destek", "destekle", "destekler", "destekliyor", "destekliyorum", "destekliyoruz",
    "kabul", "onayla", "onaylar", "onaylıyorum", "savunur", "benimser",
}

NEGATIVE_VERBS = {
    "reject", "rejects", "rejected", "rejecting", "oppose", "opposes", "opposed",
    "refuse", "refuses", "refused", "forbid", "forbids", "distrust", "distrusts",
    "veto", "vetoes", "condemn", "condemns", "ban", "bans", "avoid", "avoids",
    "reddet", "reddeder", "reddediyorum", "reddediyoruz", "karşı", "kaçınır",
}

GLUE = {
    "this", "that", "these", "those", "with", "from", "into", "about", "have", "will",
    "would", "could", "should", "they", "their", "them", "there", "here", "very", "also",
    "only", "when", "what", "which", "your", "were", "been", "being", "does", "target",
    "person", "subject", "bunu", "şunu", "için", "icin", "gibi", "daha", "olan", "olarak",
}

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)
_CLAUSE_SPLIT_RE = re.compile(r"[;,:()—–]|\s-\s|\bbut\b|\bhowever\b|\bwhereas\b|\bama\b|\bfakat\b")
_NEG_WINDOW = 6


def normalize_text(text: str) -> str:
    """Lowercase, NFC-normalize, unify quotes/ellipses and collapse whitespace (for verbatim checks)."""
    t = unicodedata.normalize("NFC", str(text or ""))
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("…", " ")
    t = t.replace("İ", "i").lower()
    t = re.sub(r"[\"*_`]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def stem(token: str) -> str:
    """Very light English plural/3rd-person stemming so 'audits'/'audit' and 'trusts'/'trust' match."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _is_tr_negated(tok: str) -> bool:
    return len(tok) >= 5 and tok.endswith(TR_NEG_SUFFIXES) and tok not in _TR_NOT_NEGATED


@dataclass
class StanceProfile:
    """Content terms of a sentence, the subset under negation scope, and the stance-verb polarity."""

    content: Set[str] = field(default_factory=set)
    negated: Set[str] = field(default_factory=set)
    polarity: int = 0


def analyze_stance(sentence: str, ignore_terms: Optional[Iterable[str]] = None) -> StanceProfile:
    """
    Build a clause-scoped stance profile.

    * A negation token negates the next few tokens of its own clause. If it reaches a stance verb first,
      it flips that verb ("do not reject" -> positive) and stops, so it does not also negate the object.
    * Turkish negative verb suffixes flip a preceding stance verb ("kabul etmem"). A negative verb at the end of a
      clause denies the whole clause ("toplantıya geç kalmam"); "asla" and "hiç" next to it add no second negation.
    """
    ignore = {stem(t) for t in (ignore_terms or [])}
    prof = StanceProfile()
    pol_sum = 0
    # "hiçbir zaman" is one adverb: "zaman" is not a topic here.
    for clause in _CLAUSE_SPLIT_RE.split(re.sub(r"\bhi[çc] ?bir zaman\b", "asla", normalize_text(sentence))):
        toks = _TOKEN_RE.findall(clause)
        scope = 0
        clause_terms: Set[str] = set()
        clause_denied = False
        for i, tok in enumerate(toks):
            is_neg = tok in NEGATION_TOKENS
            if is_neg:
                scope = _NEG_WINDOW
                continue
            if tok in POSITIVE_VERBS or tok in NEGATIVE_VERBS:
                verb_pol = 1 if tok in POSITIVE_VERBS else -1
                if scope > 0:
                    verb_pol = -verb_pol
                    scope = 0
                pol_sum += verb_pol
                continue
            if _is_tr_negated(tok):
                prev = toks[i - 1] if i > 0 else ""
                if prev in POSITIVE_VERBS or prev in NEGATIVE_VERBS:
                    # Undo the previous verb's contribution and add its negation
                    prev_pol = 1 if prev in POSITIVE_VERBS else -1
                    pol_sum -= 2 * prev_pol
                elif i == len(toks) - 1:
                    clause_denied = True
                elif prev and len(prev) >= 4 and prev not in GLUE:
                    prof.negated.add(stem(prev))
                continue
            if len(tok) >= 4 and tok not in GLUE:
                st = stem(tok)
                if st in ignore:
                    continue
                prof.content.add(st)
                clause_terms.add(st)
                if scope > 0:
                    prof.negated.add(st)
            if scope > 0:
                scope -= 1
        if clause_denied:
            prof.negated |= clause_terms
    prof.polarity = (pol_sum > 0) - (pol_sum < 0)
    return prof


def shared_terms(a: StanceProfile, b: StanceProfile) -> Set[str]:
    return a.content & b.content


def is_same_topic(a: StanceProfile, b: StanceProfile, min_shared: int = 2, min_ratio: float = 0.5) -> bool:
    """True when the two sentences share enough content terms relative to the shorter one."""
    shared = shared_terms(a, b)
    if len(shared) < min_shared:
        return False
    smaller = max(1, min(len(a.content), len(b.content)))
    return len(shared) / smaller >= min_ratio


def contradicts(a: StanceProfile, b: StanceProfile, min_shared: int = 2, min_ratio: float = 0.5) -> bool:
    """Directional contradiction between two same-topic sentences (stance verbs or scoped negation)."""
    if not is_same_topic(a, b, min_shared=min_shared, min_ratio=min_ratio):
        return False
    if a.polarity != 0 and b.polarity != 0 and a.polarity != b.polarity:
        return True
    if a.polarity != 0 and a.polarity == b.polarity:
        return False
    shared = shared_terms(a, b)
    return any((t in a.negated) != (t in b.negated) for t in shared)


def agrees(a: StanceProfile, b: StanceProfile, min_shared: int = 2, min_ratio: float = 0.5) -> bool:
    """Same topic and no directional conflict."""
    return is_same_topic(a, b, min_shared=min_shared, min_ratio=min_ratio) and not contradicts(
        a, b, min_shared=min_shared, min_ratio=min_ratio
    )


_GROUNDED_PREFIXES = (
    "based on my documented statements",
    "kayıtlardaki kendi ifadelerime göre",
    "kayitlardaki kendi ifadelerime gore",
)


def strip_grounding_prefix(sentence: str) -> str:
    """Remove the twin's own 'Based on my documented statements:' framing before verbatim checks."""
    norm = normalize_text(sentence)
    for p in _GROUNDED_PREFIXES:
        if norm.startswith(p):
            norm = norm[len(p):].lstrip(" :")
    return norm


def is_verbatim_in(sentence: str, normalized_corpus: str, min_chars: int = 20) -> bool:
    """True when the sentence (minus grounding prefix/quotes) appears verbatim in the normalized corpus."""
    core = strip_grounding_prefix(sentence).strip(" .!?'")
    return len(core) >= min_chars and core in normalized_corpus
