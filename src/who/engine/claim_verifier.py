"""
Shared evidence check used by explain, ask, chat and simulate (1.6).

A text is split into atomic claims. Each claim is compared with the subject's own passages at the level
of "who takes which stance towards what", not only by counting shared words: "rejects empirical
verification" shares its topic with "I require empirical verification", but it says the opposite.

The check is lexical, deterministic and offline (English and Turkish). It can only compare a claim with
passages in the same language; callers translate first or treat LANGUAGE_MISMATCH as "not checked".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from who.engine.stance import (
    GLUE,
    NEGATION_TOKENS,
    TR_NEG_SUFFIXES,
    _is_tr_negated,
    analyze_stance,
    normalize_text,
    stem,
)
from who.engine.stance import agrees as stance_agrees
from who.engine.stance import contradicts as stance_contradicts
from who.engine.statement_match import about_something_else, lacks_a_detail, match_statement
from who.utils.provenance import detect_passage_language, has_english_function_word, is_turkish_message
from who.utils.word_forms import turkish_participle

SUPPORTED = "SUPPORTED"
PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
CONTRADICTED = "CONTRADICTED"
UNSUPPORTED = "UNSUPPORTED"
LANGUAGE_MISMATCH = "LANGUAGE_MISMATCH"

_EN_FOR = (
    "require|demand|support|accept|endorse|approve|advocate|favor|favour|embrace|welcome|insist|value|prefer|"
    "trust|want|need|expect|encourage|defend|promote|recommend|agree|allow|prioritize|prioritise|emphasize|emphasise"
)
_EN_AGAINST = (
    "reject|refuse|oppose|avoid|dismiss|condemn|distrust|resist|forbid|ban|veto|ignore|discourage|abandon|"
    "disregard|dislike|hate|decline|prohibit"
)
# Inflected forms: base, -s/-es, -d/-ed, -ing, doubled consonant ("banned"), y -> ies/ied ("denies").
_EN_INFLECT = r"(?:e?s|e?d|ing|ned|ning|ies|ied)?"


def _en_pattern(stems: str) -> re.Pattern[str]:
    alts = "|".join(s[:-1] + "e?" if s.endswith("e") else s for s in stems.split("|"))
    return re.compile(rf"^(?:{alts}){_EN_INFLECT}$")


_EN_FOR_RE = _en_pattern(_EN_FOR)
_EN_AGAINST_RE = _en_pattern(_EN_AGAINST)
_EN_PARTICIPLE_RE = re.compile(r"(?:ed|en)$")
_GIVE_RE = re.compile(r"^(?:giv(?:e|es|en|ing)|gave|grant(?:s|ed|ing)?|earn(?:s|ed|ing)?|gain(?:s|ed|ing)?)$")
_BE = {"is", "are", "was", "were", "be", "been", "being"}

# Turkish verbs are matched by stem; a negative suffix flips them ("istemez", "desteklemiyor").
_TR_FOR_VERB_RE = re.compile(
    r"^(?:ist(?:e|i)\w*|gerektir\w*|destekl\w+|onayl\w+|savun\w+|benims\w+|[öo]nems\w+|g[üu]ven(?:ir|iyor|mez|miyor|mem)\w*)$"
)
_TR_FOR_NOUNS = {"talep", "kabul", "tercih", "şart", "sart"}
_TR_AGAINST_RE = re.compile(r"^(?:redd(?:et|ed)\w+|kaç[ıi]n\w+|kacin\w+|yasakl\w+|engell\w+)$")
_TR_LIGHT_VERB_RE = re.compile(r"^(?:et|ed|koş|kos|eyle)\w*$")
_TR_NEG_RE = re.compile(r"(?:mez|maz|miyor\w*|mıyor\w*|muyor\w*|müyor\w*|medi\w*|madı\w*|mem|mam|meyiz|mayız|memekte\w*|mamakta\w*)$")

_HARD_BREAK_RE = re.compile(r"[;:]|\s[-–—]\s|\b(?:but|however|whereas|although|while|ama|fakat|ancak|oysa)\b")
# The object of a stance ends here; what follows is a condition or a circumstance, not the object.
_CONDITION_WORDS = {
    "without", "before", "until", "unless", "after", "when", "if", "because", "except", "under",
    "olmadan", "olmaksızın", "olmaksizin", "önce", "once", "sonra",
}
_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?|,", re.UNICODE)
_RELATIVE = {"who", "which", "whose"}
_FIRST_PERSON = {"i", "we", "my", "our", "ben", "biz", "he", "she", "they", "o", "onlar", "subject", "person", "target"}
_AUX = {
    "do", "does", "did", "will", "would", "can", "could", "should", "must", "may", "might", "have", "has", "had",
    "always", "often", "usually", "also", "only", "strongly", "never", "not", "to", "the", "a", "an", "and", "or",
    "her", "hep", "hiçbir", "zaman", "ve", "veya", "da", "de",
}


# Words with which a passage describes its topic as bad. "Emotional volatility produces suboptimal
# concessions" does not support "prefers emotional volatility".
_NEGATIVE_EVALUATION_RE = re.compile(
    r"\b(?:fail(?:s|ed|ure)?|suboptimal|harm(?:s|ful)?|dangerous|wrong|bad|worse|worst|weak(?:ens?)?|damag\w+|destroy\w*|"
    r"undermin\w+|mistake|useless|risky|unacceptable|"
    r"başarısız\w*|zarar\w*|tehlikeli|yanlış\w*|kötü|hata\w*|yıkıcı|kabul\s+edilemez)\b"
)
_DISPREFERRED_RE = re.compile(r"\b(?:rather\s+than|instead\s+of)\b(.*)$")
_DISPREFERRED_TR_RE = re.compile(r"^(.*)\byerine\b")


_PREFER_OVER_RE = re.compile(r"\bprefer(?:s|red|ring)?\s+(?!to\b)(.+?)\s+(over|to)\s+(.+)$")
# "prefers talking to people": this "to" belongs to the word before it and compares nothing.
_TAKES_TO_RE = re.compile(r"\b(?:talk|speak|listen|writ|go|travel|return|mov|respond|reply|access|attention|clos)(?:e|es|s|ing)?$")
_TR_ACCUSATIVE_RE = re.compile(r"\w{3,}[ıiuü]$")
# Only endings that are clearly a dative: "kahve" and "çorba" end like one, but are what is preferred.
_TR_DATIVE_RE = re.compile(r"\w{2,}(?:lara|lere|[yğ][ae]|[ıiuü]n[ae])$")
_TR_PLURAL_DATIVE_RE = re.compile(r"\w{2,}(?:lara|lere)$")


def _contents(tokens: Iterable[str]) -> Set[str]:
    return {c for t in tokens if (c := _content(t))}


def _less_preferred(clause: str) -> Set[str]:
    """
    Content of B in "prefers A to B", "prefers A over B", "A'yı B'ye tercih eder" and "B'lere A'yı tercih eder".

    B is what the subject wants less, so it must not be read as something the subject wants.
    """
    norm = normalize_text(clause)
    m = _PREFER_OVER_RE.search(norm)
    if m and not (m.group(2) == "to" and _TAKES_TO_RE.search(m.group(1))):
        wanted = _contents(_TOKEN_RE.findall(m.group(1)))
        return _contents(_TOKEN_RE.findall(m.group(3))) - wanted if wanted else set()
    toks = [t for t in _TOKEN_RE.findall(norm) if t != ","]
    end = next((i for i, t in enumerate(toks) if t == "tercih"), 0)
    if end < 2:
        return set()
    before = toks[:end]
    if _TR_DATIVE_RE.match(before[-1]):
        cut = max((i for i, t in enumerate(before[:-1]) if _TR_ACCUSATIVE_RE.match(t)), default=-1) + 1
        wanted_toks, other = before[:cut], before[cut:]
    else:
        cut = max((i for i, t in enumerate(before[:-1]) if _TR_PLURAL_DATIVE_RE.match(t)), default=-1) + 1
        wanted_toks, other = before[cut:], before[:cut]
    wanted = _contents(wanted_toks)
    return _contents(other) - wanted if wanted else set()


def _dispreferred(sentence: str) -> Set[str]:
    """Content of "rather than X" / "X yerine" / "prefer Y to X": the alternative the subject does not want."""
    norm = normalize_text(sentence)
    m = _DISPREFERRED_RE.search(norm) or _DISPREFERRED_TR_RE.search(norm)
    return _contents(_TOKEN_RE.findall(m.group(1))) if m else _less_preferred(norm)


def _negated_heads(text: str) -> List[Tuple[str, bool]]:
    """The word that each negation denies, usually the verb, and whether it is a Turkish verb root."""
    heads: List[Tuple[str, bool]] = []
    for clause in _HARD_BREAK_RE.split(normalize_text(text)):
        toks = [t for t in _TOKEN_RE.findall(clause) if t != ","]
        for i, tok in enumerate(toks):
            if tok in {"değil", "degil", "yok", "yoktur", "olmayan"}:
                heads += [(toks[i - 1], False)] if i else []
            elif tok in NEGATION_TOKENS:
                head = next((t for t in toks[i + 1 :] if t not in _AUX and t not in GLUE and not t.endswith("ly")), None)
                if head and tok not in {"asla", "hiç", "hic", "hayır", "hayir", "olmaz"}:
                    heads.append((head, False))
            elif _is_tr_negated(tok):
                root = tok[: -max(len(s) for s in TR_NEG_SUFFIXES if tok.endswith(s))]
                if len(root) >= 3:
                    heads.append((root, True))
                elif before := [t for t in toks[:i] if t not in NEGATION_TOKENS and t not in _AUX]:
                    heads.append((before[-1], False))
    return heads


def _tr_root_forms(root: str) -> Tuple[str, ...]:
    """The root as other endings change it: "git-mem" / "gid-er", "söyle-mem" / "söyl-üyorum"."""
    forms = [root]
    if root.endswith("t"):
        forms.append(root[:-1] + "d")
    if len(root) >= 4 and root[-1] in "ae":
        forms.append(root[:-1])
    return tuple(forms)


def _denies_shared_word(claim: str, sentence: str) -> bool:
    """
    False when the denied verb of one text does not occur in the other.

    "does not keep addresses for long" and "I delete addresses after ninety days" share their topic, and only
    one has a negation, but it denies "keep", about which the other says nothing.
    """
    heads = [(h, root, sentence) for h, root in _negated_heads(claim)] + [(h, root, claim) for h, root in _negated_heads(sentence)]
    if not heads:
        return True
    for head, is_root, other in heads:
        for tok in _TOKEN_RE.findall(normalize_text(other)):
            if stem(tok) == stem(head) or same_word(tok, head) or (is_root and tok.startswith(_tr_root_forms(head))):
                return True
            if _GIVE_RE.match(tok) and _GIVE_RE.match(head):
                return True
    return False


@dataclass
class Stance:
    """One stance: +1 for / -1 against, towards `target`, possibly under `conditions`."""

    polarity: int
    target: Set[str] = field(default_factory=set)
    conditions: Set[str] = field(default_factory=set)
    subject: Set[str] = field(default_factory=set)


def _content(tok: str) -> Optional[str]:
    if tok == "," or len(tok) < 4 or tok in GLUE or tok in NEGATION_TOKENS or tok in _AUX or tok in _CONDITION_WORDS:
        return None
    return stem(tok)


def _predicate(toks: Sequence[str], i: int) -> Tuple[int, int, bool]:
    """Return (polarity, width, is_turkish) of the stance predicate at position i, or (0, 0, False)."""
    tok = toks[i]
    if _EN_FOR_RE.match(tok):
        # "in support of", "the need for": a noun after an article or possessive is not a predicate.
        if i > 0 and toks[i - 1] in {"the", "a", "an", "this", "that", "his", "her", "their", "my", "our", "of", "in", "strategic"}:
            return 0, 0, False
        # "Trust is never granted", "gives trust": the same word as a noun.
        if (i + 1 < len(toks) and toks[i + 1] in _BE) or (i > 0 and _GIVE_RE.match(toks[i - 1])):
            return 0, 0, False
        return 1, 1, False
    if _EN_AGAINST_RE.match(tok):
        if i > 0 and toks[i - 1] in {"the", "a", "an", "of"}:
            return 0, 0, False
        return -1, 1, False
    nxt = toks[i + 1] if i + 1 < len(toks) else ""
    if tok in _TR_FOR_NOUNS and _TR_LIGHT_VERB_RE.match(nxt):
        return (-1 if _TR_NEG_RE.search(nxt) else 1), 2, True
    if tok in {"object", "objects", "objected"} and nxt == "to":
        return -1, 2, False
    if tok in {"karşı", "karsi"} and re.match(r"^(?:ç[ıi]k|cik|dur)\w*$", nxt) and not turkish_participle(nxt):
        return (1 if _TR_NEG_RE.search(nxt) else -1), 2, True
    if _TR_AGAINST_RE.match(tok):
        return (1 if _TR_NEG_RE.search(tok) else -1), 1, True
    if _TR_FOR_VERB_RE.match(tok):
        return (-1 if _TR_NEG_RE.search(tok) else 1), 1, True
    return 0, 0, False


def extract_stances(sentence: str, ignore_terms: Iterable[str] = ()) -> List[Stance]:
    """Extract the stances of a sentence. Subordinate predicates ("before endorsing X") are skipped."""
    ignore = {stem(t) for t in ignore_terms} | set(ignore_terms)
    out: List[Stance] = []
    for clause in _HARD_BREAK_RE.split(normalize_text(sentence)):
        toks = _TOKEN_RE.findall(clause)
        preds: List[Tuple[int, int, int, bool]] = []
        relative = next((i for i, t in enumerate(toks) if i and t in _RELATIVE), len(toks))
        for i in range(relative):
            # "teachers who oppose the reform": what follows is about them, not about the speaker.
            pol, width, is_tr = _predicate(toks, i)
            if not pol:
                continue
            if any(t in _CONDITION_WORDS for t in toks[max(0, i - 2) : i]) and not is_tr:
                continue
            preds.append((i, pol, width, is_tr))
        prev_end = 0
        for n, (i, pol, width, is_tr) in enumerate(preds):
            next_start = preds[n + 1][0] if n + 1 < len(preds) else relative
            before = toks[prev_end:i]
            passive = not is_tr and bool(_EN_PARTICIPLE_RE.search(toks[i])) and any(t in _BE for t in before[-3:])
            if not is_tr and any(t in NEGATION_TOKENS for t in before[-3:]):
                pol = -pol
            if is_tr and any(t in {"asla", "hiç"} for t in before) and not _TR_NEG_RE.search(toks[i + width - 1]):
                pol = -pol
            scope = before if (is_tr or passive) else toks[i + width : next_start]
            target: Set[str] = set()
            conditions: Set[str] = set()
            in_condition = False
            if is_tr:
                # Turkish: the condition precedes its marker ("güvence olmadan ... değişikliği reddeder").
                cut = max((k for k, t in enumerate(scope) if t in _CONDITION_WORDS), default=-1)
                conditions = {c for t in scope[: cut + 1] if (c := _content(t))}
                target = {c for t in scope[cut + 1 :] if (c := _content(t))}
            else:
                for t in scope:
                    if t in _CONDITION_WORDS:
                        in_condition = True
                        continue
                    c = _content(t)
                    if c:
                        (conditions if in_condition else target).add(c)
            if pol > 0:
                target = target - _less_preferred(clause) or target
            subject = set() if (is_tr or passive) else {c for t in before if (c := _content(t))}
            out.append(Stance(pol, target - ignore, conditions - ignore, subject - ignore - _FIRST_PERSON))
            prev_end = i + width
    return [s for s in out if s.target]


def same_word(a: str, b: str) -> bool:
    """
    True when two tokens are forms of one word, as far as their shared beginning tells.

    Turkish adds suffixes ("denetim" / "denetimleri") and softens the last consonant ("değişiklik" /
    "değişikliğini"), so a long common beginning counts. "güvence" / "güvenlik" stay different words.
    """
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    if len(short) < 5:
        return False
    if long_.startswith(short) and (len(short) >= 6 or len(long_) - len(short) <= 4):
        return True  # but not "prior" / "prioritize"
    common = 0
    for x, y in zip(short, long_):
        if x != y:
            break
        common += 1
    return common >= max(7, round(0.65 * len(short)))


def _canonical(terms: Set[str], vocabulary: Set[str]) -> Set[str]:
    """Replace each term by the form of the same word that the other text uses."""
    return {next((v for v in sorted(vocabulary) if same_word(t, v)), t) for t in terms}


def _overlap(a: Set[str], b: Set[str]) -> float:
    shared = sum(1 for x in a if any(same_word(x, y) for y in b))
    return shared / max(1, min(len(a), len(b), 3))


def _words(text: str) -> Set[str]:
    return {stem(t) for t in re.findall(r"[^\W_]+", normalize_text(text)) if len(t) >= 3 and t not in GLUE and t not in _AUX}


def is_stance_word(tokens: Sequence[str], i: int) -> bool:
    """True when the token at position i is a verb that states a stance ("wants", "rejects", "ister")."""
    return bool(_predicate([normalize_text(t) for t in tokens], i)[0])


_PLAIN_VERBS = _BE | _AUX | {"having", "doing", "am"}
_TR_LIGHT_ROOT_RE = re.compile(r"^(?:e[td]|ol|yap|var|yok|değil|degil)")
_TR_CONVERB_RE = re.compile(r"\w{2,}[ıiuü]p$")
_TR_TENSE_RE = re.compile(r"(?:[ıiuü]yor|[aeıiuü]?r|m[ae]z|[dt][ıiuü]|m[ıiuü]ş|[ae]c[ae]k|m[ae]kt[ae])(?:d[ıiuü]r|l[ae]r)?$")


def missing_predicate(claim: str, sentences: Iterable[str], language: Optional[str], ignore_terms: Iterable[str] = ()) -> Optional[str]:
    """
    Return the claim's verb when none of the sentences uses it, else None.

    "I delete customer addresses" shares every other word with "Sells customer addresses" but does not show it.
    Stance verbs are compared by direction elsewhere; "is", "has" and "does" say nothing by themselves.
    """
    sentences = list(sentences)
    # "Sells customer addresses" has no word that tells its language; the passage then does.
    language = language or claim_language(" ".join(sentences)) or "en"
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)?", claim or "")
    ignore = set(ignore_terms)
    order = range(len(tokens)) if language == "en" else range(len(tokens) - 1, -1, -1)
    pos = next((i for i in order if normalize_text(tokens[i]) not in ignore | _PLAIN_VERBS | _FIRST_PERSON), None)
    if pos is None or len(tokens) < 2 or extract_stances(claim, ignore):
        return None
    verb = normalize_text(tokens[pos])
    if len(verb) < 3 or verb in NEGATION_TOKENS or (language != "en" and _TR_LIGHT_ROOT_RE.match(verb)):
        return None
    root = _TR_TENSE_RE.sub("", verb) if language != "en" else verb
    for sentence in sentences:
        words = _TOKEN_RE.findall(normalize_text(sentence))
        for i, tok in enumerate(words):
            # "artırıp düşürmüyoruz": the negation at the end also covers the verb in "-ıp".
            if language != "en" and _TR_CONVERB_RE.match(tok) and any(_TR_NEG_RE.search(w) for w in words[i + 1 :]):
                continue
            if stem(tok) == stem(verb) or same_word(stem(tok), stem(verb)):
                return None
            if language != "en" and tok.startswith(root if len(root) >= 3 else verb):
                return None
    return tokens[pos]


def use_corpus_words(
    claim: str, alternatives: Dict[str, List[str]], texts: Iterable[str], language: Optional[str]
) -> Tuple[str, Dict[str, str]]:
    """
    Replace words of a translated claim that the given texts never use by an equally good translation that they do use.

    Returns the claim and the replacements made. Stance verbs, negations, names and numbers are never touched,
    and no replacement may bring one in, so the direction of the claim cannot change.
    """
    vocabulary = _words(" ".join(texts))

    def known(text: str) -> bool:
        words = _words(text)
        if language == "tr":
            return bool(words) and all(any(same_word(w, v) for v in vocabulary) for w in words)
        return bool(words) and words <= vocabulary

    def fixed(text: str, may_trust: bool = False) -> bool:
        for tok in re.findall(r"[^\W_]+(?:'[^\W_]+)?", normalize_text(text)):
            if tok in NEGATION_TOKENS or any(c.isdigit() for c in tok):
                return True
            # "trust" is also a noun: "güven verir" is "gives confidence" or "gives trust".
            if is_stance_word([tok], 0) and not (may_trust and tok == "trust"):
                return True
        return False

    used: Dict[str, str] = {}
    for word in sorted(alternatives, key=len, reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
        found = pattern.search(claim)
        if not found or known(word) or fixed(word) or (found.start() > 0 and found.group()[:1].isupper()):
            continue
        choice = next((a for a in alternatives[word] if known(a) and not fixed(a, may_trust=True)), None)
        if choice:
            claim = pattern.sub(lambda _m, c=choice: c, claim)
            used[word] = choice
    return claim, used


_COORD_RE = re.compile(r"\s*(?:,\s*)?\b(?:and|but|ve|ama|fakat|ancak)\b\s+|\s*;\s*", re.IGNORECASE)


def decompose(text: str) -> List[str]:
    """Split text into atomic claims: sentences, then coordinated parts that carry their own stance."""
    claims: List[str] = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", str(text or "")):
        sent = sent.strip()
        if not sent:
            continue
        parts = [p.strip() for p in _COORD_RE.split(sent) if p and p.strip()]
        if len(parts) > 1 and all(extract_stances(p) for p in parts):
            claims.extend(parts)
        else:
            claims.append(sent)
    return claims


def split_actions(claim: str, ignore_terms: Iterable[str] = ()) -> List[str]:
    """
    The parts of a claim that each name an action of their own ("repairs clocks" / "teaches children"), else [claim].

    "Sells clocks and cars" stays whole: "cars" has no verb, so a sentence about washing cars must not count for it.
    """
    ignore = set(ignore_terms)

    def has_verb(part: str) -> bool:
        words = [w for w in re.findall(r"[^\W_]+", normalize_text(part)) if w not in ignore]
        if len(words) < 2:
            return False
        if claim_language(claim) == "tr" or re.search(r"\bve\b", claim, re.IGNORECASE):
            return bool(_TR_TENSE_RE.search(words[-1]))
        return len(words[0]) > 3 and words[0].endswith("s") and not words[0].endswith("ss")

    parts = [p.strip() for p in _COORD_RE.split(str(claim or "")) if p and p.strip()]
    return parts if len(parts) > 1 and all(has_verb(p) for p in parts) else [claim]


def claim_language(text: str) -> Optional[str]:
    """'tr' or 'en' when the text shows it, None when it does not ("Deniz futbolu sever", "Core values")."""
    lang = detect_passage_language(text)
    if lang == "mixed":
        return None
    if lang == "tr" or is_turkish_message(text):
        return "tr"
    toks = normalize_text(text).split()
    if any(_EN_FOR_RE.match(t) or _EN_AGAINST_RE.match(t) for t in toks) or has_english_function_word(text):
        return "en"
    if any(_predicate(toks, i)[2] for i in range(len(toks))):
        return "tr"
    return None


def statement_language(claim: str, sentence: str) -> str:
    """The language of a claim and a sentence read together: "Eats fish" alone shows none, "I do not eat fish" does."""
    found = claim_language(sentence) or claim_language(claim)
    return found or ("en" if re.search(r"\b(?:i|we|my|our)\b", normalize_text(sentence)) else "tr")


def _language(text: str) -> str:
    return claim_language(text) or "mixed"


_FREE_OF_RE = re.compile(r"\b([^\W_]+)-free\b|\bfree of\b", re.IGNORECASE)


# "I can't read without my glasses" says that they are needed.
_CANNOT_WITHOUT_RE = re.compile(r"\b(?:can't|cannot|can not|couldn't|never|don't|do not)\b[^.;,]*\bwithout\b")


def _spell_out_negation(text: str) -> str:
    """ "camera-free decks" and "free of cameras" deny cameras, like "decks without cameras"."""
    text = re.sub(r"\bnot only\b", "", text, flags=re.IGNORECASE)  # "I do not only write poems": I do write them
    return _FREE_OF_RE.sub(lambda m: f"without {m.group(1)}" if m.group(1) else "without", text)


def compare(
    claim: str,
    sentence: str,
    ignore_terms: Sequence[str] = (),
    min_ratio: float = 0.34,
) -> str:
    """Compare one atomic claim with one passage sentence: aligned, contradicting, topical or unrelated."""
    language = statement_language(claim, sentence)
    stated = match_statement(claim, sentence, language, ignore_terms)
    if stated:
        return stated
    result = _compare_loosely(claim, sentence, ignore_terms, min_ratio=min_ratio)
    if result == "contradicting":
        needed = _CANNOT_WITHOUT_RE.search(normalize_text(sentence)) and "without" not in normalize_text(claim)
        if needed or (not extract_stances(claim, ignore_terms) and about_something_else(claim, sentence, language, ignore_terms)):
            return "topical"
    return result


def _compare_loosely(claim: str, sentence: str, ignore_terms: Iterable[str], *, min_ratio: float) -> str:
    claim, sentence = _spell_out_negation(claim), _spell_out_negation(sentence)
    c_prof = analyze_stance(claim, ignore_terms=ignore_terms)
    s_prof = analyze_stance(sentence, ignore_terms=ignore_terms)
    less_wanted = _less_preferred(claim)
    if less_wanted and c_prof.content - less_wanted:
        c_prof.content -= less_wanted
        c_prof.negated -= less_wanted
    # Forms of one word count as one: "explain" / "explaining", "cancel" / "cancelled", "denetim" / "denetimleri".
    c_prof.content = _canonical(c_prof.content, s_prof.content)
    c_prof.negated = _canonical(c_prof.negated, s_prof.content)
    if not (c_prof.content & s_prof.content):
        return "topical" if less_wanted and _overlap(less_wanted, s_prof.content) >= 0.5 else "unrelated"
    c_stances = extract_stances(claim, ignore_terms)
    rejected_alternative = _dispreferred(sentence)
    if c_stances:
        c = c_stances[0]
        if rejected_alternative and _overlap(c.target, rejected_alternative) >= 0.6:
            return "contradicting" if c.polarity > 0 else "aligned"
        s_stances = extract_stances(sentence, ignore_terms)
        best = max(s_stances, key=lambda s: _overlap(c.target, s.target), default=None)
        if best is not None and _overlap(c.target, best.target) >= 0.5:
            return "aligned" if best.polarity == c.polarity else "contradicting"
        if c.polarity < 0 or any(c.target & s.conditions for s in s_stances):
            # Opposition is never implied by a passage that merely mentions the topic, and wanting X is
            # not shown by "I reject Y without X" either.
            return "contradicting" if stance_contradicts(c_prof, s_prof, min_ratio=0.5) else "topical"
    claim_is_positive = not c_stances or c_stances[0].polarity > 0
    if claim_is_positive and not _NEGATIVE_EVALUATION_RE.search(normalize_text(claim)):
        about = [
            clause for clause in _HARD_BREAK_RE.split(normalize_text(sentence))
            if analyze_stance(clause).content & c_prof.content
        ]
        if about and all(_NEGATIVE_EVALUATION_RE.search(clause) for clause in about):
            return "topical"
    min_shared = 1 if len(c_prof.content) <= 2 else 2
    shared = c_prof.content & s_prof.content
    both_negated = shared & c_prof.negated & s_prof.negated
    if (
        c_prof.polarity * s_prof.polarity >= 0
        and 2 * len(both_negated) >= len(shared) >= min_shared
        and both_negated
        and len(shared) / min(len(c_prof.content), len(s_prof.content)) >= min_ratio
    ):
        return "aligned"  # "never grants trust on goodwill" / "trust is never granted on goodwill"
    if stance_contradicts(c_prof, s_prof, min_shared=min_shared, min_ratio=min_ratio):
        if c_prof.polarity * s_prof.polarity >= 0 and not c_stances and not extract_stances(sentence, ignore_terms):
            if c_prof.negated and s_prof.negated and not c_prof.negated & s_prof.negated:
                # Each denies something else: "cameras in the engine room, never on the passenger deck" and
                # "keeps the passenger deck camera-free". Words cannot tell these apart from a real conflict.
                return "topical"
            return "contradicting" if _denies_shared_word(claim, sentence) else "topical"
        return "contradicting"
    if stance_agrees(c_prof, s_prof, min_shared=min_shared, min_ratio=min_ratio):
        return "aligned"
    return "topical"


def stance_contradiction(claim: str, sentences: Sequence[str], ignore_terms: Sequence[str] = ()) -> Optional[str]:
    """
    Return the sentence whose explicit stance is the opposite of the claim's, or None.

    Only explicit stances on clearly the same target count, and any sentence that takes the same stance
    wins. Meant for free generated text, where a false alarm would reject a correct answer.
    """
    c_stances = extract_stances(claim, ignore_terms)
    if len(c_stances) != 1 or c_stances[0].subject:
        return None
    c = c_stances[0]
    lang = _language(claim)
    opposite: Optional[str] = None
    for sentence in sentences:
        if _language(sentence) not in (lang, "mixed"):
            continue
        for s in extract_stances(sentence, ignore_terms):
            if _overlap(c.target, s.target) < 0.6:
                continue
            if s.polarity == c.polarity:
                return None
            opposite = opposite or sentence
    return opposite


def passage_sentences(text: str) -> List[str]:
    """Split a passage into the sentences and semicolon clauses a claim is compared with."""
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text or "") if len(s.strip()) >= 8]


def foreign_subject(claim: str, ignore_terms: Sequence[str] = ()) -> Set[str]:
    """Return subject words of a claim that name someone other than the target ("Partners require ...")."""
    stances = extract_stances(claim, ignore_terms)
    return stances[0].subject if stances else set()


def verify_claim(claim: str, passages: Sequence[str], ignore_terms: Sequence[str] = ()) -> Dict[str, Any]:
    """Verify one atomic claim against passages of the subject's own words."""
    claim_lang = _language(claim)
    usable = [p for p in passages if p and (claim_lang == "mixed" or _language(p) in (claim_lang, "mixed"))]
    if passages and not usable:
        return {"claim": claim, "status": LANGUAGE_MISMATCH, "passage_indices": []}
    aligned: List[int] = []
    contradicting: List[int] = []
    aligned_sentences: List[str] = []
    for idx, passage in enumerate(passages):
        if passage not in usable:
            continue
        sentences = passage_sentences(passage)
        verdicts = [compare(claim, s, ignore_terms) for s in sentences]
        aligned_sentences += [s for s, v in zip(sentences, verdicts) if v == "aligned"]
        if "contradicting" in verdicts and "aligned" not in verdicts:
            contradicting.append(idx)
        elif "aligned" in verdicts:
            aligned.append(idx)
    if contradicting and not aligned:
        status = CONTRADICTED
    elif aligned:
        weak = foreign_subject(claim, ignore_terms) or contradicting
        # One sentence must show the claim: "I repair cars" and "I sell clocks" do not add up to "sells cars".
        weak = weak or not any(
            match_statement(claim, s, statement_language(claim, s), ignore_terms) == "aligned"
            or not (missing_predicate(claim, [s], statement_language(claim, s), ignore_terms) or lacks_a_detail(claim, s, statement_language(claim, s), ignore_terms))
            for s in aligned_sentences
        )
        status = PARTIALLY_SUPPORTED if weak else SUPPORTED
    else:
        status = UNSUPPORTED
    return {"claim": claim, "status": status, "passage_indices": aligned or contradicting}


def verify_text(text: str, passages: Sequence[str], ignore_terms: Sequence[str] = ()) -> Dict[str, Any]:
    """Decompose a text and verify every atomic claim; returns the claims and status counts."""
    claims = [verify_claim(c, passages, ignore_terms) for c in decompose(text)]
    counts: Dict[str, int] = {}
    for c in claims:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    return {"claims": claims, "counts": counts}
