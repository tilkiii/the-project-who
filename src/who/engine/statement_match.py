"""
Compare a short claim with one sentence as statements: who, does or does not, what.

"Washes the car on Sundays" is shown by "I wash my car on Sundays" and denied by "I never wash my car". This check
answers only when the sentence has every word of the claim, as a form of the same word. In every other case it
returns None, and the more tolerant comparison in claim_verifier decides.
"""

from __future__ import annotations

import re
from typing import Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

from who.engine.stance import normalize_text
from who.utils.word_forms import english_forms, same_base, turkish_noun_forms, turkish_participle, turkish_verb_forms

ALIGNED = "aligned"
CONTRADICTING = "contradicting"
TOPICAL = "topical"  # the words are there, but about someone else, another time or another direction

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)

# Words of a claim that the sentence need not repeat.
_EN_SKIP = set(
    "a an the of to in on at by for with from into onto and or as is are am was were be been being do does did has have had "
    "he she they it his her their its him them my our your i we me us this that these those own himself herself themselves "
    "myself ourselves who which there up down out off away also just really very will would because".split()
)
_TR_SKIP = set(
    "bir bu şu o ve ile için çok da de ki ben biz onun benim bizim kendi kendim kendisi kendimiz olarak olan diye pek gibi "
    "hiç asla değil zaman hiçbir tarafından dolayı".split()
)
_EN_NEGATION = {"not", "never", "no", "cannot", "neither", "nor", "nobody", "nothing"}
_EN_SUBJECT = {"i", "we"}
_EN_BE = {"am", "is", "are", "was", "were", "be", "been", "i'm", "we're"}
_EN_HAVE = {"have", "has", "had", "i've", "we've"}
_EN_BEFORE_VERB = _EN_NEGATION | set(
    "do does did will always often usually also really still just only sometimes actually mostly strongly now even regularly "
    "can must should".split()
)
# "has run", "has come": the participle looks like the base form.
_EN_SAME_PARTICIPLE = {"run", "come", "become"}
_EN_SAME_PAST = set("read cut put set let hit cost hurt shut bet quit spread split".split())
_LIGHT_VERBS = {"give", "make", "take"}  # "gives trust" and "trust is granted" have the same meaning
_EN_MINE = {"my", "our"}
# "My daughter studies" shows "has a daughter"; "I sold my car" does not show "has a car".
_RELATIVES = set(
    "daughter son child wife husband brother sister mother father grandchild grandson granddaughter grandmother grandfather "
    "aunt uncle nephew niece cousin kız oğul çocuk eş karı koca kardeş abla abi ağabey anne baba torun dede nine teyze hala "
    "amca dayı yeğen kuzen".split()
)
# With these a sentence does not simply state something.
_EN_NOT_STATED = set("if unless whether rather almost nearly wish hope says said say claims pretend".split())
_EN_MODAL = {"would", "might", "may", "could"}  # only before the verb: "in May" is a month
_TR_NOT_STATED_RE = re.compile(r"^(?:eğer|keşke|belki|neredeyse|az kalsın|der|dedi|diyor|sanki|güya)$|(?:[ae]rs[ae]|[ıiuü]rs[ae]|yors[ae]|s[ae]yd[ıi]\w*|m[ae]zs[ae])(?:m|k|n|l[ae]r)?$"
    r"|^(?:ol|yap|gel|git|al|ver|kal|bil|gör|iste|bul|çık|söyle|kazan|et)s[ae](?:m|n|k|n[ıi]z|l[ae]r)?$")
_COMPARISON_RE = re.compile(r"\b(?:prefer\w*|rather|instead|than|tercih|yerine|yeğl\w+)\b")
_EN_OPPOSITE_WAYS = ({"to", "into", "onto"}, {"from", "out", "off"})

_EN_CLAUSE_RE = re.compile(r"[;:,.!?()]|\s[-–—]\s|\b(?:and|but|because|while|although|though|whereas|so|when|before|after|until)\b")
_TR_CLAUSE_RE = re.compile(r"[;:,.!?()]|\s[-–—]\s|\b(?:ama|fakat|ancak|çünkü|oysa|ve)\b")

# Verbs that name one attitude for and against the same thing.
_EN_ATTITUDES = (
    ({"love", "like", "enjoy", "adore"}, {"hate", "dislike", "detest", "loathe"}),
    ({"support", "favor", "favour", "endorse"}, {"oppose", "against"}),
    ({"trust"}, {"distrust", "mistrust"}),
    ({"allow", "permit"}, {"forbid", "prohibit", "ban"}),
)
_TR_ATTITUDES = (
    ({"sev", "hoşlan", "bayıl"}, {"nefret"}),
    ({"destekle", "savun"}, {"karşı"}),
)


class _Predicate(NamedTuple):
    index: int
    attitude: Optional[int]  # index into the attitude table
    sign: int  # +1 for, -1 against; +1 for every other verb
    bases: frozenset
    negative: bool
    tense: str
    any_tense: bool  # "read", "cut": the form does not show the tense
    subject: Optional[int]  # position of a named subject ("my daughter studies"), None for the speaker
    own: bool  # said about the speaker or about "my ..."


def _attitude(bases: Iterable[str], table: Sequence[Tuple[Set[str], Set[str]]]) -> Tuple[Optional[int], int]:
    bases = set(bases)
    for i, (for_it, against) in enumerate(table):
        if bases & for_it:
            return i, 1
        if bases & against:
            return i, -1
    return None, 1


def _words(text: str) -> List[str]:
    text = re.sub(r"s'(?=\s)", "s's", text)  # "my students' lunch"
    return [w.replace("â", "a").replace("î", "i").replace("û", "u") for w in _WORD_RE.findall(text)]


def _clauses(sentence: str, language: str) -> List[List[str]]:
    parts = (_EN_CLAUSE_RE if language == "en" else _TR_CLAUSE_RE).split(sentence)
    clauses: List[List[str]] = []
    for words in (_words(p) for p in parts):
        if not words:
            continue
        starts_new = bool(_predicates(words, language)) if language == "tr" else any(w in _EN_SUBJECT for w in words) or (
            bool(clauses) and words[0] not in _EN_SKIP and any(f == "base" and b == words[0] for b, f in english_forms(words[0])) and len(words) > 1
        )
        # A Turkish clause ends with its verb: "Et yemem, vejetaryenim" is two clauses.
        closed = language == "tr" and bool(clauses) and any(p.index == len(clauses[-1]) - 1 for p in _predicates(clauses[-1], language))
        if clauses and not starts_new and not closed:
            clauses[-1] += words  # "I wash cars and bikes": the second part has no verb of its own
        else:
            clauses.append(words)
    return [_with_shared_object(clauses, i, language) for i in range(len(clauses))]


def _with_shared_object(clauses: List[List[str]], i: int, language: str) -> List[str]:
    """ "I repair clocks and sell them", "Saatleri tamir ederim ve satarım": the object is named in the clause before."""
    clause = clauses[i]
    before = _predicates(clauses[i - 1], language) if i else []
    if not before:
        return clause
    verb = before[-1].index
    if language == "tr":
        return clauses[i - 1][:verb] + clause if len(clause) == 1 else clause
    return clause + clauses[i - 1][verb + 1 :] if {"them", "it"} & set(clause) else clause


def _is_negative_en(word: str) -> bool:
    return word in _EN_NEGATION or word.endswith("n't") or word in ("dont", "doesnt", "didnt", "cant", "wont")


def _verb_en(words: List[str], start: int, subject: Optional[int], finite_only: bool) -> Optional[_Predicate]:
    """The English verb at or after `start`, past "do not", "never", "have" and adverbs."""
    j, helper = start, ""
    while j < len(words):
        w = words[j]
        if w in _EN_BE or w in _EN_HAVE:
            helper = "be" if w in _EN_BE else "have"
            past_helper = w in ("was", "were", "had")
        elif not (w in _EN_BEFORE_VERB or _is_negative_en(w) or w.endswith("ly")):
            break
        j += 1
    if j >= len(words):
        return None
    before = words[start:j]
    forms = english_forms(words[j])
    kinds = {f for _, f in forms}
    bases = frozenset(b for b, _ in forms)
    negative = any(_is_negative_en(b) for b in before) or bool({"no", "nothing"} & set(words[j : j + 3]))
    tense = "past" if "past" in kinds and "s" not in kinds else "present"
    if helper == "be" and "ing" not in kinds and words[j] != "against":
        bases, j, tense = frozenset({"be"}), j - 1, "past" if past_helper else "present"  # "is a carpenter", "is afraid of"
    elif helper == "have" and "past" not in kinds and not bases & _EN_SAME_PARTICIPLE:
        bases, j, tense = frozenset({"have"}), j - 1, "past" if past_helper else "present"  # "has a daughter"
    elif helper == "have":
        tense = "past"
    elif helper == "be":
        tense = "past" if past_helper else "present"
    elif finite_only and not before and not kinds & {"s", "past", "ing"} and _attitude(bases, _EN_ATTITUDES)[0] is None:
        return None
    if "will" in before:
        tense = "future"
    elif {"did", "didn't", "didnt"} & set(before):
        tense = "past"
    attitude, sign = _attitude(bases, _EN_ATTITUDES)
    any_tense = helper == "" and words[j] in _EN_SAME_PAST and not {"did", "didn't", "didnt"} & set(before)
    return _Predicate(j, attitude, sign, bases, negative, tense, any_tense, subject, True)


def _predicates_en(words: List[str]) -> List[_Predicate]:
    for i, w in enumerate(words):
        if w in _EN_SUBJECT:
            found = _verb_en(words, i + 1, None, False)
        elif w in ("i'm", "we're", "i've", "we've"):
            found = _verb_en(words, i, None, False)
        elif w in _EN_MINE and i + 2 < len(words):
            found = _verb_en(words, i + 2, i + 1, True)
        elif i == 0 and w not in _EN_SKIP:
            found = _verb_en(words, 0, None, False)  # "and never lend tools": the subject is in the clause before
        else:
            continue
        if found:
            return [found]
    return []


def _predicates(words: List[str], language: str) -> List[_Predicate]:
    """The verbs of a clause that say what the speaker, or "my ...", does or does not do."""
    if language == "en":
        return _predicates_en(words)
    found: List[_Predicate] = []
    owned = next((i for i, w in enumerate(words[:-1]) if any(f.mine and not f.case and f.base in _RELATIVES for f in turkish_noun_forms(w))), None)
    denied = bool({"asla", "hiç"} & set(words)) or "hiçbir" in words
    for i, w in enumerate(words):
        if re.fullmatch(r"karşı(?:y[ıi]m|y[ıi]z|d[ıi]r)?", w) and (i == len(words) - 1 or words[i + 1] in ("değilim", "değil", "değiliz") or (re.match(r"ç[ıi]k|dur", words[i + 1]) and not turkish_participle(words[i + 1]))):
            follow = words[i + 1] if i + 1 < len(words) else ""
            negative = follow.startswith("değil") or any(f.negative for f in turkish_verb_forms(follow))
            found.append(_Predicate(i, 1, -1, frozenset({"karşı"}), negative, "present", False, None, True))
            continue
        if w == "nefret" and i + 1 < len(words) and re.match(r"ed|et", words[i + 1]):
            forms = [f for f in turkish_verb_forms(words[i + 1]) if f.base == "et"]
            if forms:
                found.append(_Predicate(i, 0, -1, frozenset({"nefret"}), forms[0].negative, forms[0].tense, False, None, any(f.first_person for f in forms)))
            continue
        if w in ("var", "yok") and i == len(words) - 1 and i:
            mine = any(f.mine for f in turkish_noun_forms(words[i - 1]))
            found.append(_Predicate(i, None, 1, frozenset({"var"}), w == "yok", "present", False, None, mine))
            continue
        forms = turkish_verb_forms(w)
        if not forms or i < len(words) - 1:  # the verb closes a Turkish clause
            continue
        if i and words[i - 1] in ("nefret", "karşı"):
            continue
        attitude, sign = _attitude((f.base for f in forms), _TR_ATTITUDES)
        negative = any(f.negative for f in forms) or denied
        tenses = {f.tense for f in forms}
        first = any(f.first_person for f in forms)
        subject = None if first else owned
        bases = frozenset(f.base for f in forms)
        found.append(_Predicate(i, attitude, sign, bases, negative, "present" if len(tenses) > 1 else tenses.pop(), False, subject, first or owned is not None))
    return found


def _claim_predicate(words: List[str], language: str) -> Optional[_Predicate]:
    if language == "tr":
        found = _predicates(words, "tr")
        return found[-1] if found else None
    start = 1 if words and words[0] in ("he", "she", "they", "i") else 0
    # "Sells clocks", "Does not eat fish", or with a named subject: "Daughter studies in Germany".
    return _verb_en(words, start, None, True) or next((v for i in (1, 2) if (v := _verb_en(words, start + i, start, True))), None)


def _is_relative(word: str, language: str) -> bool:
    bases = {b for b, _ in english_forms(word)} if language == "en" else {f.base for f in turkish_noun_forms(word)}
    return bool(bases & _RELATIVES)


def _find(word: str, clause: List[str], language: str, skip: int) -> Optional[int]:
    def fits(w: str) -> bool:
        # "pays my neighbour's rent" does not say "pays neighbours".
        return same_base(word, w, language) and (language != "en" or "'s" in word or "'s" not in w)

    return next((i for i, w in enumerate(clause) if i != skip and fits(w)), None)


def _same_way(claim: List[str], c: int, clause: List[str], s: int, language: str) -> bool:
    """False for "moved to the city" and "moved out of the city", or "şehre" and "şehirden"."""
    if language == "tr":
        shared = {f.base for f in turkish_noun_forms(claim[c])} & {f.base for f in turkish_noun_forms(clause[s])}
        ways = [{f.case for f in turkish_noun_forms(w) if f.base in shared} for w in (claim[c], clause[s])]
        return not (("to" in ways[0] and "from" in ways[1] and "to" not in ways[1]) or ("from" in ways[0] and "to" in ways[1] and "from" not in ways[1]))
    near = [set(words[max(0, i - 3) : i]) for words, i in ((claim, c), (clause, s))]
    a, b = _EN_OPPOSITE_WAYS
    return not ((near[0] & a and near[1] & b and not near[0] & b) or (near[0] & b and near[1] & a and not near[1] & b))


def _set_apart(clause: List[str], i: int, language: str, verb: int = -1) -> bool:
    """True for a word that belongs to an exception or to another verb: "contracts without safeguards", "teachers who oppose X"."""
    if language == "tr":
        after = [w for j, w in enumerate(clause[i + 1 : i + 3], start=i + 1) if j != verb]
        return any(w in ("olmadan", "olmaksızın", "hariç", "dışında") for w in after) or any(
            turkish_participle(w) for w in after
        )
    return any(w in ("without", "except") for w in clause[max(0, i - 3) : i]) or any(w in ("who", "which", "whose") for w in clause[:i])


def _denied_after(words: List[str], i: int) -> bool:
    """ "I think exams should not be abolished": the negation comes after the main verb."""
    return sum(1 for w in words[i + 1 :] if w in ("not", "never", "cannot") or w.endswith("n't")) % 2 == 1


def about_something_else(claim: str, sentence: str, language: str, ignore_terms: Iterable[str] = ()) -> bool:
    """
    True when a sentence cannot deny the claim, because it has another verb and also misses a part of the claim.

    "I have no social media account" does not deny "is a social media expert", and "I don't trust people who lie"
    does not deny "lies".
    """
    if language not in ("en", "tr") or _COMPARISON_RE.search(normalize_text(claim)):
        return False
    ignore = set(ignore_terms)
    claim_words = [w for w in _words(normalize_text(claim)) if w not in ignore]
    asked = _claim_predicate(claim_words, language)
    if asked is None or asked.attitude is not None or asked.bases & _LIGHT_VERBS:
        return False
    clauses = _clauses(normalize_text(sentence), language)
    said = [(clause, p) for clause in clauses for p in _predicates(clause, language)]
    if not said or any(p.attitude is not None or asked.bases & p.bases for _, p in said):
        return False
    skip = _EN_SKIP | _EN_NEGATION if language == "en" else _TR_SKIP
    details = [w for i, w in enumerate(claim_words) if i != asked.index and w not in skip and not _is_negative_en(w)]
    if any(all(_find(w, clause, language, -1) is None for clause in clauses) for w in details):
        return True
    verb = claim_words[asked.index]
    if language == "tr":
        return any(turkish_participle(w) and any(w.startswith(b) for b in asked.bases) for clause in clauses for w in clause)
    return any(_find(verb, clause[clause.index(r) :], language, -1) is not None for clause in clauses for r in ("who", "which") if r in clause)


def lacks_a_detail(claim: str, sentence: str, language: str, ignore_terms: Iterable[str] = ()) -> bool:
    """True for a short claim ("sells cars") when the sentence does not name its object ("I sell clocks")."""
    ignore = set(ignore_terms)
    claim_words = [w for w in _words(normalize_text(claim)) if w not in ignore]
    asked = _claim_predicate(claim_words, language) if language in ("en", "tr") else None
    if asked is None or asked.attitude is not None:
        return False
    skip = _EN_SKIP | _EN_NEGATION if language == "en" else _TR_SKIP
    details = [w for i, w in enumerate(claim_words) if i != asked.index and w not in skip and not _is_negative_en(w)]
    return len(details) == 1 and _find(details[0], _words(normalize_text(sentence)), language, -1) is None


def match_statement(claim: str, sentence: str, language: str, ignore_terms: Iterable[str] = ()) -> Optional[str]:
    """aligned, contradicting or topical when the sentence has every word of the claim, else None."""
    ignore = set(ignore_terms)
    claim_text, sentence_text = (re.sub(r"\b(not) only\b", " ", normalize_text(t)) for t in (claim, sentence))
    if language not in ("en", "tr") or sentence_text.endswith("?"):
        return None
    if _COMPARISON_RE.search(claim_text) or _COMPARISON_RE.search(sentence_text):
        return None
    claim_words = [w for w in _words(claim_text) if w not in ignore]
    asked = _claim_predicate(claim_words, language)
    if asked is None:
        return None
    skip = _EN_SKIP | _EN_NEGATION if language == "en" else _TR_SKIP
    if language == "en" and asked.bases & {"be", "have"}:
        skip = skip - {"up", "down", "out", "off", "away"}
    details = [i for i, w in enumerate(claim_words) if i != asked.index and w not in skip and not _is_negative_en(w)]
    if language == "tr" and asked.bases & {"nefret", "karşı"}:
        details = [i for i in details if i < asked.index]
    if not details:
        return None
    only_other: Optional[str] = None
    limited = bool({"without", "except", "who", "which", "whose", "olmadan", "olmaksızın", "hariç", "dışında"} & set(claim_words))
    has_relative = not asked.negative and bool(asked.bases & {"have", "var"}) and _is_relative(claim_words[details[0]], language)
    for clause in _clauses(sentence_text, language):
        for said in _predicates(clause, language):
            if has_relative and said.subject is not None and said.tense == "present":
                if all(_find(claim_words[i], clause, language, -1) is not None for i in details):
                    return ALIGNED
            if asked.attitude is not None:
                if said.attitude != asked.attitude:
                    continue
            elif not asked.bases & said.bases:
                continue
            places = {i: _find(claim_words[i], clause, language, said.index) for i in details}
            missing = [i for i, p in places.items() if p is None]
            if missing:
                if len(details) > 1 and len(missing) == 1 and asked.attitude is None and asked.negative != said.negative:
                    known = {p for p in places.values() if p is not None}
                    near = clause[: said.index] if language == "tr" else clause[said.index + 1 :]
                    other = [w for i, w in enumerate(clause) if w in near and i not in known and w not in skip and w not in _EN_MINE]
                    if other and not _is_negative_en(other[0]):
                        only_other = TOPICAL  # "I don't give my students homework" does not deny "gives students books"
                continue
            if not limited and any(_set_apart(clause, p, language, said.index) for p in places.values()):
                continue
            stated = _EN_NOT_STATED if language == "en" else set()
            if language == "en" and _EN_MODAL & set(clause[: said.index]):
                return None
            if any(w in stated or (language == "tr" and _TR_NOT_STATED_RE.search(w)) for w in clause):
                return None
            named = said.subject is None or said.subject in places.values()
            if not said.own or not named or (
                said.tense != asked.tense and not said.any_tense and not (said.negative and asked.tense == "present")
            ):
                return TOPICAL
            if not all(_same_way(claim_words, c, clause, s, language) for c, s in places.items()):
                return TOPICAL
            if language == "en" and _denied_after(claim_words, asked.index) != _denied_after(clause, said.index):
                thinks = asked.bases & {"think", "believe", "say", "find"} and not asked.negative and not said.negative
                return CONTRADICTING if thinks else TOPICAL
            same_side = asked.sign == said.sign
            if not same_side and (asked.negative or said.negative):
                # "does not oppose" is not yet "supports"; "does not support" and "against" do agree.
                for_side = asked if asked.sign > 0 else said
                against = said if asked.sign > 0 else asked
                return ALIGNED if for_side.negative and not against.negative else TOPICAL
            return ALIGNED if same_side == (asked.negative == said.negative) else CONTRADICTING
    return only_other
