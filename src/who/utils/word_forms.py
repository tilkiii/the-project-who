"""
Word forms for the offline checks: which base a Turkish or English word may come from.

Without a dictionary a form is often ambiguous ("yazın": in summer / your writing), so each function returns
every base that the endings allow. Two words are forms of one word when they share a base of the same kind.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import FrozenSet, NamedTuple, Set, Tuple

# Turkish verbs: root + negation + tense + person.
_TR_VERB_ENDINGS: Tuple[Tuple[re.Pattern[str], bool, str], ...] = tuple(
    (re.compile(rf"^(.{{2,}}?){pattern}$"), negative, tense)
    for pattern, negative, tense in (
        (r"m[ıiuü]yor(?P<p>[uü]m|[uü]z|lar|sun)?", True, "present"),
        (r"(?:[ıiuü])?yor(?P<p>[uü]m|[uü]z|lar|sun)?", False, "present"),
        (r"m[ae]z(?P<p>l[ae]r|s[ıi]n)?", True, "present"),
        (r"m(?:[ae](?P<p>m|y[ıi]z))", True, "present"),
        (r"[aeıiuü]?r(?P<p>[ıiuü]m|[ıiuü]z|l[ae]r|s[ıiuü]n)?", False, "present"),
        (r"m[ae]kt[ae](?:y?(?P<p>[ıi]m|[ıi]z))?", False, "present"),
        (r"m[ae]d[ıi](?P<p>m|k|l[ae]r|n)?", True, "past"),
        (r"[dt][ıiuü](?P<p>m|k|l[ae]r|n)?", False, "past"),
        (r"m[ae]m[ıi]ş(?P<p>[ıi]m|[ıi]z|l[ae]r)?", True, "past"),
        (r"m[ıiuü]ş(?P<p>[ıiuü]m|[ıiuü]z|l[ae]r)?", False, "past"),
        (r"m[ae]y[ae]c[ae](?:k|ğ)(?P<p>[ıi]m|[ıi]z|l[ae]r)?", True, "future"),
        (r"y?[ae]c[ae](?:k|ğ)(?P<p>[ıi]m|[ıi]z|l[ae]r)?", False, "future"),
    )
)
_TR_SHORT_NOUNS = {"at", "ay", "ev", "et", "iş", "su", "ad", "el", "ot", "ün", "ip", "un"}
_TR_SOFTENED = {"b": "p", "c": "ç", "d": "t", "ğ": "k"}
# "şehir" loses its vowel before an ending: "şehre", "oğlum".
_TR_VOWEL_DROP = {
    "şehr": "şehir", "oğl": "oğul", "fikr": "fikir", "akl": "akıl", "ism": "isim", "resm": "resim", "burn": "burun",
    "ağz": "ağız", "nehr": "nehir", "vakt": "vakit", "sabr": "sabır", "zihn": "zihin", "şekl": "şekil", "karn": "karın",
    "beyn": "beyin", "boyn": "boyun", "omz": "omuz", "gönl": "gönül", "hakk": "hak", "ömr": "ömür", "izn": "izin",
}
# One entry per ending: a buffer letter gives its own entry, so that every split is tried ("arabası-nı", "arabasın-ı").
_TR_CASE_RES = tuple(
    (re.compile(rf"^(.{{2,}}){p}$"), case)
    for p, case in (
        (r"[ıiuü]", ""), (r"[yn][ıiuü]", ""), (r"[ae]", "to"), (r"[yn][ae]", "to"),
        (r"[dt][ae]", "in"), (r"n[dt][ae]", "in"), (r"[dt][ae]n", "from"), (r"n[dt][ae]n", "from"),
        (r"[ıiuü]n", ""), (r"n[ıiuü]n", ""), (r"l[ae]", ""), (r"yl[ae]", ""),
    )
)
_TR_POSSESSIVE_RES = tuple(
    (re.compile(rf"^(.{{2,}}){p}$"), mine)
    for p, mine in (
        (r"m", True), (r"[ıiuü]m", True), (r"m[ıiuü]z", True), (r"[ıiuü]m[ıiuü]z", True), (r"s[ıiuü]", False), (r"[ıiuü]", False),
    )
)
_TR_PLURAL_RE = re.compile(r"^(.{2,})l[ae]r$")


class VerbForm(NamedTuple):
    base: str
    negative: bool
    tense: str  # present, past or future
    first_person: bool


class NounForm(NamedTuple):
    base: str
    case: str  # to, from, in or ""
    mine: bool


def _tr_verb_roots(root: str) -> Set[str]:
    roots = {root}
    if root[-1] in "dğ":
        roots.add(root[:-1] + _TR_SOFTENED[root[-1]])
    if root in ("yi", "di"):
        roots.add(root[0] + "e")
    return {r for r in roots if re.search(r"[aeıioöuü]", r)}


@lru_cache(maxsize=8192)
def turkish_verb_forms(word: str) -> FrozenSet[VerbForm]:
    """Every (root, negation, tense, person) that the endings of a conjugated Turkish verb allow."""
    forms: Set[VerbForm] = set()
    for pattern, negative, tense in _TR_VERB_ENDINGS:
        m = pattern.match(word)
        if not m:
            continue
        first = bool(re.fullmatch(r"[ıiuü]?m|y?[ıiuü]z|k", m.group("p") or ""))
        root = m.group(1)
        roots = _tr_verb_roots(root)
        if "yor" in word:
            # The last vowel of the root is lost or changed before "-iyor": "söylüyor", "istemiyor", "okuyor".
            vowel = word[len(root)]
            roots |= {root + "a", root + "e"} | ({root + vowel} if vowel in "ıiuü" else set())
        elif re.search(r"^[aeıiuü]", word[len(root):]) and tense == "present" and not negative:
            roots.add(root + word[len(root)])  # "yıkar" is "yıka-r", "içer" is "iç-er"
        forms |= {VerbForm(r, negative, tense, first) for r in roots}
        if negative and len(root) > 3 and root[-1] in "ae":
            # "okuyamam": cannot read. The root is "oku".
            forms |= {VerbForm(r, negative, tense, first) for r in _tr_verb_roots(re.sub(r"y?[ae]$", "", root))}
    return frozenset(forms)


@lru_cache(maxsize=8192)
def turkish_noun_forms(word: str) -> FrozenSet[NounForm]:
    """Every (stem, case, "my") that plural, possessive and case endings allow."""
    stem_part, _, ending = word.partition("'")  # "Almanya'da"
    forms = {NounForm(word.replace("'", ""), "", False)}
    if ending:
        case = next((c for r, c in _TR_CASE_RES if r.match("xx" + ending)), "")
        forms.add(NounForm(stem_part, case, False))
        return frozenset(forms)
    with_case = forms | {NounForm(m.group(1), case, False) for r, case in _TR_CASE_RES if (m := r.match(word))}
    owned = set(with_case)
    for f in with_case:
        owned |= {NounForm(m.group(1), f.case, mine) for r, mine in _TR_POSSESSIVE_RES if (m := r.match(f.base))}
    single = set(owned)
    for f in owned:
        if m := _TR_PLURAL_RE.match(f.base):
            single.add(NounForm(m.group(1), f.case, f.mine))
    result = set()
    for f in single:
        if len(f.base) < 3 and f.base not in _TR_SHORT_NOUNS and f.base != word:
            continue
        result.add(f)
        if f.base[-1] in _TR_SOFTENED and f.base != word:
            result.add(f._replace(base=f.base[:-1] + _TR_SOFTENED[f.base[-1]]))
        if f.base in _TR_VOWEL_DROP:
            result.add(f._replace(base=_TR_VOWEL_DROP[f.base]))
    return frozenset(result)


_EN_IRREGULAR = {
    "be": "am is are was were been being", "eat": "ate eaten", "run": "ran", "write": "wrote written", "buy": "bought",
    "sell": "sold", "pay": "paid", "take": "took taken", "give": "gave given", "go": "went gone", "get": "got gotten",
    "make": "made", "have": "has had", "do": "does did done", "say": "said", "see": "saw seen", "know": "knew known",
    "think": "thought", "teach": "taught", "build": "built", "leave": "left", "feel": "felt", "keep": "kept",
    "read": "read", "quit": "quit", "put": "put", "cut": "cut", "let": "let", "set": "set", "lose": "lost",
    "grow": "grew grown", "drive": "drove driven", "ride": "rode ridden", "speak": "spoke spoken", "sing": "sang sung",
    "swim": "swam swum", "drink": "drank drunk", "begin": "began begun", "break": "broke broken", "choose": "chose chosen",
    "fly": "flew flown", "find": "found", "hold": "held", "lend": "lent", "send": "sent", "spend": "spent", "win": "won",
    "wear": "wore worn", "meet": "met", "sleep": "slept", "stand": "stood", "tell": "told", "bring": "brought",
    "fight": "fought", "catch": "caught", "draw": "drew drawn", "throw": "threw thrown", "steal": "stole stolen",
    "become": "became", "come": "came", "fall": "fell fallen", "forget": "forgot forgotten", "lead": "led", "lie": "lying",
    "man": "men", "woman": "women", "child": "children", "person": "people", "foot": "feet", "tooth": "teeth",
}
_EN_BASE_OF = {form: base for base, forms in _EN_IRREGULAR.items() for form in forms.split()}


@lru_cache(maxsize=8192)
def english_forms(word: str) -> FrozenSet[Tuple[str, str]]:
    """Every (base, form) of an English word; form is "base", "s", "past" or "ing"."""
    word = re.sub(r"'s$|'$", "", word)
    forms = {(word, "base")}
    if word in _EN_BASE_OF:
        base = _EN_BASE_OF[word]
        forms.add((base, "s" if word in ("is", "has", "does") else "base" if word in ("am", "are") else "ing" if word.endswith("ing") else "past"))
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        forms.add((word[:-1], "s"))
        if word.endswith("ies"):
            forms.add((word[:-3] + "y", "s"))
        elif re.search(r"(?:s|x|z|ch|sh|o)es$", word):
            forms.add((word[:-2], "s"))
    for ending, form in (("ed", "past"), ("ing", "ing")):
        cut = word[: -len(ending)]
        if word.endswith(ending) and len(cut) >= 2 and re.search(r"[aeiouy]", cut):
            forms |= {(cut, form), (cut + "e", form)}
            if len(cut) > 2 and cut[-1] == cut[-2] and cut[-1] not in "ls":
                forms.add((cut[:-1], form))
            if form == "past" and cut.endswith("i"):
                forms.add((cut[:-1] + "y", form))
    return frozenset(forms)


def same_base(a: str, b: str, language: str) -> bool:
    """True when both words can be forms of one word: "washes" / "wash", "arabasını" / "arabamı", "içerim" / "içiyor"."""
    if a == b:
        return True
    if language == "en":
        return bool({x for x, _ in english_forms(a)} & {x for x, _ in english_forms(b)})
    if {f.base for f in turkish_noun_forms(a)} & {f.base for f in turkish_noun_forms(b)}:
        return True
    return bool({f.base for f in turkish_verb_forms(a)} & {f.base for f in turkish_verb_forms(b)})


_TR_PARTICIPLE_RE = re.compile(r"^.{2,}(?:y?[ae]n|[dt][ıiuü](?:ğ[ıiuü]|k)\w*)$")
_TR_NOT_PARTICIPLE = set(
    "insan zaman neden orman düşman roman liman keman duman saman hemen bazen erken zaten doksan seksen meydan uzman tren "
    "düzen ekran vatan plan alan beden maden eleman kahraman kaptan çoban fincan kazan tavan ilan yalan patlıcan ramazan "
    "nisan haziran lisan destan artık yandan".split()
)


def turkish_participle(word: str) -> bool:
    """A verb used like an adjective: "karşı çıkan öğretmenler", "sevdiğim kitap"."""
    return bool(_TR_PARTICIPLE_RE.match(word)) and word not in _TR_NOT_PARTICIPLE and not any(
        f.case == "from" for f in turkish_noun_forms(word)
    )
