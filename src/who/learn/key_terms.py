"""
Key terms of a person's text without an AI model: the content words and word pairs that recur.

Used for the concept graph when no provider is set up, for the frequent words of `learn` and for `topics`.
Turkish words are grouped by their stem ("arılarımı", "arılar" and "arı" are one term); English plurals are
grouped the same way. Function words, numbers, days, months and words that look like finite verbs are left out,
so a sentence-initial "On Saturdays" or "I keep" is not a concept.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from who.engine.stance import stem as _en_stem
from who.utils.provenance import detect_passage_language

FUNCTION_WORDS = frozenset(
    """
    a about above across after again against ahead all almost along also although always am among an and another any
    anyone anything behind beside besides beyond inside outside
    are around as at away back be because been before being below between both but by can cannot could did do does
    doing done down during each either else enough even ever every everyone everything few for from further get gets
    getting give given go goes going gone got had has have having he her here hers herself him himself his how however
    i if in into is it its itself just keep keeps kept know knew less let like likely made make makes making many may
    maybe me might mine more most much must my myself near need needs never new next no nor not nothing now of off often
    on once one only onto or other others our ours ourselves out over own perhaps put quite rather really said same say
    says see seem seems several shall she should since so some someone something sometimes soon still such take takes
    than that the their theirs them themselves then there therefore these they thing things think this those though
    through thus to together too toward towards under until up upon us use used uses using usually very via was way
    we well were what whatever when where whether which while who whom whose why will with within without would yes
    yet you your yours yourself yourselves don't doesn't didn't isn't aren't wasn't weren't won't can't couldn't
    shouldn't wouldn't i'm i've i'd i'll it's that's there's we're they're you're let's
    acaba ad ama ancak artık aslında az bana bari bazen bazı bazıları belki ben bence beni benim bile bir biraz birçok
    biri birisi birkaç birşey biz bize bizi bizim bu buna bunda bundan bunlar bunları bunların bunu bunun burada
    böyle böylece cok çok çünkü da daha dahi de defa değil diye diğer dolayı dolayısıyla eğer en fakat falan filan
    gibi göre hala halen hangi hani hatta hem henüz hep hepsi her herhangi herkes hiç hiçbir için icin ile ilgili
    ise işte iste itibaren kadar kendi kendine kendini kez ki kim kimse lakin mi mı mu mü nasıl nasil ne neden nedense
    nerede nereye niye o olan olarak oldu olduğu olduğunu olmak olmaz olsun olur on ona ondan onlar onları onların onu
    onun orada öyle oysa önce sonra rağmen sadece sana sanki seni senin siz size sizi sizin şey şeyi şeyler şimdi aynı hakkında üzerine ayrıca yeniden tekrar
    selam merhaba nasılsın naber günaydın iyiyim teşekkürler teşekkür sağol hello thanks thank
    şöyle şu şuna şunu tabii tam tüm ve veya ya yani yine yok zaten üzere evet hayır tamam aynen peki
    muhtemel muhtemelen olası olasılıkla sanırım galiba herhalde probably possibly likely unlikely certainly
    sonunda başında içinde içinden üzerinde üstünde altında arasında yanında önünde arkasında karşısında dışında
    boyunca sırasında yüzünden sayesinde
    ister yapar eder olur alır verir bilir sever söyler görür kalır bulur çalışır düşünür
    """.split()
)

NUMBER_WORDS = frozenset(
    """
    zero two three four five six seven eight nine ten eleven twelve twenty thirty hundred thousand million first
    second third fourth fifth half
    sıfır iki üç dört beş altı yedi sekiz dokuz yirmi otuz kırk elli yüz bin milyon birinci ikinci üçüncü yarım
    """.split()
)

CALENDAR_WORDS = frozenset(
    """
    monday tuesday wednesday thursday friday saturday sunday mondays tuesdays wednesdays thursdays fridays saturdays
    sundays today tomorrow yesterday tonight morning mornings evening evenings night nights week weeks weekend
    weekends day days year years month months january february march april may june july august september october
    november december
    pazartesi salı çarşamba perşembe cuma cumartesi pazar bugün yarın dün sabah akşam gece hafta haftasonu gün
    yıl ay ocak şubat mart nisan mayıs haziran temmuz ağustos eylül ekim kasım aralık
    """.split()
)

_SKIP = FUNCTION_WORDS | NUMBER_WORDS | CALENDAR_WORDS
# Turkish typed without Turkish letters ("cok", "degil", "hakkinda"): used only for Turkish text, so that the
# English "son" or "ama" are not affected.
_TR_ASCII_SKIP = frozenset(w.translate(str.maketrans("çğıöşü", "cgiosu")) for w in _SKIP) - _SKIP

# Finite verb endings in Turkish ("yapıyorum", "gittim", "ederim", "yapmalı"); nouns rarely end like this.
_TR_VERB_END = re.compile(
    r"(?:[ıiuü]?yor(?:[ıiuü]m|sun|uz|sunuz|lar|du[mk]?)?|[dt][ıi](?:m|n|k|nız|niz)|[dt][uü](?:k|nuz|nüz)|m[ıiuü]ş(?:[ıiuü]m|t[ıiuü]r)?"
    r"|[ae]c[ae]k(?:t[ıi]r)?|[ae]c[ae]ğ[ıi]m|m[ae]k|m[ae]l[ıi]|m[ae]z|[ae]r[ıi]m|[ıiuü]r[ıiuü]m|[ae]r[ıi]z|[ıiuü]r[ıiuü]z"
    r"|m[ae]m|m[ae]y[ıi]z|[ae]yim|[ae]l[ıi]m)$"
)
# Passive present ("yapılır", "temizlenir") and conditionals ("gelmezse", "okursa", "geliyorsa"), only in words of
# 6+ letters, so that "sınır", "borsa" and "Bursa" stay nouns.
_TR_LONG_VERB_END = re.compile(r"(?:[aeıiuü][ln][ıiuü]r|m[ae]zs[ae]|[aeıiuü]rs[ae]|yors[ae])$")
# Common nouns that end like a verb ("ekmek" like "gitmek", "eğitim" like "yaptım", "tasarım" like "yaparım",
# "gelecek" like "o gelecek"). Nothing in the word itself tells them apart, so they are listed.
_TR_VERB_LIKE_NOUNS = frozenset(
    """
    ekmek yemek çakmak parmak ırmak kaymak damak basamak yardım kadın eğitim üretim tasarım yatırım tarım satım
    yıldırım bildirim indirim durum yorum kurum altın gelecek içecek yiyecek
    """.split()
)
# "kitabı" / "kitap", "ağacı" / "ağaç", "ekmeği" / "ekmek": the last consonant of a stem is softened before a vowel.
_TR_HARDEN = str.maketrans({"b": "p", "c": "ç", "ğ": "k"})
# Turkish case, plural and possessive endings, longest first. Stripped while a stem of 3+ letters remains.
_TR_SUFFIXES = (
    "larından", "lerinden", "larında", "lerinde", "larını", "lerini", "ları", "leri", "lar", "ler",
    "ımız", "imiz", "umuz", "ümüz", "ınız", "iniz", "unuz", "ünüz",
    "yla", "yle", "dan", "den", "tan", "ten", "nın", "nin", "nun", "nün", "nda", "nde",
    "ın", "in", "un", "ün", "ım", "im", "um", "üm", "da", "de", "ta", "te", "la", "le",
    "ya", "ye", "yı", "yi", "yu", "yü", "sı", "si", "su", "sü", "ı", "i", "u", "ü", "a", "e",
)
# English words right after these are verbs ("I keep", "we sell", "to build").
_EN_VERB_CUES = frozenset("i we you they he she it to will would can could should must don't didn't never always".split())

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# Links, file names and identifiers ("report_final.pdf", "www.x.com", "a/b") are not words of the person.
_NOT_TEXT_RE = re.compile(r"\S*(?:https?://|www\.|[_/\\@]|\.[A-Za-z]{2,4}\b)\S*")


def _lower(word: str) -> str:
    """Lowercase; a leading Turkish "I" becomes "ı" only in a word with other Turkish letters ("Işık", not "Institutional")."""
    if word[:1] == "İ":
        return "i" + word[1:].lower()
    if word[:1] == "I" and any(ch in "çğıöşüÇĞÖŞÜ" for ch in word[1:]):
        return "ı" + word[1:].lower()
    return word.lower()


def _tr_forms(word: str, shortest: int = 3) -> List[str]:
    """The word and each shorter stem on the way to its stem ("altıda", "altı", "alt")."""
    forms = [word]
    for _ in range(4):
        for suffix in _TR_SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= shortest:
                word = word[: -len(suffix)]
                forms.append(word)
                break
        else:
            break
    return forms


def tr_stem(word: str) -> str:
    """Strip Turkish case, plural and possessive endings ("arılarımı" -> "arı", "kitabı" -> "kitap"), keeping 3+ letters."""
    forms = [f[:-1] + f[-1].translate(_TR_HARDEN) for f in _tr_forms(word)]
    return next((f for f in forms if f in _TR_VERB_LIKE_NOUNS), forms[-1])


def text_language(text: str) -> str:
    """'tr' or 'en' for the whole text (mixed text counts as Turkish, so its suffixes are handled)."""
    lang = detect_passage_language(text)
    return "tr" if lang in ("tr", "mixed") else "en"


def content_tokens(sentence: str, lang: str, ignore: Iterable[str] = ()) -> List[Tuple[str, str]]:
    """
    (stem, surface) for each content word of one sentence, in order. A gap (function word, verb, number) is a
    ("", "") entry, so word pairs are only formed from neighbours.
    """
    ignore_set = {w.lower() for w in ignore}
    out: List[Tuple[str, str]] = []
    words = _TOKEN_RE.findall(_NOT_TEXT_RE.sub(" ", sentence))
    for pos, word in enumerate(words):
        low = _lower(word)
        prev = _lower(words[pos - 1]) if pos else ""
        skip = (
            len(low) < 3
            or low in _SKIP
            or low in ignore_set
            or (lang == "tr" and (low in _TR_ASCII_SKIP or tr_stem(low) in _SKIP or tr_stem(low) in _TR_ASCII_SKIP))
            or (lang == "tr" and any(f in NUMBER_WORDS for f in _tr_forms(low, 2)))  # "altıda", "üçünde"
            or (
                lang == "tr"
                and tr_stem(low) not in _TR_VERB_LIKE_NOUNS
                and (
                    (_TR_VERB_END.search(low) is not None and len(low) >= 5)
                    or (_TR_LONG_VERB_END.search(low) is not None and len(low) >= 6)
                )
            )
            or (lang == "en" and prev in _EN_VERB_CUES and not word[:1].isupper())
            or (lang == "en" and low.endswith("ly") and len(low) > 5)
        )
        if skip:
            out.append(("", ""))
            continue
        key = tr_stem(low) if lang == "tr" else _en_stem(low)
        out.append((key, word if (pos > 0 and word[:1].isupper()) else low))
    return out


def key_terms(
    texts: Sequence[str] | str,
    ignore: Iterable[str] = (),
    max_terms: int = 8,
    min_count: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    The recurring content words and word pairs of the texts, most frequent first:
    [{"term": "arı", "count": 3, "sentence": "Arılarımı her sabah kontrol ederim."}, ...]

    A term must occur at least twice, except in a short text (under 300 words), where single words may fill the
    list after the recurring ones. Pairs come before the single words they contain.
    """
    if isinstance(texts, str):
        texts = [texts]
    joined = "\n".join(str(t or "") for t in texts)
    if not joined.strip():
        return []
    lang = text_language(joined)
    ignore_words = [w for name in ignore for w in _TOKEN_RE.findall(str(name or ""))]
    total_words = len(_TOKEN_RE.findall(joined))
    if min_count is None:
        min_count = 2

    single: Counter[str] = Counter()
    pair: Counter[Tuple[str, str]] = Counter()
    surfaces: Dict[object, Counter[str]] = {}
    first_seen: Dict[object, int] = {}
    sentence_of: Dict[object, str] = {}
    order = 0
    for sentence in _SENTENCE_RE.split(joined):
        sentence = sentence.strip()
        if not sentence:
            continue
        toks = content_tokens(sentence, lang, ignore_words)
        for i, (key, surface) in enumerate(toks):
            if not key:
                continue
            single[key] += 1
            surfaces.setdefault(key, Counter())[surface] += 1
            first_seen.setdefault(key, order)
            sentence_of.setdefault(key, sentence)
            order += 1
            if i + 1 < len(toks) and toks[i + 1][0]:
                pk = (key, toks[i + 1][0])
                pair[pk] += 1
                surfaces.setdefault(pk, Counter())[f"{surface} {toks[i + 1][1]}"] += 1
                first_seen.setdefault(pk, order)
                sentence_of.setdefault(pk, sentence)

    def shown(key: object) -> str:
        forms = surfaces[key]
        # The shortest form that occurs in the text ("arılar" before "arılarımı"); then the most frequent one.
        return sorted(forms, key=lambda f: (len(f), -forms[f], f))[0]

    # An English word that mostly stands before another content word describes it ("strategic" in
    # "strategic trust"): it is shown inside its pairs, not on its own.
    as_modifier: Counter[str] = Counter()
    for (a, _b), n in pair.items():
        as_modifier[a] += n
    candidates: List[Tuple[int, int, int, object]] = []
    for pk, n in pair.items():
        if n >= min_count:
            candidates.append((1, n, -first_seen[pk], pk))
    for key, n in single.items():
        # Only in English: a Turkish first noun is often the topic itself ("bal hasadı", "bal kavanozu").
        if n >= min_count and (lang == "tr" or as_modifier[key] < 0.6 * n):
            candidates.append((0, n, -first_seen[key], key))
    candidates.sort(key=lambda c: (-c[0], -c[1], -c[2]))

    chosen: List[object] = []
    covered: set = set()
    for _is_pair, n, _, key in candidates:
        if isinstance(key, tuple):
            chosen.append(key)
            covered.update(k for k in key if single[k] <= n)
        elif key not in covered:
            chosen.append(key)
        if len(chosen) >= max_terms:
            break

    if len(chosen) < max_terms and total_words < 300:
        rest = sorted((k for k in single if k not in chosen and k not in covered), key=lambda k: first_seen[k])
        chosen.extend(rest[: max_terms - len(chosen)])

    return [{"term": shown(k), "count": pair[k] if isinstance(k, tuple) else single[k], "sentence": sentence_of[k]} for k in chosen]
