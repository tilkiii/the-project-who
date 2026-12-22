"""
Search over everything the person said, on this computer.

The person's text is cut into passages of a few sentences. The word search ranks all of them: a rare word of the
question counts more than a common one, and every form of a word counts ("sells" / "sold", "kitabım" / "kitapları").
`search_corpus` joins this ranking with the one of the vector index, which finds the same thing said in other words.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from who.config import settings
from who.utils.logger import get_logger
from who.utils.provenance import extract_target_primary_passages
from who.utils.text_cleaner import (
    _derive_target_name_exclusions,
    _matching_words,
    _search_words,
    is_boilerplate_or_junk,
    search_terms,
)

logger = get_logger("who.vault.passage_search")

PASSAGE_CHARS = 900  # a paragraph longer than this is cut
JOIN_CHARS = 700  # paragraphs shorter than this are joined with their neighbours
_FEW_PASSAGES = 12
_K1 = 1.2
_B = 0.5
_RRF_K = 20
_CANDIDATES = 30

_SENTENCE_BREAK_RE = re.compile(
    r"(?:(?<=[.!?…])|(?<=[.!?…][\"'”’»)\]]))\s+(?=[\"'“‘«(\[]*[A-ZÇĞİÖŞÜ0-9])"
)


def split_long_text(text: str, limit: int = PASSAGE_CHARS) -> List[str]:
    """Cut a text into pieces of at most about `limit` characters, between sentences where that is possible."""
    if len(text) <= limit:
        return [text]
    pieces: List[str] = []
    current = ""
    for sentence in _SENTENCE_BREAK_RE.split(text):
        while len(sentence) > limit:  # no sentence end for a page: cut between words
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def short_quote(text: str, limit: int = 300) -> str:
    """The first sentences of a paragraph, word for word, for places that show or send only a sample."""
    return split_long_text(text, limit)[0]


def build_passages(
    units: List[Dict[str, Any]], source_id: str, limit: int = PASSAGE_CHARS, join: int = JOIN_CHARS
) -> List[Dict[str, Any]]:
    """
    Turn the person's own paragraphs into passages of up to about `limit` characters.

    Neighbours are joined up to `join` characters and long paragraphs are cut between sentences. Words of the person that stand on
    both sides of somebody else's words are never joined.
    """
    passages: List[Dict[str, Any]] = []
    group: List[Dict[str, Any]] = []

    def flush() -> None:
        nonlocal group
        if group:
            start, end = group[0]["start"], group[-1]["end"]
            ids = [u["id"] for u in group]
            passages.append({
                "text": "\n".join(u["text"] for u in group),
                "line_start": start,
                "line_end": end,
                "passage_id": ids[0] if len(ids) == 1 else f"{source_id}#L{start}-L{end}",
                "source_passage_ids": ",".join(ids[:20]),
                "attribution_basis": group[0]["basis"],
            })
        group = []

    for unit in units:
        text = str(unit.get("text") or "").strip()
        if not text:
            continue
        start = int(unit.get("line_start", 1))
        end = int(unit.get("line_end", start + text.count("\n")))
        turn = unit.get("contiguous_target_group")
        base = {
            "start": start,
            "end": end,
            "id": str(unit.get("passage_id") or f"{source_id}#L{start}-L{end}"),
            "basis": str(unit.get("attribution_basis") or "corpus_chunk"),
            "turn": turn,
        }
        if group:
            last = group[-1]
            both_known = turn is not None and last["turn"] is not None
            if (turn != last["turn"]) if both_known else (start > last["end"] + 1):
                flush()
        for piece in split_long_text(text, limit):
            if group and sum(len(u["text"]) + 1 for u in group) + len(piece) > join:
                flush()
            if group and group[-1]["id"] == base["id"]:
                group[-1]["text"] += f" {piece}"
            else:
                group.append({**base, "text": piece})
    flush()
    return passages


class _Index:
    """The passages of one profile with the word counts that the ranking needs."""

    def __init__(self, passages: List[Dict[str, Any]]):
        self.passages = passages
        self.counts = [Counter(_search_words(p["text"])) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.where: Dict[str, List[int]] = {}
        for i, counts in enumerate(self.counts):
            for word in counts:
                self.where.setdefault(word, []).append(i)
        self.vocabulary = set(self.where)

    def rank(self, terms: set[str]) -> List[Tuple[float, int, int]]:
        """(score, number of matched words, passage) for every passage that has a word of the query."""
        scores: Dict[int, float] = {}
        hits: Counter = Counter()
        for term in terms:
            forms = _matching_words(term, self.vocabulary)
            found: Counter = Counter()
            for form in forms:
                for i in self.where[form]:
                    found[i] += self.counts[i][form]
            if not found:
                continue
            rarity = math.log(1 + (len(self.passages) - len(found) + 0.5) / (len(found) + 0.5))
            for i, n in found.items():
                norm = _K1 * (1 - _B + _B * self.lengths[i] / self.average)
                scores[i] = scores.get(i, 0.0) + rarity * n * (_K1 + 1) / (n + norm)
                hits[i] += 1
        return sorted(((score, hits[i], i) for i, score in scores.items()), key=lambda x: (-x[0], x[2]))


_cache: Dict[Tuple[str, str], Tuple[Tuple, _Index]] = {}


def _passages_of(documents: List[Tuple[str, List[Dict[str, Any]]]], join: int) -> List[Dict[str, Any]]:
    passages: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for name, units in documents:
        for passage in build_passages(units, name, join=join):
            text = passage["text"]
            if text not in seen and not is_boilerplate_or_junk(text, min_length=8):
                seen.add(text)
                passages.append({**passage, "source_id": name})
    return passages


def _index_for(raw_data_dir: Path, target_name: str) -> _Index:
    files = sorted([*raw_data_dir.glob("*.md"), *raw_data_dir.glob("*.txt")])
    state = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    key = (str(raw_data_dir), target_name)
    if key in _cache and _cache[key][0] == state:
        return _cache[key][1]
    documents: List[Tuple[str, List[Dict[str, Any]]]] = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning(f"{path.name} could not be read and is not searched ({exc}).")
            continue
        documents.append((path.name, extract_target_primary_passages(content, target_name=target_name, source_id=path.name)))
    passages = _passages_of(documents, JOIN_CHARS)
    if len(passages) < _FEW_PASSAGES:
        # A short text: every statement stands for itself.
        passages = _passages_of(documents, 0)
    if len(_cache) >= 4:
        _cache.pop(next(iter(_cache)))
    _cache[key] = (state, _Index(passages))
    return _cache[key][1]


def search_words(raw_data_dir: Path, query: str, target_name: str, top_k: int = 8) -> List[Dict[str, Any]]:
    """The person's passages that share the most telling words with the query, best first."""
    if not query.strip() or not Path(raw_data_dir).exists():
        return []
    terms = search_terms(query, _derive_target_name_exclusions(target_name))
    if not terms:
        return []
    index = _index_for(Path(raw_data_dir), target_name)
    results = []
    for _, hits, i in index.rank(terms)[:top_k]:
        p = index.passages[i]
        results.append({
            "text": p["text"],
            "metadata": {
                "source_id": p["source_id"],
                "passage_id": p["passage_id"],
                "line_start": p["line_start"],
                "line_end": p["line_end"],
                "speaker": "TARGET_PRIMARY",
                "attribution_basis": p["attribution_basis"],
            },
            "similarity_score": round(min(0.85, 0.45 + 0.10 * hits), 3),
        })
    return results


def _same_place(a: str, b: str) -> bool:
    """True when one passage contains the other, or most of it (an index built by an older version cuts differently)."""
    short, long_ = sorted((" ".join(a.split()), " ".join(b.split())), key=len)
    return short in long_ or (len(short) > 200 and short[60:200] in long_)


def _query_in_corpus_language(raw_data_dir: Path, query: str, target_name: str) -> Optional[str]:
    """The query in the language of the person's texts, when the two differ and a provider can translate it."""
    from who.utils.translation import corpus_language, message_language, primary_texts, translate

    if settings.active_provider == "offline":
        return None
    language = corpus_language(primary_texts(raw_data_dir, target_name))
    if not language or language == message_language(query, target_name):
        return None
    return translate(query, language)


def search_corpus(
    vector_store: Any,
    raw_data_dir: Path,
    query: str,
    target_name: str,
    top_k: int = 8,
    min_similarity: float = 0.35,
    translate_query: bool = True,
) -> List[Dict[str, Any]]:
    """
    The passages closest to the query, by meaning (vector index) and by words together, best first.

    The index may hold only a part of a long document; the word search always reads all of it. A passage that is
    high in either ranking is near the top, and one that is high in both comes first.
    """
    from who.vault.vector_embedder import HASH_MODEL

    by_meaning = [
        m
        for m in vector_store.search_similar(query, top_k=_CANDIDATES)
        if m.get("text")
        and (m.get("metadata") or {}).get("speaker", "TARGET_PRIMARY") == "TARGET_PRIMARY"
        and float(m.get("similarity_score", 0.0)) >= min_similarity
    ]
    by_words = search_words(raw_data_dir, query, target_name, top_k=_CANDIDATES)
    rankings = [(by_words, 1.0)]
    translated = _query_in_corpus_language(Path(raw_data_dir), query, target_name) if translate_query else None
    if translated:
        rankings.append((search_words(raw_data_dir, translated, target_name, top_k=_CANDIDATES), 1.0))
    # The offline index compares letters, not meaning: it only breaks ties.
    offline_index = str(getattr(vector_store, "index_meta", {}).get("embedding_model") or HASH_MODEL) == HASH_MODEL
    rankings.append((by_meaning, 0.2 if offline_index else 1.0))

    merged: List[Dict[str, Any]] = []
    points: List[float] = []
    for ranking, weight in rankings:
        for place, item in enumerate(ranking, start=1):
            value = weight / (_RRF_K + place)
            same = next((i for i, m in enumerate(merged) if _same_place(m["text"], item["text"])), None)
            if same is None:
                merged.append(item)
                points.append(value)
            else:
                points[same] += value
                if float(item["similarity_score"]) > float(merged[same]["similarity_score"]):
                    merged[same] = {**merged[same], "similarity_score": item["similarity_score"]}
    order = sorted(range(len(merged)), key=lambda i: -points[i])
    return [merged[i] for i in order[:top_k]]


def closest_excerpt(passage: str, answer: str, limit: int = 320) -> str:
    """The run of sentences in the passage, up to about `limit` characters, that shares the most words with the answer."""
    sentences = [s for line in passage.split("\n") for s in _SENTENCE_BREAK_RE.split(line) if s.strip()]
    if len(passage) <= limit or len(sentences) < 2:
        return passage if len(passage) <= limit else passage[: passage.rfind(" ", 0, limit)].rstrip(" ,;:") + "…"
    vocabulary = set(_search_words(passage))
    wanted = set().union(*(_matching_words(t, vocabulary) for t in search_terms(answer)), set())
    best, best_score = (0, 1), -1.0
    for start in range(len(sentences)):
        size, words = 0, set()
        for end in range(start, len(sentences)):
            size += len(sentences[end]) + 1
            if size > limit and end > start:
                break
            words |= wanted & set(_search_words(sentences[end]))
            score = len(words) - size / 10_000  # as short as possible
            if score > best_score:
                best, best_score = (start, end + 1), score
    text = " ".join(sentences[best[0]: best[1]])
    return f"{'… ' if best[0] else ''}{text}{' …' if best[1] < len(sentences) else ''}"
