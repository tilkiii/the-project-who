"""
Explainability engine for who??.
Traces claims back to primary quotes, knowledge graph paths and BERTopic themes, and counts the evidence.
Strictly neutralizes deterministic psychological assertions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from who.engine.claim_verifier import (
    claim_language,
    compare,
    decompose,
    extract_stances,
    foreign_subject,
    is_stance_word,
    missing_predicate,
    passage_sentences,
    same_word,
    split_actions,
    statement_language,
    use_corpus_words,
)
from who.engine.meaning_check import ProviderFailures, conflict_is_real, judge_claim
from who.engine.stance import analyze_stance, stem
from who.engine.statement_match import match_statement
from who.utils.logger import get_logger
from who.utils.provenance import extract_target_primary_passages
from who.utils.text_cleaner import search_raw_corpus_paragraphs, search_terms
from who.utils.translation import (
    corpus_language,
    is_mixed_corpus,
    primary_texts,
    translate,
    translation_alternatives,
    without_name,
)
from who.vault.graph_store import GraphStore
from who.vault.passage_search import search_corpus
from who.vault.vector_embedder import HASH_MODEL, VectorEmbedder, active_embedding_model, embeddings_leave_this_computer

logger = get_logger("who.engine.explainability")


_NEIGHBOUR_CHARS = 400  # how much of the text before and after a passage goes with it
_DOCUMENT_CHARS = 4000  # a document up to this length goes with its passage as a whole
_WORDS_ONLY = "\0words only"


def _same_stance(claim: str, sentence: str, ignore_terms: List[str]) -> bool:
    """True when the claim takes a stance ("requires audits") and the sentence takes the same one."""
    wanted = extract_stances(claim, ignore_terms)
    return bool(wanted) and any(
        s.polarity == wanted[0].polarity and any(same_word(a, b) for a in wanted[0].target for b in s.target)
        for s in extract_stances(sentence, ignore_terms)
    )


def _counted(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Passages for and against across several checks of one claim: a passage counts once."""
    if not all("aligned_quote_indices" in r for r in results):
        return {
            "aligned_quotes_count": max(r["aligned_quotes_count"] for r in results),
            "contradicting_quotes_count": max(r["contradicting_quotes_count"] for r in results),
        }
    aligned = sorted({i for r in results for i in r["aligned_quote_indices"]})
    against = sorted({i for r in results for i in r["contradicting_quote_indices"]})
    return {
        "aligned_quotes_count": len(aligned),
        "contradicting_quotes_count": len(against),
        "aligned_quote_indices": aligned,
        "contradicting_quote_indices": against,
    }


# Results of the word check that the meaning check may change. It never turns a contradiction into support.
_UNDECIDED = ("UNSUPPORTED", "TOPICAL_OVERLAP_ONLY", "PARTIALLY_SUPPORTED", "CONTRADICTED_BY_CORPUS")


class ExplainabilityEngine:
    """Verifies and traces claims against multi-layer evidence stores with probabilistic calibration."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.vector_store = VectorEmbedder(target_name, chroma_dir=self.dirs.chroma_dir)
        self.graph_store = GraphStore(target_name, vault_dir=self.dirs.vault_dir)

    def explain_claim(self, claim: str) -> Dict[str, Any]:
        """
        Audit a claim, neutralize deterministic language, trace primary quotes,
        locate graph paths, and count the evidence.
        """
        logger.info(f"Auditing and tracing claim for {self.target_name}: '{claim}'")

        # 1. Epistemic Terminology Replacement
        calibrated_claim = self.enforce_probabilistic_phrasing(claim)

        # The comparison is lexical, so a Turkish claim about an English corpus (or the reverse) is first
        # translated. Offline that is impossible, and the result says so instead of "unsupported".
        original_claim = claim
        translated_claim = None
        alternatives: Dict[str, List[str]] = {}
        own_texts = primary_texts(self.dirs.raw_data_dir, self.target_name)
        corpus_lang = corpus_language(own_texts)
        claim_lang = claim_language(without_name(claim, self.target_name))
        language_mismatch = bool(corpus_lang and claim_lang and corpus_lang != claim_lang)
        if language_mismatch:
            translated_claim = translate(claim, corpus_lang)
            if translated_claim:
                alternatives = translation_alternatives(claim, translated_claim, corpus_lang)
                claim = translated_claim

        # A subject who writes in both languages may have said it in the other one, so both wordings are checked.
        other_wording = None
        other_alternatives: Dict[str, List[str]] = {}
        if claim_lang and is_mixed_corpus(own_texts):
            other_lang = "en" if claim_lang == "tr" else "tr"
            other_wording = translate(claim, other_lang)
            if other_wording:
                translated_claim = other_wording
                other_alternatives = translation_alternatives(claim, other_wording, other_lang)

        # 2. Vector search for primary quote verification (with raw_data lexical fallback excluding target name noise)
        #    A translated claim is also searched with the words that the corpus uses for the same thing.
        candidate_quotes: List[tuple] = []
        embedding_failed = False
        queries = [claim, use_corpus_words(claim, alternatives, own_texts, corpus_lang)[0]]
        if other_wording:
            queries += [other_wording, use_corpus_words(other_wording, other_alternatives, own_texts, other_lang)[0]]
        for query in dict.fromkeys(queries):
            matches = search_corpus(
                self.vector_store, self.dirs.raw_data_dir, query, self.target_name, top_k=8, min_similarity=0.40, translate_query=False
            )
            embedding_failed = embedding_failed or bool(getattr(self.vector_store, "last_query_embedding_failed", False))
            if self.dirs.raw_data_dir.exists():
                # A short sentence can rank low among long passages, so every passage with all the words of the claim is added.
                matches = matches + search_raw_corpus_paragraphs(
                    self.dirs.raw_data_dir, query, top_k=5, target_name=self.target_name, all_terms=True
                )
            for m in matches:
                quote = (m.get("text", ""), m.get("metadata", {}).get("source_id", "corpus"))
                if m.get("similarity_score", 0.0) >= 0.40 and quote not in candidate_quotes:
                    candidate_quotes.append(quote)

        # 3. Knowledge Graph Path Tracing
        graph_trace_paths = self._find_graph_paths(claim)

        # 4. Check BERTopic themes
        bertopic_themes = self._find_matching_topics(claim)

        # 5. Check Cognitive Dissonance Tensions (Capability #2)
        dissonance_info = self._check_cognitive_dissonance(claim)

        # 6. Stance-aware alignment: only quotes that are lexically about the claim count as evidence.
        #    Vector similarity alone (dense embeddings rank *something* first for any query) is not evidence.
        quotes = [q for q, _ in candidate_quotes]
        alignment = self._assess_claims(claim, quotes, dissonance_info, alternatives)
        if other_wording:
            other = self._assess_claims(other_wording, quotes, dissonance_info, other_alternatives)
            alignment = self._combine_wordings(alignment, other)

        # 7. Words alone do not settle it: compare the meaning, with a verbatim quote as proof. Support by
        #    words is checked too: "may cancel without explaining" shares every word with "requires an explanation".
        meaning = None
        meaning_asked = False
        failures_before = ProviderFailures.count
        if alignment["status"] in _UNDECIDED + ("SUPPORTED", "CONTESTED") and not dissonance_info.get("has_dissonance_tension"):
            if quotes and self._passages_may_be_sent():
                name_parts = re.findall(r"[^\W_]+", (self.target_name or "").replace("İ", "i").lower())
                meaning_asked = True
                meaning = judge_claim(original_claim, quotes, name_parts, self.target_name or "", self._surroundings(candidate_quotes))
        if meaning_asked and meaning is None and alignment["status"] == "SUPPORTED":
            # Asked, but no confirmed answer: the call failed, the quote was not verbatim or the two answers differ.
            # Matching words alone are then not enough for full support.
            alignment = {
                **alignment,
                "status": "PARTIALLY_SUPPORTED",
                "claims": [{"claim": original_claim, "status": "PARTIALLY_SUPPORTED"}],
            }
        if meaning and meaning["verdict"] == "none":
            if alignment["status"] == "CONTRADICTED_BY_CORPUS":
                # The words looked like a conflict, but nothing the subject wrote says the opposite.
                alignment = {
                    **alignment,
                    "status": "TOPICAL_OVERLAP_ONLY",
                    "contradicting_quotes_count": 0,
                    "contradicting_quote_indices": [],
                    "claims": [{"claim": original_claim, "status": "TOPICAL_OVERLAP_ONLY"}],
                }
            elif alignment["status"] == "SUPPORTED":
                # The words match, but the provider finds no passage that says it ("has a captain's diploma" next
                # to "I look at diplomas last when I hire captains"). Words alone then show only a part.
                alignment = {
                    **alignment,
                    "status": "PARTIALLY_SUPPORTED",
                    "claims": [{"claim": original_claim, "status": "PARTIALLY_SUPPORTED"}],
                }
            else:
                meaning = None
        elif meaning:
            supports = meaning["verdict"] == "supports"
            decided = meaning.get("indices", [meaning["index"]])
            counted = decided
            word_against = alignment.get("contradicting_quote_indices") or sorted({i for i, _ in alignment.get("contradicting_sentences", [])})
            if supports and alignment["status"] in ("CONTRADICTED_BY_CORPUS", "CONTESTED") and conflict_is_real(
                original_claim, [(s, quotes[i]) for i, s in alignment.get("contradicting_sentences", [])], self.target_name or ""
            ):
                status = "CONTESTED"  # one passage for the claim and one against it
                counted = list(dict.fromkeys([*decided, *word_against]))
                counts = (len(decided), len(counted) - len(decided))
            elif not supports and alignment["status"] in ("SUPPORTED", "CONTESTED"):
                status = "CONTESTED"
                word_for = [i for i in alignment.get("aligned_quote_indices", []) if i not in decided]
                counted = list(dict.fromkeys([*word_for, *decided]))
                counts = (len(word_for), len(decided))
            elif supports:
                status = "PARTIALLY_SUPPORTED" if meaning["details"] else "SUPPORTED"
                counts = (len(decided), 0)
            else:
                status = "CONTRADICTED_BY_CORPUS"
                counts = (0, len(decided))
            alignment = {
                **alignment,
                "status": status,
                "unverified_details": meaning["details"] if status == "PARTIALLY_SUPPORTED" else [],
                "aligned_quotes_count": counts[0],
                "contradicting_quotes_count": counts[1],
                "relevant_quote_indices": decided,
                "counted_quote_indices": counted,
                "claims": [{"claim": original_claim, "status": status}],
            }
        if language_mismatch and not translated_claim and alignment["status"] in ("UNSUPPORTED", "TOPICAL_OVERLAP_ONLY"):
            alignment = {**alignment, "status": "LANGUAGE_MISMATCH", "relevant_quote_indices": []}
        status = alignment["status"]
        relevant_idx = set(alignment.get("relevant_quote_indices", []))
        supporting_quotes = [q for i, (q, _) in enumerate(candidate_quotes) if i in relevant_idx]
        sources: List[str] = []
        for i, (_, src) in enumerate(candidate_quotes):
            if i in relevant_idx and src not in sources:
                sources.append(src)
        if status in ("UNSUPPORTED", "CONTESTED", "LANGUAGE_MISMATCH") and not supporting_quotes:
            # Graph/topic hits without any on-topic primary quote are not evidence for the claim.
            graph_trace_paths = graph_trace_paths if dissonance_info.get("has_dissonance_tension") else []
            bertopic_themes = []

        evidence_check = "meaning" if meaning else "words" if ProviderFailures.count == failures_before else "words (meaning check failed)"
        counted_idx = set(alignment.get("counted_quote_indices", relevant_idx))
        evidence = {
            "supporting": int(alignment["aligned_quotes_count"]),
            "contradicting": int(alignment["contradicting_quotes_count"]),
            "sources": len({src for i, (_, src) in enumerate(candidate_quotes) if i in counted_idx}),
            "checked_by": evidence_check,
        }
        req_phrase = self._plain_statement(status, calibrated_claim, evidence, alignment.get("unverified_details", []))

        # Build explainability payload
        explanation = {
            "target_name": self.target_name,
            "original_claim": original_claim,
            "translated_claim": translated_claim,
            "translation_word_choices": alignment.get("word_choices", {}),
            "atomic_claims": alignment.get("claims", []),
            # "words (meaning check failed)": the provider was asked but did not answer (quota, network), so the
            # result is only what the words show. Repeat later for the meaning check.
            # "words (embedding failed)": the provider could not embed the claim, so passages were found by words.
            "passage_search": (
                "words (embedding failed)" if embedding_failed else "words" if active_embedding_model() == HASH_MODEL else "semantic"
            ),
            "evidence_check": evidence_check,
            "deciding_quote": meaning.get("quote") if meaning else None,
            "calibrated_probabilistic_statement": calibrated_claim,
            "evidence": evidence,
            "evidence_alignment_status": status,
            "aligned_quotes_count": alignment["aligned_quotes_count"],
            "contradicting_quotes_count": alignment["contradicting_quotes_count"],
            "unverified_details": alignment.get("unverified_details", []),
            "primary_quotes": supporting_quotes[:3],
            "evidence_sources": sources,
            "graph_trace_paths": graph_trace_paths,
            "associated_bertopic_themes": bertopic_themes,
            "cognitive_dissonance_analysis": dissonance_info,
            "required_phrasing": req_phrase,
        }

        return explanation

    @staticmethod
    def _plain_statement(status: str, claim: str, evidence: Dict[str, Any], details: List[str]) -> str:
        """One sentence that says what the texts show, with no percentage."""
        n_for, n_against = evidence["supporting"], evidence["contradicting"]
        passages = lambda n: f"{n} passage{'s' if n != 1 else ''}"  # noqa: E731
        if status == "SUPPORTED":
            return f"The person's texts support this claim ({passages(n_for)}): {claim}."
        if status == "PARTIALLY_SUPPORTED" and details:
            return f"The person's texts support part of this claim, but no passage mentions: {', '.join(details)}."
        if status == "PARTIALLY_SUPPORTED":
            return "The person's texts use the words of this claim, but the meaning check did not confirm that they say it."
        if status == "CONTRADICTED_BY_CORPUS":
            return f"The person's texts say the opposite ({passages(n_against)}): {claim}."
        if status == "CONTESTED":
            return f"The person's texts point both ways: {n_for} for, {n_against} against."
        if status == "TOPICAL_OVERLAP_ONLY":
            return "The person's texts touch this topic but take no clear position on the claim."
        if status == "LANGUAGE_MISMATCH":
            return (
                f"Not checked: {claim} is in another language than the texts, and offline mode cannot translate it. "
                "Restate the claim in the language of the texts or configure an AI provider."
            )
        return f"The person's texts say nothing that supports this claim: {claim}."

    def _surroundings(self, candidates: List[tuple]) -> List[str]:
        """
        Each passage with the subject's own text around it: all of a short document such as a letter, else the text
        just before and after it and the first and last line. "I miss you both" says to whom only together with
        "Dear Ruth and Sam" at the top and "Your loving aunt" at the end.
        """
        documents: Dict[str, List[str]] = {}
        result: List[str] = []
        for quote, source in candidates:
            if source not in documents:
                path = self.dirs.raw_data_dir / Path(str(source)).name
                content = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
                own = extract_target_primary_passages(content, target_name=self.target_name, source_id=path.name)
                documents[source] = [str(p.get("text") or "") for p in own]
            passages = documents[source]
            # A signature or a heading ("Ruth") may also stand inside another passage, so short ones must match exactly.
            inside = [i for i, p in enumerate(passages) if p == quote or quote in p or (len(p) > 30 and p in quote)]
            if not inside:
                result.append(quote)
                continue
            if sum(map(len, passages)) <= _DOCUMENT_CHARS:
                result.append("\n".join(passages))
                continue
            before = passages[max(0, inside[0] - 1) : inside[0]]
            after = passages[inside[-1] + 1 : inside[-1] + 2]
            opening = passages[:1] if inside[0] > 1 else []
            closing = passages[-1:] if inside[-1] < len(passages) - 2 else []
            before = [text[-_NEIGHBOUR_CHARS:] for text in before]
            parts = [*(o[:_NEIGHBOUR_CHARS] for o in opening), *before, quote, *(a[:_NEIGHBOUR_CHARS] for a in [*after, *closing])]
            result.append("\n".join(parts))
        return result

    def _passages_may_be_sent(self) -> bool:
        """
        True when the meaning check tells the provider nothing new.

        The search index was built with the provider's own model, so it has already received these passages,
        or the provider runs on this computer.
        """
        built_with = str(self.vector_store.index_meta.get("embedding_model") or "")
        if built_with and built_with != HASH_MODEL and built_with == active_embedding_model():
            return True
        return active_embedding_model() != HASH_MODEL and not embeddings_leave_this_computer()

    @staticmethod
    def _combine_wordings(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        """Combine the results of one claim in two languages. Evidence for and against makes it contested."""
        positive = ("SUPPORTED", "PARTIALLY_SUPPORTED")
        statuses = {a["status"], b["status"]}
        if "CONTESTED" in statuses or ("CONTRADICTED_BY_CORPUS" in statuses and statuses & set(positive)):
            status = "CONTESTED"
        else:
            order = ("CONTRADICTED_BY_CORPUS", *positive, "TOPICAL_OVERLAP_ONLY", "UNSUPPORTED")
            status = next(s for s in order if s in statuses)
        best = a if a["status"] == status else b
        return {
            **best,
            "status": status,
            # A passage found by both wordings is one passage.
            **_counted([a, b]),
            "relevant_quote_indices": sorted({*a["relevant_quote_indices"], *b["relevant_quote_indices"]}),
            "contradicting_sentences": list(
                dict.fromkeys([*a.get("contradicting_sentences", []), *b.get("contradicting_sentences", [])])
            ),
            "word_choices": {**a.get("word_choices", {}), **b.get("word_choices", {})},
        }

    @staticmethod
    def _detect_stance_polarity(text: str) -> int:
        """Estimate stance polarity (+1 affirmative, -1 oppositional/negated, 0 neutral)."""
        tokens = set(re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ']{2,}\b", (text or "").lower()))
        affirmative = {
            "support", "supports", "advocate", "advocates", "accept", "accepts", "embrace", "embraces",
            "approve", "approves", "agree", "agrees", "favor", "favors", "endorse", "endorses",
            "destekle", "destekliyor", "destekler", "savun", "savunur", "kabul", "onayla", "benimser",
        }
        oppositional = {
            "never", "reject", "rejects", "oppose", "opposes", "against", "refuse", "refuses",
            "avoid", "avoids", "not", "no", "forbid", "ban", "critique", "critiques", "condemn",
            "asla", "reddet", "reddeder", "reddediyor", "karşı", "değil", "olmaz", "istemez", "kaçınır",
        }
        pos_hits = len(tokens & affirmative)
        neg_hits = len(tokens & oppositional)
        if neg_hits > pos_hits:
            return -1
        if pos_hits > neg_hits:
            return 1
        return 0

    _RESTRICTIVE_QUALIFIERS = {
        "only", "solely", "exclusively", "just", "always", "every", "each", "never", "except", "unless",
        "daily", "weekly", "monthly", "yearly", "sadece", "yalnızca", "yalnizca", "yalnız", "yalniz", "her",
        "hep", "daima", "asla", "hiçbir", "hicbir", "dışında", "disinda", "hariç", "haric", "ancak",
    }

    @classmethod
    def _unverified_claim_details(
        cls, claim: str, evidence_content: set, ignore_terms: List[str], language: Optional[str] = None
    ) -> List[str]:
        """Return claim qualifiers/specifics that the aligned evidence does not mention."""
        tokens = re.findall(r"[^\W_]+", claim or "")
        details: List[str] = []
        # The predicate comes first in an English claim and last in a Turkish one; every other content word
        # must be evidenced, including the last one ("rejects the unilateral ceasefire"). Without a known
        # language no position is skipped.
        lang = claim_language(claim) or language
        first = 1 if lang == "en" else 0
        last = len(tokens) - 1 if lang == "tr" else len(tokens)
        for pos, tok in enumerate(tokens):
            low = tok.replace("İ", "i").replace("I", "ı").lower() if tok[:1] in "İI" else tok.lower()
            if low in ignore_terms or (len(tok) == 1 and not tok.isdigit()):
                continue
            is_qualifier = low in cls._RESTRICTIVE_QUALIFIERS
            is_number = tok.isdigit()
            is_proper = pos > 0 and tok[:1].isupper()
            is_inner_content = first <= pos < last and not is_stance_word(tokens, pos) and bool(analyze_stance(tok).content)
            if not (is_qualifier or is_number or is_proper or is_inner_content):
                continue
            tok_content = set(analyze_stance(tok).content) or {low}
            if is_qualifier or not any(same_word(t, e) for t in tok_content for e in evidence_content):
                if is_qualifier and low in evidence_content:
                    continue
                details.append(tok)
        return details

    def _missing_from_sentence(
        self,
        claim: str,
        sentence: str,
        alternatives: Dict[str, List[str]],
        lang: Optional[str],
        target_words: List[str],
        name_parts: List[str],
    ) -> List[str]:
        """The parts of the claim (subject, details, verb) that this one sentence does not mention."""
        claim, _ = use_corpus_words(claim, alternatives, [sentence], lang)
        if match_statement(claim, sentence, statement_language(claim, sentence), name_parts) == "aligned":
            return []
        content = set(analyze_stance(sentence, ignore_terms=target_words).content)
        # "Sells cars" has no word that tells its language; the sentence then does.
        details = self._unverified_claim_details(claim, content, name_parts, claim_language(sentence))
        # "Partners require audits" is about someone else; "I require audits" does not show it.
        other = foreign_subject(claim, name_parts) - content
        details = sorted(other - {stem(d.lower()) for d in details}) + details
        verb = missing_predicate(claim, [sentence], lang, name_parts)
        if verb and verb not in details:
            details.append(verb)
        if not details and not _same_stance(claim, sentence, name_parts):
            # The words are all there, but not as a statement of the claim ("my brother plays the piano").
            return [_WORDS_ONLY]
        return details

    def _assess_claims(
        self,
        claim: str,
        supporting_quotes: List[str],
        dissonance_info: Dict[str, Any],
        alternatives: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """Assess every atomic claim on its own and combine the results."""
        parts = decompose(claim)
        if len(parts) <= 1:
            result = self._assess_evidence_alignment(claim, supporting_quotes, dissonance_info, alternatives)
            result["claims"] = [{"claim": claim, "status": result["status"]}]
            return result

        results = [self._assess_evidence_alignment(p, supporting_quotes, dissonance_info, alternatives) for p in parts]
        statuses = [r["status"] for r in results]
        details: List[str] = []
        for part, r in zip(parts, results):
            details.extend(r.get("unverified_details", []))
            if r["status"] in ("UNSUPPORTED", "TOPICAL_OVERLAP_ONLY"):
                details.append(part)
        if "CONTRADICTED_BY_CORPUS" in statuses:
            status = "CONTRADICTED_BY_CORPUS"
        elif "CONTESTED" in statuses:
            status = "CONTESTED"
        elif all(s == "SUPPORTED" for s in statuses):
            status = "SUPPORTED"
        elif any(s in ("SUPPORTED", "PARTIALLY_SUPPORTED") for s in statuses):
            status = "PARTIALLY_SUPPORTED"
        elif "TOPICAL_OVERLAP_ONLY" in statuses:
            status = "TOPICAL_OVERLAP_ONLY"
        else:
            status = "UNSUPPORTED"
        return {
            "status": status,
            "unverified_details": details if status == "PARTIALLY_SUPPORTED" else [],
            **_counted(results),
            "relevant_quote_indices": sorted({i for r in results for i in r["relevant_quote_indices"]}),
            "contradicting_sentences": list(dict.fromkeys(x for r in results for x in r.get("contradicting_sentences", []))),
            "claims": [{"claim": p, "status": s} for p, s in zip(parts, statuses)],
            "word_choices": {k: v for r in results for k, v in r.get("word_choices", {}).items()},
        }

    def _assess_evidence_alignment(
        self,
        claim: str,
        supporting_quotes: List[str],
        dissonance_info: Dict[str, Any],
        alternatives: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """Distinguish directional support from corpus contradiction and pure topical overlap."""
        if not supporting_quotes:
            return {
                "status": "CONTESTED" if dissonance_info.get("has_dissonance_tension") else "UNSUPPORTED",
                "aligned_quotes_count": 0,
                "contradicting_quotes_count": 0,
                "aligned_quote_indices": [],
                "contradicting_quote_indices": [],
                "relevant_quote_indices": [],
            }

        target_words = re.findall(r"[^\W_]{3,}", (self.target_name or "").replace("İ", "i").lower())
        claim_prof = analyze_stance(claim, ignore_terms=target_words)
        if not claim_prof.content and not search_terms(claim, target_words):  # "eats ham" has short words only
            return {
                "status": "UNSUPPORTED",
                "aligned_quotes_count": 0,
                "contradicting_quotes_count": 0,
                "aligned_quote_indices": [],
                "contradicting_quote_indices": [],
                "relevant_quote_indices": [],
            }

        aligned = 0
        contradicting = 0
        topical = 0
        relevant_idx: List[int] = []
        aligned_idx: List[int] = []
        contradicting_idx: List[int] = []
        aligned_sentences: List[str] = []
        contradicting_sentences: List[tuple] = []
        word_choices: Dict[str, str] = {}
        lang = claim_language(claim)
        for idx, q in enumerate(supporting_quotes):
            verdict = None
            for sent in passage_sentences(q):
                # Every sentence is compared in its own words, so that a statement for and one against the
                # claim are both found when they use different synonyms.
                worded, used = use_corpus_words(claim, alternatives or {}, [sent], lang)
                relation = compare(worded, sent, ignore_terms=target_words)
                if relation == "unrelated":
                    continue
                if relation != "topical":
                    word_choices.update(used)
                if relation == "contradicting":
                    verdict = "contradicting"
                    contradicting_sentences.append((idx, sent))
                    break
                if relation == "aligned":
                    verdict = "aligned"
                    aligned_sentences.append(sent)
                elif verdict is None:
                    verdict = "topical"
            if verdict is None:
                continue
            relevant_idx.append(idx)
            if verdict == "contradicting":
                contradicting += 1
                contradicting_idx.append(idx)
            elif verdict == "aligned":
                aligned += 1
                aligned_idx.append(idx)
            else:
                topical += 1

        if not relevant_idx:
            status = "CONTESTED" if dissonance_info.get("has_dissonance_tension") else "UNSUPPORTED"
        elif contradicting > aligned:
            status = "CONTRADICTED_BY_CORPUS"
        elif dissonance_info.get("has_dissonance_tension") or (contradicting > 0 and aligned > 0):
            status = "CONTESTED"
        elif aligned > 0:
            status = "SUPPORTED"
        else:
            status = "TOPICAL_OVERLAP_ONLY"

        # Atomic detail check: qualifiers (only/every/never, days, places, numbers, proper names)
        # that the aligned passages never mention are not evidenced, so the claim is only partly supported.
        # Every part of the name is ignored here, however short ("X" in "Target X", "Al" in "Al Gore").
        name_parts = re.findall(r"[^\W_]+", (self.target_name or "").replace("İ", "i").lower())
        unverified_details: List[str] = []
        if status == "SUPPORTED":
            # One sentence must say all of it: "I wash cars" and "I sell clocks" together do not show "Sells cars".
            def missing(part: str) -> List[str]:
                found = [self._missing_from_sentence(part, s, alternatives or {}, lang, target_words, name_parts) for s in aligned_sentences]
                return min(found, key=len)

            unverified_details = missing(claim)
            if unverified_details:
                # "Repairs clocks and teaches children" may be shown by two sentences, one for each part.
                unverified_details = list(dict.fromkeys(d for part in split_actions(claim, name_parts) for d in missing(part)))
        if unverified_details:
            status = "PARTIALLY_SUPPORTED"
            unverified_details = [d for d in unverified_details if d != _WORDS_ONLY]

        return {
            "status": status,
            "unverified_details": unverified_details,
            "aligned_quotes_count": aligned,
            "contradicting_quotes_count": contradicting,
            "aligned_quote_indices": aligned_idx,
            "contradicting_quote_indices": contradicting_idx,
            "relevant_quote_indices": relevant_idx,
            "contradicting_sentences": contradicting_sentences,
            "word_choices": word_choices,
        }

    def _check_cognitive_dissonance(self, claim: str) -> Dict[str, Any]:
        """Verify whether the audited claim intersects with known cognitive dissonance / contradiction clusters."""
        claim_lower = claim.lower()
        contradiction_edges = []
        matching_clusters = []

        # Check in graph edges
        for rel in self.graph_store.get_all_relationships():
            if rel.get("relation") == "CONTRADICTS":
                src = rel.get("source", "").lower()
                tgt = rel.get("target", "").lower()
                if src in claim_lower or tgt in claim_lower:
                    contradiction_edges.append(rel)

        # Check in graph_metrics.json
        metrics_file = self.dirs.vault_dir / "graph_metrics.json"
        if metrics_file.exists():
            try:
                with open(metrics_file, "r", encoding="utf-8") as f:
                    gm = json.load(f)
                    for cluster in gm.get("cognitive_dissonance", {}).get("dissonance_clusters", []):
                        if any(c.lower() in claim_lower for c in cluster.get("concepts", [])):
                            matching_clusters.append(cluster)
            except Exception:
                pass

        has_tension = bool(contradiction_edges or matching_clusters)
        statement = ""
        if has_tension:
            first_c = matching_clusters[0] if matching_clusters else {}
            statement = (
                f"Cognitive Dissonance Alert: Claim intersects with the subject's conflicting belief cluster "
                f"[{', '.join(first_c.get('concepts', ['conflicting concepts'])[:2])}] "
                f"(Tension source: {first_c.get('primary_conflict', 'Ideological/Institutional Tension')})."
            )

        return {
            "has_dissonance_tension": has_tension,
            "matching_contradictions": contradiction_edges[:2],
            "matching_clusters": matching_clusters[:2],
            "probabilistic_warning": statement,
        }

    def enforce_probabilistic_phrasing(self, text: str) -> str:
        """Replace forbidden deterministic claims with scientific, probabilistic phrasing."""
        replacements = [
            (r"(?i)determine\s+exactly\s+how\s+the\s+target\s+thinks", "infer likely reasoning patterns from observed evidence"),
            (r"(?i)exact\s+psychological\s+mapping", "evidence-based behavioral modeling"),
            (r"(?i)predict\s+future\s+behavior", "simulate plausible reactions under explicit assumptions"),
            (r"(?i)definitely\s+will", "is plausibly inclined to"),
            (r"(?i)always\s+rejects", "has frequently critiqued"),
            (r"(?i)proves\s+that", "suggests plausible alignment with"),
        ]
        calibrated = text
        for pat, repl in replacements:
            calibrated = re.sub(pat, repl, calibrated)
        return calibrated

    def _find_graph_paths(self, claim: str) -> List[List[str]]:
        """Search the graph for concept entities mentioned in claim (excluding target self-matches) and trace connections."""
        paths = []
        target_toks = set(re.findall(r"[^\W_]{3,}", self.target_name.replace("İ", "i").lower()))
        words = [
            w for w in re.findall(r"[^\W_]{4,}", claim.replace("İ", "i").lower())
            if w not in target_toks and not any(w.startswith(t) and len(t) >= 3 for t in target_toks)
        ]
        if not words:
            return []
        nodes = self.graph_store.get_all_nodes()
        matching_nodes = []

        for n in nodes:
            n_name = n.get("name", "")
            if n_name == self.target_name:
                continue
            if any(w in n_name.lower() for w in words):
                matching_nodes.append(n_name)

        g = self.graph_store.nx_graph
        undir = g.to_undirected()
        for target_node in matching_nodes[:3]:
            if target_node in g:
                if self.target_name in g and target_node != self.target_name:
                    import networkx as nx
                    try:
                        p = nx.shortest_path(undir, source=self.target_name, target=target_node)
                        if len(p) >= 2:
                            paths.append(p)
                    except Exception:
                        # Never fabricate a direct path across disconnected components
                        continue
                else:
                    neighbors = list(undir.neighbors(target_node))
                    if neighbors:
                        paths.append([target_node, neighbors[0]])

        return paths

    def _find_matching_topics(self, claim: str) -> List[str]:
        """Match claim against discovered BERTopic themes."""
        topics_file = self.dirs.learned_skills_dir / "topics.json"
        if not topics_file.exists():
            return []
        try:
            with open(topics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            matching = []
            claim_lower = claim.lower()
            for t in data.get("topics", []):
                t_name = t.get("name", "")
                kws = t.get("keywords", [])
                if any(k.lower() in claim_lower for k in kws) or t_name.lower() in claim_lower:
                    matching.append(t_name)
            return matching
        except Exception:
            return []
