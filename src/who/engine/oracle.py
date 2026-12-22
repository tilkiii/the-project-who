"""
Oracle Q&A engine for who??.
Answers complex queries backed by Neo4j graph relationships, vector quotes, and probabilistic confidence.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from who.config import ProviderCallError, call_llm, settings
from who.engine.claim_verifier import decompose, passage_sentences, stance_contradiction, verify_text
from who.engine.meaning_check import check_answer
from who.engine.provider_gate import PROVIDER_FAILED, provider_failed, provider_missing
from who.utils.abstention import is_abstaining_answer
from who.utils.logger import get_logger
from who.utils.translation import message_language, search_across_languages
from who.vault.graph_store import GraphStore
from who.vault.vector_embedder import VectorEmbedder

logger = get_logger("who.engine.oracle")

_ORACLE_QUERY_STOPWORDS = {
    "what", "does", "think", "about", "target", "how", "why", "who", "when",
    "where", "which", "would", "could", "should", "their", "your",
    "nedir", "hakkında", "hakkinda", "nasıl", "nasil", "neden", "kim", "hangi",
}


class Oracle:
    """Evidence-backed analytical Q&A engine."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.vector_store = VectorEmbedder(target_name, chroma_dir=self.dirs.chroma_dir)
        self.graph_store = GraphStore(target_name, vault_dir=self.dirs.vault_dir)

    def ask(self, query: str) -> Dict[str, Any]:
        """Answer query about the target with strict pre-generation evidence gating and passage citations."""
        logger.info(f"Oracle processing query for {self.target_name}: '{query}'")

        MIN_RELEVANCE_SCORE = 0.35
        is_turkish = message_language(query, self.target_name) == "tr"

        # 1. Retrieve target-only vector chunks and lexical corpus fallback (lexical prioritized offline)
        raw_vector_results = self.vector_store.search_similar(query, top_k=6)
        vector_candidates = [
            v for v in raw_vector_results
            if v.get("text")
            and (v.get("metadata") or {}).get("speaker", "TARGET_PRIMARY") == "TARGET_PRIMARY"
            and float(v.get("similarity_score", 0.0)) >= MIN_RELEVANCE_SCORE
        ]

        lexical_candidates: List[Dict[str, Any]] = []
        if (settings.active_provider == "offline" or not vector_candidates) and self.dirs.raw_data_dir.exists():
            raw_fallback = search_across_languages(self.dirs.raw_data_dir, query, self.target_name, top_k=4)
            lexical_candidates = [
                v for v in raw_fallback
                if v.get("text") and float(v.get("similarity_score", 0.0)) >= MIN_RELEVANCE_SCORE
            ]

        ordered_pool = (
            lexical_candidates + vector_candidates
            if settings.active_provider == "offline"
            else vector_candidates + lexical_candidates
        )
        vector_results: List[Dict[str, Any]] = []
        seen_texts: set[str] = set()
        for item in ordered_pool:
            norm_t = " ".join(str(item.get("text") or "").split())
            if norm_t and norm_t not in seen_texts:
                seen_texts.add(norm_t)
                vector_results.append(item)
            if len(vector_results) >= 4:
                break

        quotes = [v["text"] for v in vector_results]
        sources = list(dict.fromkeys((v.get("metadata") or {}).get("source_id", "corpus") for v in vector_results))
        passage_citations: List[Dict[str, Any]] = []
        for idx, v in enumerate(vector_results[:3], start=1):
            meta = v.get("metadata") or {}
            src_id = meta.get("source_id", "corpus")
            passage_citations.append({
                "ref": f"P{idx}",
                "passage_id": meta.get("passage_id") or f"{src_id}#chunk",
                "source_id": src_id,
                "speaker": meta.get("speaker", "TARGET_PRIMARY"),
                "line_start": meta.get("line_start"),
                "line_end": meta.get("line_end"),
                "attribution_basis": meta.get("attribution_basis", "corpus_chunk"),
                "quote": v["text"],
            })

        # 2. Retrieve graph relationships matching meaningful non-stopword, non-target-name query terms
        target_name_toks = set(re.findall(r"[^\W_]{3,}", self.target_name.replace("İ", "i").lower()))
        query_terms = [
            t for t in re.findall(r"[^\W_]{3,}", query.replace("İ", "i").lower())
            if t not in _ORACLE_QUERY_STOPWORDS
            and t not in target_name_toks
            and not any(t.startswith(tn) and len(tn) >= 3 for tn in target_name_toks)
        ]
        target_low = self.target_name.strip().lower()
        target_name_parts = set(re.findall(r"[^\W_]+", self.target_name.replace("İ", "i").lower()))
        graph_rels: List[str] = []
        has_contradiction = False
        if query_terms:
            for rel in self.graph_store.get_all_relationships():
                src_raw = str(rel.get("source", "")).strip()
                tgt_raw = str(rel.get("target", "")).strip()
                src_low = src_raw.lower()
                tgt_low = tgt_raw.lower()
                # Check non-self endpoint labels so target-name source doesn't match unrelated edges
                endpoints = [ep for ep in (src_low, tgt_low) if ep and ep != target_low]
                if any(term in ep for ep in endpoints for term in query_terms):
                    graph_rels.append(f"{src_raw} -[{rel.get('relation')}]-> {tgt_raw}")
                    if str(rel.get("relation", "")).upper() == "CONTRADICTS":
                        has_contradiction = True

        # Pre-generation Evidence Gate: never invoke LLM or return ungrounded assertions when no evidence matches
        if not quotes and not graph_rels:
            return {
                "target_name": self.target_name,
                "query": query,
                "answer": (
                    f"'{self.target_name}' için bu soruyu yanıtlayacak doğrulanmış birincil kayıt veya bilgi grafiği kanıtı yok."
                    if is_turkish
                    else f"Insufficient verified primary corpus or knowledge-graph evidence for '{self.target_name}' "
                    "to answer this query."
                ),
                "confidence_score": 0.0,
                "evidence_status": "NO_RELEVANT_EVIDENCE",
                "provider_invoked": False,
                "relevance_threshold": MIN_RELEVANCE_SCORE,
                "primary_quotes": [],
                "passage_citations": [],
                "sources": [],
                "graph_paths": [],
            }

        base = {
            "target_name": self.target_name,
            "query": query,
            "confidence_score": 0.0,
            "relevance_threshold": MIN_RELEVANCE_SCORE,
            "primary_quotes": quotes[:3],
            "passage_citations": passage_citations,
            "sources": sources,
            "graph_paths": graph_rels,
        }
        if provider_missing():
            # Without a model there is no answer to write. The passages are the honest result.
            listed = "\n".join(f'[{pc["ref"]}] "{pc["quote"]}"' for pc in passage_citations)
            lead = (
                "Yapay zekâ sağlayıcısı kurulu olmadığı için yazılı bir cevap yok. Soruya en yakın pasajlar aşağıda; "
                "soruyu cevaplayıp cevaplamadıklarına kendiniz bakın."
                if is_turkish
                else "No AI provider is set up, so there is no written answer. These are the passages closest to the "
                "question; read them to see whether they answer it."
            )
            return {**base, "answer": f"{lead}\n\n{listed}".strip(), "evidence_status": "PASSAGES_ONLY", "provider_invoked": False}

        # 3. Read mindset summary if exists
        mindset_path = self.dirs.vault_dir / "mindset_summary.md"
        mindset_ctx = mindset_path.read_text(encoding="utf-8") if mindset_path.exists() else ""

        # 4. Formulate Prompt strictly bound to retrieved passage references
        context_block = "\n".join(
            f"- [{pc['ref']} | {pc['passage_id']}]: \"{pc['quote']}\""
            for pc in passage_citations
        ) or "- No direct quote available."
        graph_block = "\n".join(f"- Graph Edge: {r}" for r in graph_rels[:4]) or "- No direct graph link found."

        framing = (
            "'Gözlenen kanıtlara göre ... [P1]', 'Veriler ... ile uyumlu görünüyor [P2]'"
            if is_turkish
            else "'Based on observed evidence from [Sources]...', 'The data suggests a plausible alignment with...'"
        )
        system_prompt = (
            f"You are the Oracle OSINT Evidence Engine for target: {self.target_name}.\n"
            "STRICT SCIENTIFIC EPISTEMOLOGY:\n"
            "- Ground all statements in the cited passages ([P1], [P2]) or graph edges below.\n"
            "- Never make absolute or deterministic claims about hidden intentions.\n"
            f"- Frame your answer using: {framing}\n"
            "- Cite passage references ([P1], [P2]) for factual claims and do NOT invent numeric percentage confidence scores in prose.\n"
            "- If the passages do not answer the question, say exactly that in the first sentence and stop.\n"
            f"- Write the whole answer in {'Turkish' if is_turkish else 'English'}, the language of the QUESTION, "
            "even when the passages are in another language.\n"
        )

        user_prompt = (
            f"QUESTION: {query}\n\n"
            f"CORPUS QUOTES:\n{context_block}\n\n"
            f"KNOWLEDGE GRAPH PATHS:\n{graph_block}\n\n"
            f"MINDSET EXCERPT:\n{mindset_ctx[:600]}\n\n"
            "Synthesize an evidence-backed probabilistic answer referencing the passage IDs above."
        )

        try:
            raw_answer = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.2, fallback=False)
        except ProviderCallError as exc:
            return {**base, "answer": provider_failed(exc)["message"], "evidence_status": PROVIDER_FAILED, "provider_invoked": True}

        avg_sim = (
            sum(float(v.get("similarity_score", 0.0)) for v in vector_results) / len(vector_results)
            if vector_results
            else 0.45
        )
        confidence_score = min(
            0.92,
            (avg_sim * 0.60) + min(0.22, len(quotes) * 0.07) + min(0.15, len(graph_rels) * 0.05),
        )
        evidence_status = "CONTESTED_EVIDENCE" if has_contradiction else "EVIDENCE_MATCHED"

        # Post-generation citation gate: every [P#] the model cites must be one we supplied.
        valid_refs = {str(pc.get("ref", "")).strip("[]").upper() for pc in passage_citations}
        cited_refs = {m.upper() for m in re.findall(r"\[(P\d+)\]", raw_answer or "", flags=re.IGNORECASE)}
        invalid_refs = sorted(cited_refs - valid_refs)
        if invalid_refs:
            return {
                "target_name": self.target_name,
                "query": query,
                "answer": (
                    f"The generated answer cited passage references that were not retrieved "
                    f"({', '.join(invalid_refs)}), so it was rejected. No claim about '{self.target_name}' is made."
                ),
                "rejected_answer": raw_answer,
                "invalid_citations": invalid_refs,
                "confidence_score": 0.0,
                "evidence_status": "INVALID_CITATION",
                "provider_invoked": True,
                "relevance_threshold": MIN_RELEVANCE_SCORE,
                "primary_quotes": quotes[:3],
                "passage_citations": passage_citations,
                "sources": sources,
                "graph_paths": graph_rels,
            }
        if is_abstaining_answer(raw_answer):
            # "The records do not say" is honest, but it is not evidence for anything.
            evidence_status = "NO_DIRECT_ANSWER"
            confidence_score = min(confidence_score, 0.15)
        elif passage_citations and not cited_refs:
            # Retrieval found passages but the answer is not tied to any of them.
            evidence_status = "UNCITED_ANSWER"
            confidence_score = min(confidence_score, 0.25)

        # Compare the answer itself with the passages: a valid [P1] does not make a reversed claim true.
        passages = [str(pc["quote"]) for pc in passage_citations]
        plain_answer = re.sub(r"\s*\(?\[P\d+\]\)?", "", raw_answer or "", flags=re.IGNORECASE)
        sentences = [s for p in passages for s in passage_sentences(p)]
        contradictions = []
        if evidence_status != "NO_DIRECT_ANSWER":
            for part in decompose(plain_answer):
                conflict = stance_contradiction(part, sentences, sorted(target_name_parts))
                if conflict:
                    contradictions.append({"claim": part, "passage": conflict})
        if contradictions:
            evidence_status = "ANSWER_CONTRADICTS_EVIDENCE"
            confidence_score = min(confidence_score, 0.10)

        # A citation shows where the answer looked, not that the passage answers the question.
        answer_check = None
        if evidence_status == "EVIDENCE_MATCHED" and passages:
            evidence = passages + ([f"Knowledge graph: {'; '.join(graph_rels[:10])}"] if graph_rels else [])
            answer_check = check_answer(query, plain_answer, evidence)
            if answer_check == "not_answered":
                evidence_status = "NO_DIRECT_ANSWER"
                confidence_score = min(confidence_score, 0.15)
            elif answer_check == "unrelated":
                evidence_status = "ANSWER_NOT_SUPPORTED"
                confidence_score = min(confidence_score, 0.10)

        return {
            "target_name": self.target_name,
            "query": query,
            "answer": raw_answer,
            "confidence_score": round(confidence_score, 2),
            "evidence_status": evidence_status,
            "claim_checks": verify_text(plain_answer, passages, sorted(target_name_parts)),
            "contradictions": contradictions,
            "answer_check": answer_check or "not_checked",
            "provider_invoked": True,
            "relevance_threshold": MIN_RELEVANCE_SCORE,
            "primary_quotes": quotes[:3],
            "passage_citations": passage_citations,
            "sources": sources,
            "graph_paths": graph_rels,
        }

    # Alias for CognitiveTwin.ask() compatibility
    answer_question = ask
