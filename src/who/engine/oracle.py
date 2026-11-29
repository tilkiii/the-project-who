"""
Oracle Q&A engine for who??.
Answers complex queries backed by Neo4j graph relationships, vector quotes, and probabilistic confidence.
"""

from __future__ import annotations

from typing import Any, Dict

from who.config import call_llm
from who.utils.logger import get_logger
from who.utils.text_cleaner import search_raw_corpus_paragraphs
from who.vault.graph_store import GraphStore
from who.vault.vector_embedder import VectorEmbedder

logger = get_logger("who.engine.oracle")


class Oracle:
    """Evidence-backed analytical Q&A engine."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.vector_store = VectorEmbedder(target_name, chroma_dir=self.dirs.chroma_dir)
        self.graph_store = GraphStore(target_name, vault_dir=self.dirs.vault_dir)

    def ask(self, query: str) -> Dict[str, Any]:
        """Answer query about the target with strict evidence citations and confidence scoring."""
        logger.info(f"Oracle processing query for {self.target_name}: '{query}'")

        MIN_RELEVANCE_SCORE = 0.35

        # 1. Retrieve vector chunks above relevance floor (with raw_data lexical fallback when needed)
        raw_vector_results = self.vector_store.search_similar(query, top_k=4)
        vector_results = [
            v for v in raw_vector_results
            if v.get("text") and float(v.get("similarity_score", 0.0)) >= MIN_RELEVANCE_SCORE
        ]
        if not vector_results and self.dirs.raw_data_dir.exists():
            raw_fallback = search_raw_corpus_paragraphs(self.dirs.raw_data_dir, query, top_k=4)
            vector_results = [
                v for v in raw_fallback
                if v.get("text") and float(v.get("similarity_score", 0.0)) >= MIN_RELEVANCE_SCORE
            ]
        quotes = [v["text"] for v in vector_results]
        sources = list(dict.fromkeys(v.get("metadata", {}).get("source_id", "corpus") for v in vector_results))

        # 2. Retrieve graph relationships matching meaningful query terms
        query_terms = [t for t in query.lower().split() if len(t) >= 3]
        graph_rels = []
        for rel in self.graph_store.get_all_relationships():
            src_low = rel.get("source", "").lower()
            tgt_low = rel.get("target", "").lower()
            if any(term in tgt_low or term in src_low for term in query_terms):
                graph_rels.append(f"{rel.get('source')} -[{rel.get('relation')}]-> {rel.get('target')}")

        # 3. Read mindset summary if exists
        mindset_path = self.dirs.vault_dir / "mindset_summary.md"
        mindset_ctx = mindset_path.read_text(encoding="utf-8") if mindset_path.exists() else ""

        # 4. Formulate Prompt
        context_block = "\n".join(f"- Quotation: \"{q}\"" for q in quotes[:3]) or "- No direct quote available."
        graph_block = "\n".join(f"- Graph Edge: {r}" for r in graph_rels[:4]) or "- No direct graph link found."

        system_prompt = (
            f"You are the Oracle OSINT Evidence Engine for target: {self.target_name}.\n"
            "STRICT SCIENTIFIC EPISTEMOLOGY:\n"
            "- Ground all statements in observed evidence.\n"
            "- Never make absolute or deterministic claims about hidden intentions.\n"
            "- Frame your answer using: 'Based on observed evidence from [Sources]...', 'The data suggests a plausible alignment with...'\n"
            "- Compute and explicitly output an estimated Confidence Score: X% based on quote depth.\n"
            "- Respond in the same language as the user's QUESTION.\n"
        )

        user_prompt = (
            f"QUESTION: {query}\n\n"
            f"CORPUS QUOTES:\n{context_block}\n\n"
            f"KNOWLEDGE GRAPH PATHS:\n{graph_block}\n\n"
            f"MINDSET EXCERPT:\n{mindset_ctx[:600]}\n\n"
            "Synthesize an evidence-backed probabilistic answer with citations."
        )

        raw_answer = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.2)

        # Calculate quantified confidence score weighted by retrieval relevance & graph match
        if not quotes and not graph_rels:
            confidence_score = 0.0
            evidence_status = "NO_RELEVANT_EVIDENCE"
        else:
            avg_sim = (
                sum(float(v.get("similarity_score", 0.0)) for v in vector_results) / len(vector_results)
                if vector_results
                else 0.45
            )
            confidence_score = min(
                0.92,
                (avg_sim * 0.60) + min(0.22, len(quotes) * 0.07) + min(0.15, len(graph_rels) * 0.05),
            )
            evidence_status = "EVIDENCE_MATCHED"

        return {
            "target_name": self.target_name,
            "query": query,
            "answer": raw_answer,
            "confidence_score": round(confidence_score, 2),
            "evidence_status": evidence_status,
            "relevance_threshold": MIN_RELEVANCE_SCORE,
            "primary_quotes": quotes[:3],
            "sources": sources,
            "graph_paths": graph_rels,
        }

    # Alias for CognitiveTwin.ask() compatibility
    answer_question = ask
