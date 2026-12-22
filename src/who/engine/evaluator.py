"""
Checks of a profile's data: the person's own text, the profile quotes, the search index and the profile files.
None of them measures how accurately the twin answers.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from who.engine.evaluation.action_labels import ActionLabelEvaluationMixin
from who.engine.evaluation.backtest import TemporalBacktestMixin
from who.engine.evaluation.fidelity import StylometricFidelityMixin
from who.engine.evaluation.metrics import (
    _kl_divergence,  # noqa: F401  (re-export)
    compute_jensen_shannon_divergence,  # noqa: F401  (re-export)
    compute_murphy_brier_decomposition,  # noqa: F401  (re-export)
    compute_split_conformal_prediction_set,  # noqa: F401  (re-export)
    validate_conformal_alpha,  # noqa: F401  (re-export)
)
from who.engine.evaluation.parameter_recovery import ParameterRecoveryMixin
from who.engine.quote_verifier import verify_quote_across_corpus
from who.learn.feature_extractor import MIN_WORDS_RECOMMENDED
from who.learn.indicators import own_word_count
from who.utils.logger import get_logger

logger = get_logger("who.engine.evaluator")

# Index states that make a profile unusable for search. A missing or broken index is a failure, never a pass.
_INDEX_PROBLEMS = ("MISSING_INDEX", "INVALID_INDEX_RECORDS", "INDEX_INCOMPATIBLE", "EMPTY_INDEX", "SPEAKER_LEAK_DETECTED", "DEGRADED_RETRIEVAL")


class ProfileEvaluator(TemporalBacktestMixin, ParameterRecoveryMixin, ActionLabelEvaluationMixin, StylometricFidelityMixin):
    """
    Checks a profile's data. The mixins keep older analyses that no command presents as a measurement.
    """

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs

    def evaluate_profile(self) -> Dict[str, Any]:
        """Count what the profile is built from. There is no overall score: no number here measures answer quality."""
        logger.info(f"Running comprehensive evaluation suite for profile: {self.target_name}")

        # 1. Check Raw Corpus
        docs = self._load_raw_documents()

        # 2. Check Character & Vault Artifacts
        char_file = self.dirs.vault_dir / "character.json"
        character_data: Dict[str, Any] = {}
        if char_file.exists():
            try:
                with open(char_file, "r", encoding="utf-8") as f:
                    character_data = json.load(f)
            except Exception:
                pass

        # 3. Citation Validity Check (word-boundary verbatim vs approximate vs unsupported per file)
        raw_quotes = character_data.get("postExamples", [])
        quotes_to_verify: List[str] = []
        seen_q_norms: set[str] = set()
        for q in raw_quotes:
            q_str = str(q or "").strip()
            q_norm = " ".join(q_str.lower().split())
            if q_norm and q_norm not in seen_q_norms:
                seen_q_norms.add(q_norm)
                quotes_to_verify.append(q_str)

        verified_count = 0
        verbatim_count = 0
        approx_count = 0
        unsupported_count = 0
        quote_verifications: List[Dict[str, Any]] = []
        for q in quotes_to_verify:
            q_res = verify_quote_across_corpus(q, docs, target_name=self.target_name)
            quote_verifications.append({
                "quote": q[:160],
                "match_type": q_res["match_type"],
                "verified": q_res["verified"],
                "source_id": q_res["source_id"],
                "line_start": q_res["line_start"],
                "line_end": q_res["line_end"],
            })
            if q_res["match_type"] == "verbatim":
                verbatim_count += 1
                verified_count += 1
            elif q_res["match_type"] == "approximate":
                approx_count += 1
                verified_count += 1
            else:
                unsupported_count += 1

        citation_validity_score = (verified_count / len(quotes_to_verify)) if quotes_to_verify else 0.0

        # 4. Profile files: only whether they exist, so they are listed, not scored.
        expected_files = {
            "learned_skills/generated_mapping_skill.json": self.dirs.learned_skills_dir / "generated_mapping_skill.json",
            "vault/mindset_summary.md": self.dirs.vault_dir / "mindset_summary.md",
            "vault/concept_network.json": self.dirs.vault_dir / "concept_network.json",
            "vault/character.json": char_file,
        }
        missing_files = [name for name, path in expected_files.items() if not path.exists()]

        # The person's own words, without other speakers.
        own_words, own_sources = own_word_count(self.dirs.raw_data_dir)

        # 5. Retrieval Quality, Valid Index Check, Embedding Space Compatibility & Self-Retrieval Check
        from who.vault.vector_embedder import VectorEmbedder, _is_valid_chunk_record

        chroma_idx = self.dirs.chroma_dir / "local_vector_index.json"
        raw_records_count = 0
        valid_records: List[Dict[str, Any]] = []
        if chroma_idx.exists():
            try:
                with open(chroma_idx, "r", encoding="utf-8") as f:
                    loaded_idx = json.load(f)
                if isinstance(loaded_idx, list):
                    raw_records_count = len(loaded_idx)
                    valid_records = [rec for rec in loaded_idx if _is_valid_chunk_record(rec)]
            except Exception:
                pass

        chunks_indexed = len(valid_records)
        non_target_speaker_leaks = sum(
            1
            for rec in valid_records
            if (rec.get("metadata") or {}).get("speaker", "TARGET_PRIMARY") != "TARGET_PRIMARY"
        )
        ve_eval = VectorEmbedder(self.target_name, chroma_dir=self.dirs.chroma_dir)
        active_query_dim: Optional[int] = None
        active_query_model = ""
        idx_dim: Optional[int] = None
        self_retrieval_recall: Optional[float] = None
        self_retrieval_hits = 0
        self_retrieval_probes = 0
        index_compatible = False

        if raw_records_count > 0 and chunks_indexed == 0:
            index_status = "INVALID_INDEX_RECORDS"
        elif chunks_indexed == 0:
            index_status = "MISSING_INDEX"
        else:
            q_vec, q_space = ve_eval._get_query_embedding_and_space("retrieval verification probe")
            active_query_dim = len(q_vec)
            active_query_model = str(q_space.get("embedding_model") or "")
            idx_dims = {len(rec["embedding"]) for rec in valid_records}
            idx_dim = next(iter(idx_dims)) if len(idx_dims) == 1 else None
            meta_model = str((ve_eval.index_meta or {}).get("embedding_model") or "")
            meta_dim = int((ve_eval.index_meta or {}).get("dimension") or 0)

            model_compatible = (
                not meta_model
                or not active_query_model
                or meta_model == active_query_model
            )
            dim_compatible = (idx_dim is not None) and (idx_dim == active_query_dim) and (not meta_dim or meta_dim == idx_dim)
            index_compatible = bool(dim_compatible and model_compatible)

            if not index_compatible:
                index_status = "INDEX_INCOMPATIBLE"
            else:
                sample_step = max(1, chunks_indexed // 3)
                probe_chunks = [valid_records[min(chunks_indexed - 1, k * sample_step)] for k in range(min(3, chunks_indexed))]
                hits = 0
                for pc in probe_chunks:
                    probe_text = str(pc.get("text") or "").strip()[:160]
                    matches = ve_eval.search_similar(probe_text, top_k=3) if probe_text else []
                    if any(m.get("text") == pc.get("text") for m in matches):
                        hits += 1
                    for m in matches:
                        if (m.get("metadata") or {}).get("speaker", "TARGET_PRIMARY") != "TARGET_PRIMARY":
                            non_target_speaker_leaks += 1
                self_retrieval_hits, self_retrieval_probes = hits, len(probe_chunks)
                self_retrieval_recall = round(hits / max(1, len(probe_chunks)), 3)
                if non_target_speaker_leaks > 0:
                    index_status = "SPEAKER_LEAK_DETECTED"
                else:
                    index_status = "VERIFIED" if self_retrieval_recall >= 0.67 else "DEGRADED_RETRIEVAL"

        # A short status from the data. It says nothing about how accurately the twin answers.
        if index_status in _INDEX_PROBLEMS:
            verdict = index_status
        elif own_words < MIN_WORDS_RECOMMENDED:
            verdict = "TOO_LITTLE_TEXT"
        elif missing_files:
            verdict = "PROFILE_FILES_MISSING"
        else:
            verdict = "DATA_COMPLETE"

        capability_verdicts = {
            "index_and_retrieval": {
                "status": index_status,
                "valid_chunks": chunks_indexed,
                "raw_records_count": raw_records_count,
                "index_compatible": index_compatible,
                "index_dimension": idx_dim,
                "active_query_dimension": active_query_dim,
                "self_retrieval_recall_at_3": self_retrieval_recall,
                "non_target_speaker_leaks": non_target_speaker_leaks,
            },
            "behavioral_decision_holdout": {
                "status": "NOT_EVALUATED_NO_DECISION_LABELS",
                "note": "Requires timestamped, independently labeled decision outcomes; raw chat logs test linguistic consistency only.",
            },
        }

        results = {
            "target_name": self.target_name,
            "capability_verdicts": capability_verdicts,
            "own_text": {"words": own_words, "sources": own_sources, "min_words_recommended": MIN_WORDS_RECOMMENDED},
            "missing_files": missing_files,
            "metrics": {
                "citation_validity": {
                    "score": round(citation_validity_score, 2),
                    "quotes_checked": len(quotes_to_verify),
                    "verified_in_corpus": verified_count,
                    "verbatim_verified": verbatim_count,
                    "approximate_verified": approx_count,
                    "unsupported_count": unsupported_count,
                    "quote_verifications": quote_verifications,
                },
                "retrieval_quality": {
                    "chunks_indexed": chunks_indexed,
                    "raw_records_count": raw_records_count,
                    "index_status": index_status,
                    "index_compatible": index_compatible,
                    "index_dimension": idx_dim,
                    "active_query_dimension": active_query_dim,
                    "self_retrieval_hits": self_retrieval_hits,
                    "self_retrieval_probes": self_retrieval_probes,
                    "self_retrieval_recall_at_3": self_retrieval_recall,
                    "non_target_speaker_leaks": non_target_speaker_leaks,
                    "metric_meaning": "compatible_valid_index_coverage_and_self_retrieval",
                },
            },
            "evaluation_verdict": verdict,
        }

        # Save evaluation report to vault
        self.dirs.vault_dir.mkdir(parents=True, exist_ok=True)
        report_file = self.dirs.vault_dir / "evaluation_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        return results
