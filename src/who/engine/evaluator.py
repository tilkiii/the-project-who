"""
Evaluation, Temporal Backtesting, and Stylometric Referee pipeline for who??.
Tests retrieval quality, profile consistency, citation validity, hallucination rates,
out-of-sample Temporal Holdout Brier Score calibration, and Jensen-Shannon Stylometric Divergence (JSD).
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
from who.utils.logger import get_logger

logger = get_logger("who.engine.evaluator")


class ProfileEvaluator(TemporalBacktestMixin, ParameterRecoveryMixin, ActionLabelEvaluationMixin, StylometricFidelityMixin):
    """
    Evaluates profile consistency, citation veracity, retrieval quality, hallucination rates,
    out-of-sample Temporal Holdout Backtesting (Brier Score), and Stylometric JSD Fidelity.
    """

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs

    def evaluate_profile(self) -> Dict[str, Any]:
        """Execute evaluation suite across all benchmark dimensions including Holdout Backtesting."""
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

        # 4. Profile Consistency Check
        skill_file = self.dirs.learned_skills_dir / "generated_mapping_skill.json"
        has_skill = skill_file.exists()
        has_mindset = (self.dirs.vault_dir / "mindset_summary.md").exists()
        has_graph = (self.dirs.vault_dir / "concept_network.json").exists()

        consistency_elements = [has_skill, has_mindset, has_graph, bool(character_data)]
        profile_consistency_score = sum(1 for el in consistency_elements if el) / len(consistency_elements)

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
        index_compatible = False

        if raw_records_count > 0 and chunks_indexed == 0:
            index_status = "INVALID_INDEX_RECORDS"
            retrieval_quality_score = 0.0
        elif chunks_indexed == 0:
            index_status = "MISSING_INDEX"
            retrieval_quality_score = 0.0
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
                # Bounded small coverage signal only (never 1.0 when vector space mismatches active provider)
                retrieval_quality_score = round(min(0.20, chunks_indexed * 0.05), 2)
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
                self_retrieval_recall = round(hits / max(1, len(probe_chunks)), 3)
                coverage_factor = min(1.0, chunks_indexed / 10.0)
                if non_target_speaker_leaks > 0:
                    index_status = "SPEAKER_LEAK_DETECTED"
                    retrieval_quality_score = 0.0
                else:
                    retrieval_quality_score = round((0.5 * coverage_factor) + (0.5 * self_retrieval_recall), 2)
                    index_status = "VERIFIED" if self_retrieval_recall >= 0.67 else "DEGRADED_RETRIEVAL"

        # 6. Hallucination Rate Assessment (honest unverified quote ratio without 0.15 artificial cap)
        if quotes_to_verify:
            unverified_ratio = 1.0 - citation_validity_score
            hallucination_rate: Optional[float] = round(unverified_ratio, 3)
            hallucination_component = 1.0 - hallucination_rate
            hallucination_status = "PASS" if hallucination_rate <= 0.10 else "AUDIT_RECOMMENDED"
        else:
            hallucination_rate = None
            hallucination_component = 0.0
            hallucination_status = "NOT_EVALUATED"

        # 7. Out-of-Sample Temporal Holdout Backtest (Brier Score)
        backtest_report = self.run_temporal_backtest(holdout_ratio=0.25)
        brier_score = backtest_report.get("brier_score")
        raw_emp = backtest_report.get("empirical_confidence_score")
        is_prior_fallback = bool(backtest_report.get("is_prior_fallback", False) or raw_emp is None)
        empirical_conf_for_score = 0.0 if is_prior_fallback else float(raw_emp)

        # Overall Benchmark Score (missing or incompatible components do not receive full credit)
        overall_score = round(
            (citation_validity_score * 0.30)
            + (profile_consistency_score * 0.30)
            + (retrieval_quality_score * 0.15)
            + (hallucination_component * 0.10)
            + (empirical_conf_for_score * 0.15),
            2,
        )

        corpus_and_index_verified = (
            verified_count >= 2
            and chunks_indexed >= 3
            and index_compatible
            and index_status == "VERIFIED"
            and non_target_speaker_leaks == 0
            and overall_score >= 0.75
            and not is_prior_fallback
        )
        if corpus_and_index_verified:
            verdict = "CORPUS_AND_INDEX_VERIFIED"
        elif index_status in ("INDEX_INCOMPATIBLE", "INVALID_INDEX_RECORDS", "SPEAKER_LEAK_DETECTED"):
            verdict = index_status
        else:
            verdict = "NEEDS_MORE_CORPUS_DATA"

        temporal_status = (
            "CALIBRATED_TEMPORAL_CONSISTENCY"
            if (not is_prior_fallback and backtest_report.get("temporal_verified") and (brier_score is not None and brier_score <= 0.25))
            else ("UNVERIFIED_TIMESTAMPS" if (not is_prior_fallback and not backtest_report.get("temporal_verified")) else "INSUFFICIENT_OR_HIGH_VARIANCE")
        )

        capability_verdicts = {
            "index_and_retrieval": {
                "status": index_status,
                "score": round(retrieval_quality_score, 2),
                "valid_chunks": chunks_indexed,
                "raw_records_count": raw_records_count,
                "index_compatible": index_compatible,
                "index_dimension": idx_dim,
                "active_query_dimension": active_query_dim,
                "self_retrieval_recall_at_3": self_retrieval_recall,
                "non_target_speaker_leaks": non_target_speaker_leaks,
            },
            "temporal_linguistic_consistency": {
                "status": temporal_status,
                "temporal_verified": bool(backtest_report.get("temporal_verified", False)),
                "split_method": backtest_report.get("split_method"),
                "holdout_accuracy_pct": backtest_report.get("holdout_accuracy_pct"),
                "brier_score": brier_score,
                "brier_reference_base_rate": backtest_report.get("brier_reference_base_rate"),
                "brier_skill_score_bss": backtest_report.get("brier_skill_score_bss"),
                "topic_drift_jaccard": backtest_report.get("topic_drift_jaccard"),
            },
            "behavioral_decision_holdout": {
                "status": "NOT_EVALUATED_NO_DECISION_LABELS",
                "note": "Requires timestamped, independently labeled decision outcomes; raw chat logs test linguistic consistency only.",
            },
        }

        results = {
            "target_name": self.target_name,
            "overall_evaluation_score": overall_score,
            "overall_score_pct": f"{int(overall_score * 100)}%",
            "capability_verdicts": capability_verdicts,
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
                "profile_consistency": {
                    "score": round(profile_consistency_score, 2),
                    "has_mapping_skill": has_skill,
                    "has_mindset_summary": has_mindset,
                    "has_concept_network": has_graph,
                },
                "retrieval_quality": {
                    "score": round(retrieval_quality_score, 2),
                    "chunks_indexed": chunks_indexed,
                    "raw_records_count": raw_records_count,
                    "index_status": index_status,
                    "index_compatible": index_compatible,
                    "index_dimension": idx_dim,
                    "active_query_dimension": active_query_dim,
                    "self_retrieval_recall_at_3": self_retrieval_recall,
                    "non_target_speaker_leaks": non_target_speaker_leaks,
                    "metric_meaning": "compatible_valid_index_coverage_and_self_retrieval",
                },
                "index_coverage": {
                    "score": round(retrieval_quality_score, 2),
                    "chunks_indexed": chunks_indexed,
                    "index_status": index_status,
                    "metric_meaning": "compatible_valid_index_coverage_and_self_retrieval",
                },
                "hallucination_rate": {
                    "score": hallucination_rate,
                    "status": hallucination_status,
                },
                "temporal_holdout_backtest": {
                    "brier_score": brier_score,
                    "brier_reference_base_rate": backtest_report.get("brier_reference_base_rate"),
                    "brier_skill_score_bss": backtest_report.get("brier_skill_score_bss"),
                    "topic_drift_jaccard": backtest_report.get("topic_drift_jaccard"),
                    "is_prior_fallback": is_prior_fallback,
                    "temporal_verified": backtest_report.get("temporal_verified", False),
                    "split_method": backtest_report.get("split_method", "unindexed_document_lexical_holdout"),
                    "evaluation_scope": backtest_report.get("evaluation_scope", "lexical_stance_consistency"),
                    "holdout_accuracy_pct": backtest_report.get("holdout_accuracy_pct"),
                    "empirical_confidence_score": backtest_report.get("empirical_confidence_score"),
                    "prior_fallback_confidence": backtest_report.get("prior_fallback_confidence", 0.68),
                    "calibration_tier": backtest_report.get("calibration_tier", "MODERATE_OUT_OF_SAMPLE_CALIBRATION"),
                },
            },
            "temporal_backtest": backtest_report,
            "evaluation_verdict": verdict,
        }

        # Save evaluation report to vault
        self.dirs.vault_dir.mkdir(parents=True, exist_ok=True)
        report_file = self.dirs.vault_dir / "evaluation_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        return results
