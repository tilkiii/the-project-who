"""Corpus loading and temporal holdout backtesting for ProfileEvaluator."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from who.engine.evaluation.metrics import compute_murphy_brier_decomposition
from who.learn.feature_extractor import (
    CERTAINTY_MARKERS,
    REVEALED_AUTONOMOUS_EXIT_MARKERS,
    REVEALED_COOPERATIVE_ACTION_MARKERS,
    STATED_COOPERATIVE_MARKERS,
    STATED_DEFENSIVE_MARKERS,
    TENTATIVE_MARKERS,
    FeatureExtractor,
)
from who.utils.provenance import is_excluded_non_primary_corpus_file, parse_yaml_frontmatter_and_body


class TemporalBacktestMixin:
    """Raw-document loading and temporal holdout Brier backtest."""

    def _load_raw_documents(self) -> List[Tuple[str, str]]:
        """Load raw documents sorted chronologically/alphabetically by filename."""
        if not self.dirs.raw_data_dir.exists():
            return []
        raw_files = sorted(
            list(self.dirs.raw_data_dir.glob("*.md")) + list(self.dirs.raw_data_dir.glob("*.txt")),
            key=lambda p: p.name,
        )
        docs: List[Tuple[str, str]] = []
        for rf in raw_files:
            try:
                text = rf.read_text(encoding="utf-8").strip()
                if not text:
                    continue
                fm, _, _ = parse_yaml_frontmatter_and_body(text)
                is_excl, _ = is_excluded_non_primary_corpus_file(rf.name, fm)
                if is_excl:
                    continue
                docs.append((rf.name, text))
            except Exception:
                pass
        return docs

    @staticmethod
    def _extract_doc_timestamp(content: str) -> Optional[float]:
        """Extract an explicit ISO-8601 timestamp from YAML frontmatter or diarized log brackets."""
        raw = content or ""
        fm_match = re.match(r"^---\s*\n(.*?)\n---", raw, re.DOTALL)
        if fm_match:
            for ln in fm_match.group(1).splitlines():
                if ":" not in ln:
                    continue
                k, v = ln.split(":", 1)
                if k.strip().lower() in ("published", "date", "created_at", "timestamp"):
                    cand = v.strip().strip("\"'")
                    if cand.endswith("Z"):
                        cand = cand[:-1] + "+00:00"
                    for fmt_val in (cand, cand[:19], cand[:10]):
                        try:
                            dt = datetime.fromisoformat(fmt_val)
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                            return dt.timestamp()
                        except ValueError:
                            continue
        bracket_match = re.search(r"\[(\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?)\]", raw)
        if bracket_match:
            cand = bracket_match.group(1).replace(" ", "T")
            try:
                dt = datetime.fromisoformat(cand).replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                return None
        return None

    def run_temporal_backtest(self, holdout_ratio: float = 0.25) -> Dict[str, Any]:
        """
        Execute Out-of-Sample Holdout Backtesting for Lexical Stance Consistency.
        When >= 2 documents carry explicit timestamps, splits chronologically.
        Otherwise uses deterministic content-hash ordering (invariant to filenames)
        and marks temporal_verified=False.
        """
        docs = self._load_raw_documents()
        doc_records: List[Dict[str, Any]] = []
        dated_count = 0
        for source_id, content in docs:
            clean_body = FeatureExtractor._extract_target_body(content, source_id=source_id)
            if not clean_body:
                continue
            ts_epoch = self._extract_doc_timestamp(content)
            if ts_epoch is not None:
                dated_count += 1
            body_hash = hashlib.sha256(clean_body.encode("utf-8")).hexdigest()
            doc_records.append({
                "source_id": source_id,
                "raw_content": content,
                "clean_body": clean_body,
                "ts_epoch": ts_epoch,
                "body_hash": body_hash,
            })

        temporal_verified = dated_count >= 2
        undated_excluded: List[str] = []
        if temporal_verified:
            # Undated documents have no place on the timeline: keep them out of a chronological
            # split instead of appending them to the end (where they would act as "future" data).
            undated_excluded = [d["source_id"] for d in doc_records if d["ts_epoch"] is None]
            doc_records = [d for d in doc_records if d["ts_epoch"] is not None]
            doc_records.sort(key=lambda d: (d["ts_epoch"], d["body_hash"]))
            split_method = "chronological_timestamp_holdout"
        else:
            doc_records.sort(key=lambda d: d["body_hash"])
            split_method = "unindexed_document_lexical_holdout"

        all_segments: List[Dict[str, str]] = []
        segments_by_doc: List[List[Dict[str, str]]] = []
        for rec in doc_records:
            clean_body = rec["clean_body"]
            paragraphs = [
                p.strip()
                for p in re.split(r"\n\s*\n|(?<=[.!?])\s+|\n(?=\S)", clean_body)
                if len(p.strip().split()) >= 5 and not p.strip().startswith("#")
            ]
            doc_segs = [{"source_id": rec["source_id"], "text": para} for para in paragraphs]
            if doc_segs:
                segments_by_doc.append(doc_segs)
                all_segments.extend(doc_segs)

        if len(all_segments) < 4:
            # Fallback if minimal corpus: split sentences across ordered cleaned target-only text
            combined = "\n".join(rec["clean_body"] for rec in doc_records)
            sents = [s.strip() for s in re.split(r"[.!?\n]+", combined) if len(s.strip().split()) >= 3]
            all_segments = [{"source_id": "corpus_segment", "text": s} for s in sents]
            segments_by_doc = []

        if len(all_segments) < 2:
            return {
                "status": "INSUFFICIENT_CORPUS_FOR_HOLDOUT",
                "is_prior_fallback": True,
                "temporal_verified": temporal_verified,
                "undated_documents_excluded": undated_excluded,
                "split_method": split_method,
                "evaluation_scope": "lexical_stance_consistency",
                "training_segments": len(all_segments),
                "holdout_segments": 0,
                "brier_score": None,
                "brier_ci_95": None,
                "brier_reference_base_rate": None,
                "brier_skill_score_bss": None,
                "bss_ci_95": None,
                "log_loss_score": None,
                "log_loss_skill_score_llss": None,
                "holdout_accuracy_pct": None,
                "semantic_alignment_score": None,
                "topic_drift_jaccard": None,
                "empirical_confidence_score": None,
                "prior_fallback_confidence": 0.68,
                "prior_fallback_brier_estimate": 0.22,
                "calibration_tier": "BASELINE_PRIOR_FALLBACK",
                "murphy_brier_decomposition": None,
                "sample_predictions": [],
            }

        if len(segments_by_doc) >= 3:
            doc_split_idx = max(1, min(len(segments_by_doc) - 1, round(len(segments_by_doc) * (1.0 - holdout_ratio))))
            train_segments = [s for grp in segments_by_doc[:doc_split_idx] for s in grp]
            holdout_segments = [s for grp in segments_by_doc[doc_split_idx:] for s in grp]
            if temporal_verified:
                split_method = "chronological_session_holdout"
        else:
            split_idx = max(1, int(len(all_segments) * (1.0 - holdout_ratio)))
            if split_idx >= len(all_segments):
                split_idx = len(all_segments) - 1
            train_segments = all_segments[:split_idx]
            holdout_segments = all_segments[split_idx:]

        train_texts = [seg["text"] for seg in train_segments]
        fe = FeatureExtractor(output_dir=None)
        train_features = fe.extract_features(train_texts)

        # Derive training probabilities for two testable behavioral axes:
        # Axis A: Epistemic Calibration (Probabilistic/Analytical vs. Dogmatic/Certain)
        epistemic = train_features.get("epistemic_markers", {})
        tent_rate = float(epistemic.get("tentative_per_1k", 1.0))
        cert_rate = float(epistemic.get("certainty_per_1k", 1.0))
        # Laplace-smoothed probability of calibrated/analytical framing
        p_calibrated_train = (tent_rate + 1.5) / (tent_rate + cert_rate + 2.5)
        p_calibrated_train = min(0.92, max(0.08, p_calibrated_train))

        # Axis B: Revealed/Stated Cooperative vs. Autonomous/Defensive Stance
        pref = train_features.get("stated_vs_revealed_preference", {})
        p_coop_train = 0.5 * float(pref.get("stated_cooperation_polarity", 0.55)) + 0.5 * float(
            pref.get("revealed_cooperation_polarity", 0.55)
        )
        p_coop_train = min(0.92, max(0.08, p_coop_train))

        # Vocabulary set from training slice for semantic alignment
        train_vocab = {
            w.lower()
            for t in train_texts
            for w in re.findall(r"\b\w{4,}\b", t.lower())
        }

        brier_errors: List[float] = []
        base_brier_errors: List[float] = []
        log_losses: List[float] = []
        base_log_losses: List[float] = []
        holdout_preds: List[float] = []
        holdout_outcomes: List[float] = []
        correct_predictions = 0
        semantic_overlaps: List[float] = []
        sample_predictions: List[Dict[str, Any]] = []

        # Training-only reference base rate (zero holdout data leakage!)
        p_base_train = min(0.88, max(0.12, 0.5 * p_calibrated_train + 0.5 * p_coop_train))
        eps_clip = 1e-6

        coop_markers = STATED_COOPERATIVE_MARKERS | REVEALED_COOPERATIVE_ACTION_MARKERS
        def_markers = STATED_DEFENSIVE_MARKERS | REVEALED_AUTONOMOUS_EXIT_MARKERS

        for idx, seg in enumerate(holdout_segments):
            seg_text = seg["text"]
            words = re.findall(r"\b\w+\b", seg_text.lower())
            if not words:
                continue

            coop_hits = sum(1 for w in words if w in coop_markers)
            def_hits = sum(1 for w in words if w in def_markers)
            tent_hits = sum(1 for w in words if w in TENTATIVE_MARKERS)
            cert_hits = sum(1 for w in words if w in CERTAINTY_MARKERS)

            if (coop_hits + def_hits) > 0:
                p_pred = p_coop_train
                observed_outcome = 1.0 if coop_hits >= def_hits else 0.0
                axis_evaluated = "COOPERATIVE_VS_DEFENSIVE_STANCE"
            elif (tent_hits + cert_hits) > 0:
                p_pred = p_calibrated_train
                observed_outcome = 1.0 if tent_hits >= cert_hits else 0.0
                axis_evaluated = "CALIBRATED_VS_DOGMATIC_CADENCE"
            else:
                train_avg_len = float(train_features.get("corpus_stats", {}).get("avg_sentence_length", 15.0))
                seg_len = len(words)
                len_ratio = min(seg_len, train_avg_len) / max(seg_len, train_avg_len, 1.0)
                p_pred = max(0.55, min(0.90, 0.5 * p_calibrated_train + 0.5 * p_coop_train))
                observed_outcome = 1.0 if len_ratio >= 0.35 else 0.0
                axis_evaluated = "STYLOMETRIC_CADENCE_CONTINUITY"

            p_c = min(1.0 - eps_clip, max(eps_clip, p_pred))
            p_b = min(1.0 - eps_clip, max(eps_clip, p_base_train))

            holdout_preds.append(p_c)
            holdout_outcomes.append(observed_outcome)

            brier_err = (p_c - observed_outcome) ** 2
            base_brier_err = (p_b - observed_outcome) ** 2
            brier_errors.append(brier_err)
            base_brier_errors.append(base_brier_err)

            ll = -(observed_outcome * math.log(p_c) + (1.0 - observed_outcome) * math.log(1.0 - p_c))
            base_ll = -(observed_outcome * math.log(p_b) + (1.0 - observed_outcome) * math.log(1.0 - p_b))
            log_losses.append(ll)
            base_log_losses.append(base_ll)

            pred_binary = 1.0 if p_c >= 0.50 else 0.0
            if pred_binary == observed_outcome:
                correct_predictions += 1

            seg_vocab = {w for w in words if len(w) >= 4}
            if seg_vocab and train_vocab:
                overlap = len(seg_vocab & train_vocab) / len(seg_vocab)
                semantic_overlaps.append(min(1.0, overlap * 1.5))
            else:
                semantic_overlaps.append(0.75)

            if len(sample_predictions) < 5:
                sample_predictions.append({
                    "holdout_index": idx + 1,
                    "source_id": seg["source_id"],
                    "axis": axis_evaluated,
                    "predicted_probability": round(p_c, 3),
                    "observed_outcome": observed_outcome,
                    "brier_loss": round(brier_err, 4),
                    "snippet": seg_text[:110] + ("..." if len(seg_text) > 110 else ""),
                })

        if not brier_errors:
            return {
                "status": "INSUFFICIENT_CORPUS_FOR_HOLDOUT",
                "is_prior_fallback": True,
                "training_segments": len(train_segments),
                "holdout_segments": 0,
                "brier_score": None,
                "brier_ci_95": None,
                "brier_reference_base_rate": None,
                "brier_skill_score_bss": None,
                "bss_ci_95": None,
                "log_loss_score": None,
                "log_loss_skill_score_llss": None,
                "holdout_accuracy_pct": None,
                "semantic_alignment_score": None,
                "empirical_confidence_score": None,
                "prior_fallback_confidence": 0.68,
                "prior_fallback_brier_estimate": 0.22,
                "calibration_tier": "BASELINE_PRIOR_FALLBACK",
                "murphy_brier_decomposition": None,
                "sample_predictions": [],
            }

        import random
        n_h = len(brier_errors)
        brier_score = round(sum(brier_errors) / n_h, 4)
        raw_base_mean = sum(base_brier_errors) / n_h
        bs_ref = round(raw_base_mean, 4)
        bss = round((bs_ref - brier_score) / max(bs_ref, 1e-6), 4)
        log_loss = round(sum(log_losses) / n_h, 4)
        base_ll_mean = max(1e-6, sum(base_log_losses) / n_h)
        ll_skill = round((base_ll_mean - log_loss) / base_ll_mean, 4)

        holdout_vocab = {
            w.lower()
            for seg in holdout_segments
            for w in re.findall(r"\b\w{4,}\b", seg["text"].lower())
        }
        vocab_union = train_vocab | holdout_vocab
        topic_drift_jaccard = round(
            1.0 - (len(train_vocab & holdout_vocab) / len(vocab_union)), 3
        ) if vocab_union else None

        # Nonparametric Bootstrap 95% Confidence Intervals (B=200 resamples, fixed seed)
        rng_boot = random.Random(42)
        boot_bs: List[float] = []
        boot_bss: List[float] = []
        for _ in range(200):
            indices = [rng_boot.randrange(n_h) for _ in range(n_h)]
            b_m = sum(brier_errors[k] for k in indices) / n_h
            b_r = max(1e-6, sum(base_brier_errors[k] for k in indices) / n_h)
            boot_bs.append(b_m)
            boot_bss.append((b_r - b_m) / b_r)
        boot_bs.sort()
        boot_bss.sort()
        brier_ci_95 = [round(boot_bs[int(0.025 * 200)], 4), round(boot_bs[int(0.975 * 200)], 4)]
        bss_ci_95 = [round(boot_bss[int(0.025 * 200)], 4), round(boot_bss[int(0.975 * 200)], 4)]

        accuracy_pct = round((correct_predictions / n_h) * 100.0, 1)
        sem_align = round(sum(semantic_overlaps) / len(semantic_overlaps), 3) if semantic_overlaps else 0.78
        murphy_decomp = compute_murphy_brier_decomposition(holdout_preds, holdout_outcomes, n_bins=5)

        empirical_confidence = round(max(0.50, min(0.98, 1.0 - brier_score)), 3)
        if brier_score <= 0.18:
            cal_tier = "EMPIRICALLY_CALIBRATED_HIGH"
        elif brier_score <= 0.28:
            cal_tier = "MODERATE_OUT_OF_SAMPLE_CALIBRATION"
        else:
            cal_tier = "HIGH_VARIANCE_NEEDS_MORE_DATA"

        return {
            "status": "COMPLETED",
            "is_prior_fallback": False,
            "temporal_verified": temporal_verified,
            "undated_documents_excluded": undated_excluded,
            "split_method": split_method,
            "evaluation_scope": "lexical_stance_consistency",
            "holdout_ratio": holdout_ratio,
            "training_segments": len(train_segments),
            "holdout_segments": len(holdout_segments),
            "training_base_rate_prior": round(p_base_train, 4),
            "brier_score": brier_score,
            "brier_ci_95": brier_ci_95,
            "brier_reference_base_rate": bs_ref,
            "brier_skill_score_bss": bss,
            "bss_ci_95": bss_ci_95,
            "topic_drift_jaccard": topic_drift_jaccard,
            "log_loss_score": log_loss,
            "log_loss_skill_score_llss": ll_skill,
            "holdout_accuracy_pct": accuracy_pct,
            "semantic_alignment_score": sem_align,
            "empirical_confidence_score": empirical_confidence,
            "calibration_tier": cal_tier,
            "murphy_brier_decomposition": murphy_decomp,
            "sample_predictions": sample_predictions,
        }
