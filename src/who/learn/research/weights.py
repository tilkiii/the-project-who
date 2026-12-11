"""Scientific weight store: study ledger, pooled estimates and updates."""

from __future__ import annotations

import datetime
import hashlib
import json
from datetime import timezone
from typing import Any, Dict, List

from who.learn.research.stats import fisher_z, inv_fisher_z
from who.utils.logger import get_logger

logger = get_logger("who.learn.autonomous_researcher")


class ScientificWeightsMixin:
    """Weights-store initialization, study ledger, pooled re-estimation and updates."""

    def _ensure_weights_store(self) -> None:
        """
        Ensure scientific_weights.json exists and carries the current verified reference catalog.

        Older stores (schema < 2.0.0) contained reference "priors" whose r, N and confidence values
        were not reported by the cited papers. On upgrade every reference-prior entry, and every entry
        citing a retracted catalog DOI, is replaced by the verified catalog; weights extracted from
        retrieved literature are kept.
        """
        from who.learn.research.benchmarks import CATALOG_SCHEMA_VERSION, RETRACTED_CATALOG_DOIS, upgrade_weights

        needs_write = not self.weights_file.exists()
        if not needs_write:
            try:
                existing_txt = self.weights_file.read_text(encoding="utf-8")
                existing_data = json.loads(existing_txt)
                meta = existing_data.get("meta", {}) if isinstance(existing_data, dict) else {}
                has_retracted = any(doi in existing_txt for doi in RETRACTED_CATALOG_DOIS)
                if meta.get("schema_version") != CATALOG_SCHEMA_VERSION or has_retracted:
                    canonical = self._get_canonical_benchmark_catalog()
                    old_cw = existing_data.get("calibrated_weights", {}) or {}
                    cw = upgrade_weights(old_cw, meta.get("schema_version"))
                    removed = sum(1 for k in old_cw if k not in cw)
                    existing_data["calibrated_weights"] = cw
                    existing_data["meta"] = {**canonical["meta"], "migrated_from_schema": meta.get("schema_version")}
                    self.weights_file.write_text(
                        json.dumps(existing_data, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    logger.info(f"Upgraded {self.weights_file.name} to the verified reference catalog ({removed} stale entries replaced).")
                return
            except Exception as e:
                logger.debug(f"Could not validate existing scientific_weights.json ({e}); refreshing catalog.")
                needs_write = True

        if needs_write:
            try:
                self.profiles_dir.mkdir(parents=True, exist_ok=True)
                initial_catalog = self._get_canonical_benchmark_catalog()
                with open(self.weights_file, "w", encoding="utf-8") as f:
                    json.dump(initial_catalog, f, indent=2, ensure_ascii=False)
                logger.info(f"Initialized canonical scientific_weights.json at {self.weights_file}")
            except Exception as e:
                logger.debug(f"Could not initialize global scientific_weights.json: {e}")

    @classmethod
    def _canonical_study_uid(cls, finding: Dict[str, Any]) -> str:
        """Build a deterministic study+sample identifier so repeated runs remain idempotent."""
        paper_id = (
            cls._normalize_paper_id(finding.get("evidence_source"))
            or cls._normalize_paper_id(finding.get("doi_url"))
            or " ".join(str(finding.get("paper_title") or "").strip().lower().split())
        )
        if not paper_id:
            sig = json.dumps(
                {
                    "marker": finding.get("behavioral_marker", ""),
                    "psych": finding.get("correlated_psychometric", ""),
                    "r": round(float(finding.get("correlation_coefficient_r", 0.0)), 4),
                    "n": int(finding.get("sample_size_n", 0)),
                    "note": " ".join(str(finding.get("agent_reasoning_note") or "").lower().split())[:80],
                },
                sort_keys=True,
            )
            paper_id = f"sha256:{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:16]}"
        sample_id = str(finding.get("sample_id") or "s1").strip().lower()
        return f"{paper_id}::{sample_id}"

    @classmethod
    def _recompute_entry_from_ledger(
        cls,
        marker: str,
        psychometric: str,
        ledger: List[Dict[str, Any]],
        *,
        is_reference_prior: bool = False,
        evidence_type: str = "QUANTITATIVE_EXTRACTED",
    ) -> Dict[str, Any]:
        """Recompute total_n, Fisher-z pooled r, and sequential confidence deterministically from study_ledger."""
        z_num = 0.0
        w_den = 0
        total_n = 0
        conf = float(ledger[0]["confidence_score"])
        sources: List[str] = []
        doi_urls: List[str] = []

        for idx, item in enumerate(ledger):
            r_i = float(item["r"])
            n_i = int(item["n"])
            w_i = max(10, n_i - 3)
            z_num += w_i * fisher_z(r_i)
            w_den += w_i
            total_n += n_i
            if idx > 0:
                conf = min(0.98, conf + (1.0 - conf) * 0.22)
            for s in item.get("known_sources") or [item.get("evidence_source") or ""]:
                if s and s not in sources:
                    sources.append(s)
            url_i = item.get("doi_url") or ""
            if url_i and url_i not in doi_urls:
                doi_urls.append(url_i)

        r_calibrated = round(inv_fisher_z(z_num / w_den), 2) if w_den > 0 else round(float(ledger[0]["r"]), 2)
        calibrated_conf = round(conf, 2)
        latest = ledger[-1]
        if len(ledger) == 1:
            note = str(latest.get("source_passage") or "").strip() or (
                f"Agent Scientific Reasoning Note: Single study ({latest.get('evidence_source', 'unknown')}, "
                f"N={total_n}, r={r_calibrated})."
            )
        else:
            note = (
                f"Agent Scientific Reasoning Note: Pooled {len(ledger)} unique studies via Bayesian Fisher-z "
                f"meta-analytic updating (latest {latest.get('evidence_source', '')}, N={latest.get('n')}, r={latest.get('r')}), "
                f"yielding calibrated r={r_calibrated} (Total N={total_n})."
            )

        clean_ledger = [
            {k: v for k, v in item.items() if k != "known_sources"}
            for item in ledger
        ]
        now_iso = datetime.datetime.now(timezone.utc).isoformat()
        return {
            "behavioral_marker": marker,
            "correlated_psychometric": psychometric,
            "correlation_coefficient_r": r_calibrated,
            "sample_size_total": total_n,
            "confidence_score": calibrated_conf,
            "evidence_source": latest.get("evidence_source", ""),
            "evidence_sources": sources,
            "doi_url": latest.get("doi_url", ""),
            "evidence_urls": doi_urls,
            "evidence_type": evidence_type,
            "is_reference_prior": is_reference_prior,
            "bayesian_updates_count": len(clean_ledger),
            "study_ledger": clean_ledger,
            "agent_reasoning_note": note,
            "last_updated_at": now_iso,
        }

    def update_scientific_weights(self, new_findings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Idempotent Bayesian Updating of scientific_weights.json using Fisher's z-transformation.
        Each finding is keyed by canonical study+sample ID in study_ledger so re-running
        identical literature never inflates sample_size_total or confidence_score.
        """
        # Load existing weights
        catalog = self._load_current_weights()
        weights_dict: Dict[str, Dict[str, Any]] = catalog.get("calibrated_weights", {})

        updated_count = 0
        new_count = 0
        skipped_qualitative_count = 0
        duplicate_skipped_count = 0

        for finding in new_findings:
            ev_type = finding.get("evidence_type")
            if (
                ev_type in (
                    "QUALITATIVE_ABSTRACT_MATCH",
                    "REFERENCE_BASELINE_PRIOR",
                    "THEORETICAL_BACKGROUND_NO_EFFECT_SIZE",
                    "VERIFIED_PUBLISHED_EFFECT",
                    "NEEDS_REVIEW",
                )
                or finding.get("is_reference_prior") is True
                or finding.get("eligible_for_bayesian_update") is False
                or finding.get("correlation_coefficient_r") is None
                or finding.get("sample_size_n") is None
            ):
                skipped_qualitative_count += 1
                continue

            try:
                new_r = float(finding["correlation_coefficient_r"])
                new_n = int(finding["sample_size_n"])
            except (ValueError, TypeError):
                skipped_qualitative_count += 1
                continue

            if new_n < 10 or not (-1.0 <= new_r <= 1.0):
                skipped_qualitative_count += 1
                continue

            marker = finding.get("behavioral_marker", "unknown")
            psychometric = finding.get("correlated_psychometric", "general_trait")
            key = f"{marker}::{psychometric}"

            new_doi = str(finding.get("evidence_source", "") or "")
            new_doi_url = str(finding.get("doi_url", "") or "")

            raw_conf = finding.get("confidence_score")
            try:
                new_conf = float(raw_conf) if raw_conf is not None else 0.80
            except (ValueError, TypeError):
                new_conf = 0.80

            new_note = str(finding.get("agent_reasoning_note", "") or "")
            study_uid = self._canonical_study_uid(finding)
            norm_doi = self._normalize_paper_id(new_doi) or self._normalize_paper_id(new_doi_url)
            study_entry = {
                "study_uid": study_uid,
                "r": round(new_r, 4),
                "n": new_n,
                "confidence_score": round(new_conf, 4),
                "evidence_source": new_doi,
                "doi_url": new_doi_url,
                "measured_pair": key,
                "source_passage": str(finding.get("source_passage") or new_note)[:240],
            }

            if key in weights_dict:
                prior = weights_dict[key]
                ledger = list(prior.get("study_ledger") or [])
                known_paper_ids: set[str] = set()
                if not ledger:
                    raw_pr = prior.get("correlation_coefficient_r")
                    raw_pn = prior.get("sample_size_total")
                    try:
                        prior_r = float(raw_pr) if raw_pr is not None else None
                        prior_n = int(raw_pn) if raw_pn is not None else None
                    except (ValueError, TypeError):
                        prior_r, prior_n = None, None

                    if prior_r is not None and -1.0 <= prior_r <= 1.0 and prior_n is not None and prior_n >= 10:
                        raw_pconf = prior.get("confidence_score")
                        try:
                            prior_conf = float(raw_pconf) if raw_pconf is not None else 0.80
                        except (ValueError, TypeError):
                            prior_conf = 0.80
                        p_src = str(prior.get("evidence_source", "") or "")
                        p_url = str(prior.get("doi_url", "") or "")
                        p_srcs = [str(s) for s in (prior.get("evidence_sources") or []) if s]
                        if p_src and p_src not in p_srcs:
                            p_srcs.insert(0, p_src)
                        p_uid = self._canonical_study_uid({
                            "behavioral_marker": marker,
                            "correlated_psychometric": psychometric,
                            "correlation_coefficient_r": prior_r,
                            "sample_size_n": prior_n,
                            "evidence_source": p_src,
                            "doi_url": p_url,
                            "agent_reasoning_note": prior.get("agent_reasoning_note", ""),
                        })
                        ledger.append({
                            "study_uid": p_uid,
                            "r": round(prior_r, 4),
                            "n": prior_n,
                            "confidence_score": round(prior_conf, 4),
                            "evidence_source": p_src,
                            "doi_url": p_url,
                            "known_sources": p_srcs,
                            "measured_pair": key,
                            "source_passage": str(prior.get("agent_reasoning_note", ""))[:240],
                        })

                seen_uids = {str(item.get("study_uid", "")).lower() for item in ledger}
                for item in ledger:
                    for src_candidate in [item.get("evidence_source"), item.get("doi_url"), *(item.get("known_sources") or [])]:
                        nid = self._normalize_paper_id(src_candidate)
                        if nid:
                            known_paper_ids.add(nid)
                for src_candidate in prior.get("evidence_sources") or []:
                    nid = self._normalize_paper_id(src_candidate)
                    if nid:
                        known_paper_ids.add(nid)

                is_duplicate = (
                    study_uid.lower() in seen_uids
                    or (bool(norm_doi) and norm_doi in known_paper_ids and str(finding.get("sample_id") or "") == "")
                )
                if is_duplicate:
                    duplicate_skipped_count += 1
                    continue

                if ledger:
                    ledger.append(study_entry)
                    recomputed = self._recompute_entry_from_ledger(
                        marker,
                        psychometric,
                        ledger,
                        is_reference_prior=False,
                        evidence_type="QUANTITATIVE_EXTRACTED",
                    )
                    recomputed["extracted_at"] = prior.get("extracted_at") or datetime.datetime.now(timezone.utc).isoformat()
                    weights_dict[key] = recomputed
                    updated_count += 1
                else:
                    # Existing incomplete prior lacked valid N; initialize clean ledger from verified study only
                    recomputed = self._recompute_entry_from_ledger(
                        marker,
                        psychometric,
                        [study_entry],
                        is_reference_prior=False,
                        evidence_type="QUANTITATIVE_EXTRACTED",
                    )
                    recomputed["extracted_at"] = datetime.datetime.now(timezone.utc).isoformat()
                    weights_dict[key] = recomputed
                    new_count += 1
            else:
                recomputed = self._recompute_entry_from_ledger(
                    marker,
                    psychometric,
                    [study_entry],
                    is_reference_prior=False,
                    evidence_type="QUANTITATIVE_EXTRACTED",
                )
                recomputed["extracted_at"] = datetime.datetime.now(timezone.utc).isoformat()
                weights_dict[key] = recomputed
                new_count += 1

        catalog["calibrated_weights"] = weights_dict
        from who.learn.research.benchmarks import CATALOG_SCHEMA_VERSION

        catalog["meta"] = {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "total_calibrated_markers": len(weights_dict),
            "skipped_qualitative_findings": skipped_qualitative_count,
            "duplicate_findings_skipped": duplicate_skipped_count,
            "last_synthesis_time": datetime.datetime.now(timezone.utc).isoformat(),
            "pooling_method": "Fisher-z inverse-variance pooling of effect sizes extracted from retrieved papers",
        }

        # 1. Save to global profiles/scientific_weights.json
        try:
            self.profiles_dir.mkdir(parents=True, exist_ok=True)
            with open(self.weights_file, "w", encoding="utf-8") as f:
                json.dump(catalog, f, indent=2)
            logger.info(f"Updated global scientific_weights.json ({new_count} new, {updated_count} Bayesian-calibrated).")
        except Exception as e:
            logger.debug(f"Could not persist global scientific_weights.json: {e}")

        # 2. Save to target-level learned_skills_dir if provided
        if self.output_dir:
            try:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                local_weights_file = self.output_dir / "scientific_weights.json"
                with open(local_weights_file, "w", encoding="utf-8") as f:
                    json.dump(catalog, f, indent=2)
                logger.info(f"Saved target-level scientific_weights.json to {local_weights_file}")
            except Exception as e:
                logger.debug(f"Could not persist local scientific_weights.json: {e}")

        return catalog

    def _load_current_weights(self) -> Dict[str, Any]:
        """Load current weights catalog from disk or return canonical benchmarks."""
        # Check target output dir first
        if self.output_dir and (self.output_dir / "scientific_weights.json").exists():
            try:
                with open(self.output_dir / "scientific_weights.json", "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        # Check global profiles/scientific_weights.json
        if self.weights_file.exists():
            try:
                with open(self.weights_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        return self._get_canonical_benchmark_catalog()
