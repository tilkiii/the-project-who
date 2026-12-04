"""
Feed monitor and cognitive anomaly detection.
Scans external feeds (RSS, articles, posts) to detect linguistic shifts,
circadian timing patterns, and unhedged assertions.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
from zoneinfo import ZoneInfo

from who import __version__
from who.learn.chronomics import CognitiveChronomics
from who.learn.feature_extractor import FeatureExtractor
from who.utils.entity_validator import is_strict_entity_match
from who.utils.logger import get_logger
from who.utils.provenance import normalize_authorship_mode
from who.utils.text_cleaner import clean_text

logger = get_logger("who.harvest.monitor")

_NON_PRIMARY_SPEAKERS = {
    "THIRD_PARTY_CONTEXT",
    "THIRD_PARTY_NARRATIVE",
    "INTERLOCUTOR_CONTEXT",
    "ATTRIBUTION_UNKNOWN",
    "BIBLIOGRAPHIC_CONTEXT",
    "CANDIDATE_CONTEXT",
}


class LiveMonitor:
    """Monitors live digital footprints and detects verifiable temporal and epistemic anomalies."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.history_file = self.dirs.raw_data_dir / "monitored_feed_history.json"
        self.alerts_file = self.dirs.vault_dir / "monitoring_alerts.json"
        self.last_skipped_unverified_count = 0

    def load_feed_history(self) -> Dict[str, Any]:
        """Load history of previously processed feed items to prevent duplicate processing."""
        if self.history_file.exists():
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"processed_hashes": [], "last_scan": None, "total_scanned": 0}

    def save_feed_history(self, history: Dict[str, Any]) -> None:
        """Persist feed history to target raw data directory."""
        self.dirs.raw_data_dir.mkdir(parents=True, exist_ok=True)
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    def fetch_live_feed(
        self,
        urls: List[str],
        authorship: str = "auto",
        source_timezone: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch and parse live content from RSS feeds or web URLs without fabricating publication times."""
        eff_auth = normalize_authorship_mode(authorship)
        fetched_items: List[Dict[str, Any]] = []

        for url in urls:
            logger.info(f"Scanning live endpoint: {url}")
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": f"who-OSINT-Engine/{__version__} (+https://github.com/tilkiii/the-project-who)"},
                )
                with urllib.request.urlopen(req, timeout=10) as response:
                    raw_bytes = response.read()
                    text_content = raw_bytes.decode("utf-8", errors="replace")

                # Basic XML / RSS detection
                if "<rss" in text_content.lower() or "<feed" in text_content.lower():
                    items = self._parse_rss_feed(
                        text_content,
                        url,
                        authorship=eff_auth,
                        source_timezone=source_timezone,
                    )
                    fetched_items.extend(items)
                else:
                    cleaned = clean_text(text_content)
                    if len(cleaned) > 80:
                        fetched_items.append({
                            "title": f"Live Capture: {url}",
                            "content": cleaned[:4000],
                            "url": url,
                            "published_at": None,
                            "timestamp": None,
                            "retrieved_at": datetime.now(timezone.utc).isoformat(),
                            "source_timezone": source_timezone,
                            "timezone_basis": "author_timezone" if source_timezone else None,
                            "authorship_verified": (eff_auth == "self"),
                            "source_type": "live_web_capture",
                        })
            except Exception as e:
                logger.warning(f"Failed to fetch live source {url}: {e}")

        return fetched_items

    def _parse_rss_feed(
        self,
        xml_text: str,
        source_url: str,
        *,
        authorship: str = "auto",
        source_timezone: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extract titles, descriptions, explicit publication timestamps, and authors from RSS/Atom XML."""
        items: List[Dict[str, Any]] = []
        item_blocks = re.findall(r"<item>(.*?)</item>", xml_text, re.DOTALL | re.IGNORECASE)
        if not item_blocks:
            item_blocks = re.findall(r"<entry>(.*?)</entry>", xml_text, re.DOTALL | re.IGNORECASE)

        now_iso = datetime.now(timezone.utc).isoformat()
        for block in item_blocks:
            title_m = re.search(r"<title>(.*?)</title>", block, re.DOTALL | re.IGNORECASE)
            desc_m = re.search(r"<description>(.*?)</description>", block, re.DOTALL | re.IGNORECASE) or re.search(r"<content.*?>(.*?)</content>", block, re.DOTALL | re.IGNORECASE)
            date_m = (
                re.search(r"<pubDate>(.*?)</pubDate>", block, re.DOTALL | re.IGNORECASE)
                or re.search(r"<published>(.*?)</published>", block, re.DOTALL | re.IGNORECASE)
                or re.search(r"<updated>(.*?)</updated>", block, re.DOTALL | re.IGNORECASE)
            )
            link_m = re.search(r"<link>(.*?)</link>", block, re.DOTALL | re.IGNORECASE)
            creator_m = re.search(
                r"<(?:dc:creator|author)>(?:\s*<name>)?(.*?)(?:</name>\s*)?</(?:dc:creator|author)>",
                block,
                re.DOTALL | re.IGNORECASE,
            )

            title = clean_text(re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", title_m.group(1))) if title_m else "Untitled"
            desc = clean_text(re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", desc_m.group(1))) if desc_m else ""
            ts = date_m.group(1).strip() if date_m and date_m.group(1).strip() else None
            link = link_m.group(1).strip() if link_m else source_url
            item_author = (
                clean_text(re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", creator_m.group(1)))
                if creator_m and creator_m.group(1).strip()
                else ""
            )
            author_verified = (authorship == "self") or (
                bool(item_author) and is_strict_entity_match(self.target_name, item_author)[0]
            )

            content_text = f"{title}\n\n{desc}".strip()
            if len(content_text) > 40:
                items.append({
                    "title": title,
                    "content": content_text,
                    "url": link,
                    "published_at": ts,
                    "timestamp": ts,
                    "retrieved_at": now_iso,
                    "source_timezone": source_timezone,
                    "timezone_basis": "author_timezone" if source_timezone else None,
                    "item_author": item_author,
                    "authorship_verified": author_verified,
                    "source_type": "rss_feed_item",
                })

        return items

    @staticmethod
    def _resolve_local_publish_hour(item: Dict[str, Any]) -> Tuple[Optional[datetime], str]:
        """
        Resolve verified source local clock time for nocturnal comparison.
        Returns (None, reason) for missing timestamps, date-only strings, or bare UTC without local timezone.
        """
        pub_raw = item.get("published_at") if "published_at" in item else item.get("timestamp")
        if not pub_raw or not str(pub_raw).strip():
            return None, "missing_published_at"

        raw_s = str(pub_raw).strip()
        if not re.search(r"\b\d{1,2}:\d{2}\b", raw_s):
            return None, "date_only_no_clock_time"

        dt: Optional[datetime] = None
        iso_cand = re.sub(r"[zZ]$", "+00:00", raw_s)
        try:
            dt = datetime.fromisoformat(iso_cand)
        except ValueError:
            try:
                dt = parsedate_to_datetime(raw_s)
            except Exception:
                dt = CognitiveChronomics()._parse_iso_or_custom(raw_s, require_time=True)

        if dt is None:
            return None, "unparseable_published_at"

        tz_name = str(item.get("source_timezone") or "").strip()
        tz_basis = str(item.get("timezone_basis") or "").strip()
        allowed_bases = {"local_offset", "author_timezone", "simulated_local"}

        if dt.tzinfo is not None:
            offset = dt.utcoffset()
            if tz_name:
                try:
                    return dt.astimezone(ZoneInfo(tz_name)), "author_timezone"
                except Exception:
                    return None, "unknown_local_timezone"
            if tz_basis in allowed_bases or (offset is not None and offset != timedelta(0)):
                return dt, (tz_basis or "local_offset")
            return None, "unknown_local_timezone"

        if tz_name or tz_basis in allowed_bases:
            return dt, (tz_basis or "author_timezone")
        return None, "unknown_local_timezone"

    def detect_anomalies(self, items: List[Dict[str, Any]], ignore_history: bool = False) -> List[Dict[str, Any]]:
        """
        Compare verified target-authored live items against learned baseline:
        1. Nocturnal Local Timestamp: Explicit published_at + verified local clock hour in [00:00, 05:00).
        2. Dogmatic Surge: High absolutist / manipulation language exceeding baseline.
        3. Sudden Epistemic Certainty Collapse.
        """
        history = self.load_feed_history()
        processed_hashes = set(history.get("processed_hashes", []))

        # Load baseline features
        features_file = self.dirs.learned_skills_dir / "features.json"
        baseline_features = {}
        if features_file.exists():
            try:
                with open(features_file, "r", encoding="utf-8") as f:
                    baseline_features = json.load(f)
            except Exception:
                pass

        baseline_manip_block = baseline_features.get("epistemic_manipulation_index", {})
        baseline_manip = float(baseline_manip_block.get("dogmatic_density_per_k", baseline_manip_block.get("dogmatic_density", 0.5)))
        baseline_cal = baseline_features.get("epistemic_markers", {}).get("epistemic_calibration_ratio", 1.0)

        fe = FeatureExtractor()
        anomalies: List[Dict[str, Any]] = []
        skipped_unverified = 0

        for item in items:
            if item.get("authorship_verified") is False or str(item.get("speaker") or "").upper() in _NON_PRIMARY_SPEAKERS:
                skipped_unverified += 1
                continue

            raw_content = item.get("content", "")
            item_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()
            if not ignore_history and item_hash in processed_hashes:
                continue

            processed_hashes.add(item_hash)

            doc_feats = fe.extract_features([raw_content])
            epistemic = doc_feats.get("epistemic_markers", {})
            manip = doc_feats.get("epistemic_manipulation_index", {})
            item_dogmatic = float(manip.get("dogmatic_density_per_k", manip.get("dogmatic_density", 0.0)))
            item_cal = epistemic.get("epistemic_calibration_ratio", 1.0)

            local_dt, tz_basis_or_reason = self._resolve_local_publish_hour(item)
            is_nocturnal = bool(local_dt is not None and 0 <= local_dt.hour < 5)

            detected_triggers = []

            if is_nocturnal and local_dt is not None:
                detected_triggers.append({
                    "type": "CIRCADIAN_NOCTURNAL_SPIKE",
                    "severity": "MEDIUM",
                    "detail": (
                        f"Content was published during source local nocturnal hours ({local_dt.strftime('%H:%M')}, "
                        f"basis: {tz_basis_or_reason}); compare against target's historical timestamp distribution "
                        "before inferring behavioral change."
                    ),
                })

            # 2. Dogmatic / Rhetorical Surge Anomaly
            if item_dogmatic > (baseline_manip * 1.5) and item_dogmatic > 1.2:
                detected_triggers.append({
                    "type": "DOGMATISM_SURGE",
                    "severity": "HIGH",
                    "detail": f"Observed dogmatic density ({item_dogmatic:.2f}) is significantly elevated above target baseline ({baseline_manip:.2f}).",
                })

            # 3. Sudden Epistemic Certainty Collapse
            if item_cal < 0.4 and baseline_cal > 1.2:
                detected_triggers.append({
                    "type": "EPISTEMIC_DOUBT_COLLAPSE",
                    "severity": "MEDIUM",
                    "detail": f"Calibration dropped to {item_cal:.2f} (baseline: {baseline_cal:.2f}), reflecting sudden cessation of uncertainty qualifiers.",
                })

            if detected_triggers:
                anomaly_entry = {
                    "item_title": item.get("title", "Untitled"),
                    "item_url": item.get("url", ""),
                    "published_at": item.get("published_at", item.get("timestamp")),
                    "timezone_resolution": tz_basis_or_reason,
                    "triggers": detected_triggers,
                    "observed_metrics": {
                        "dogmatic_density": item_dogmatic,
                        "epistemic_calibration": item_cal,
                        "is_nocturnal": is_nocturnal,
                    },
                    "content_snippet": raw_content[:250] + "...",
                    "detected_at": datetime.now(timezone.utc).isoformat(),
                }
                anomalies.append(anomaly_entry)

        self.last_skipped_unverified_count = skipped_unverified

        # Update history
        history["processed_hashes"] = list(processed_hashes)
        history["last_scan"] = datetime.now(timezone.utc).isoformat()
        history["total_scanned"] = len(processed_hashes)
        self.save_feed_history(history)

        # Save active alerts
        if anomalies:
            self._save_alerts(anomalies)

        return anomalies

    def _save_alerts(self, new_anomalies: List[Dict[str, Any]]) -> None:
        """Append or update active monitoring alerts in target vault."""
        existing_alerts = []
        if self.alerts_file.exists():
            try:
                with open(self.alerts_file, "r", encoding="utf-8") as f:
                    existing_alerts = json.load(f)
            except Exception:
                pass

        all_alerts = new_anomalies + existing_alerts
        self.dirs.vault_dir.mkdir(parents=True, exist_ok=True)
        with open(self.alerts_file, "w", encoding="utf-8") as f:
            json.dump(all_alerts[:50], f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(new_anomalies)} new anomaly alerts to {self.alerts_file}")

    def analyze_temporal_drift(self, items: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Analyze longitudinal cognitive and epistemic drift for verified target-authored items.
        Excludes items whose authorship is unverified or marked as non-primary context.
        """
        from who.learn.drift_detector import TemporalDriftDetector

        detector = TemporalDriftDetector(self.target_name, self.dirs)
        if items is not None:
            verified_items = [
                it for it in items
                if it.get("authorship_verified") is not False
                and str(it.get("speaker") or "").upper() not in _NON_PRIMARY_SPEAKERS
            ]
            if not verified_items:
                return {
                    "verdict": "INSUFFICIENT_VERIFIED_AUTHORSHIP",
                    "verdict_description": "No verified target-authored live items available for personal drift comparison.",
                    "concept_stability_pct": None,
                    "metrics_delta": {},
                    "conceptual_shifts": {},
                    "verified_items_count": 0,
                    "excluded_unverified_items_count": len(items),
                }
            res = detector.detect_drift(new_documents=verified_items)
            res["verified_items_count"] = len(verified_items)
            res["excluded_unverified_items_count"] = len(items) - len(verified_items)
            return res

        return detector.detect_drift(new_documents=None)
