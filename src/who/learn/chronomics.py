"""
Temporal circadian behavioral analysis.
Analyzes timestamps across corpus documents to compare discourse patterns
between daytime and nocturnal windows.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from who.utils.logger import get_logger

logger = get_logger("who.learn.chronomics")

# Standard Circadian Windows
CIRCADIAN_WINDOWS = {
    "NIGHT": (time(0, 0), time(4, 59, 59)),       # Deep night / cognitive fatigue
    "MORNING": (time(5, 0), time(8, 59, 59)),     # Awakening / morning transition
    "DAY": (time(9, 0), time(17, 59, 59)),        # Peak executive functioning
    "EVENING": (time(18, 0), time(23, 59, 59)),   # Post-work / decompression
}

# Multilingual Epistemic Lexicons (Turkish + English)
CERTAINTY_LEXICON = {
    # English
    "definitely", "certainly", "undoubtedly", "always", "never", "obvious", "obviously",
    "clear", "clearly", "absolute", "absolutely", "guaranteed", "indisputable", "unquestionable",
    # Turkish
    "kesinlikle", "asla", "suphesiz", "şüphesiz", "mutlaka", "apack", "apaçık", "tartismasiz",
    "tartışmasız", "hicbir", "hiçbir", "tamamen", "inkar", "edilemez", "asla", "katiyen"
}

TENTATIVE_LEXICON = {
    # English
    "likely", "plausible", "plausibly", "perhaps", "maybe", "possible", "possibly",
    "suggests", "probable", "might", "could", "seems", "contingent", "hypothesis",
    # Turkish
    "olasi", "olası", "muhtemel", "belki", "sanirim", "sanırım", "gorunuyor", "görünüyor",
    "isaret", "işaret", "varsayim", "varsayım", "plausibly", "ihtimal", "ihtimalle"
}

POSITIVE_LEXICON = {
    "great", "excellent", "constructive", "promising", "success", "valuable", "rational",
    "harika", "mukemmel", "mükemmel", "basarili", "başarılı", "faydali", "faydalı", "olumlu", "erdemli"
}

CRITICAL_LEXICON = {
    "flawed", "erroneous", "failure", "deceptive", "critical", "vulnerable", "concern", "problem",
    "hatali", "hatalı", "yanlis", "yanlış", "basarisiz", "başarısız", "kriz", "tehlike", "sorun", "çelişki"
}


class CognitiveChronomics:
    """Measures temporal circadian cognitive drift across target communication records."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir

    def extract_timestamp_segments(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract timestamped text segments from raw documents, headers, and chat logs.
        Never fabricates synthetic clock times for undated prose or relative VTT offsets.
        Each segment contains: {'text': str, 'timestamp': datetime, 'window': str}
        """
        segments: List[Dict[str, Any]] = []

        iso_pattern = re.compile(r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\b")
        date_header_pattern = re.compile(r"(?:\*\*Tarih:\*\*|\*\*Date:\*\*|Date:|Tarih:)\s*([^\n\r]+)", re.IGNORECASE)
        chat_ts_pattern = re.compile(r"(?:\[|\()(\d{1,4}[-/\.]\d{1,2}[-/\.]\d{1,4}[,\s]+(\d{1,2}:\d{2}(?::\d{2})?))(?:\s*[APap][Mm])?(?:\]|\))")
        vtt_time_pattern = re.compile(r"(\d{2}):(\d{2}):(\d{2})\.\d{3}\s*-->")

        for doc_idx, doc in enumerate(documents):
            content = re.sub(r"^---\s*\n.*?\n---\s*", "", doc.get("content", ""), flags=re.DOTALL)
            doc_ts = doc.get("timestamp") or doc.get("date")

            parsed_doc_dt: Optional[datetime] = None
            if doc_ts:
                parsed_doc_dt = self._parse_iso_or_custom(str(doc_ts), require_time=True)

            # Look for explicit clock-timed header date in content if doc timestamp is absent
            if not parsed_doc_dt:
                hdr_match = date_header_pattern.search(content)
                if hdr_match:
                    parsed_doc_dt = self._parse_iso_or_custom(hdr_match.group(1).strip(), require_time=True)

            lines = content.split("\n")
            line_segments_found = False
            in_interlocutor_block = False
            pending_vtt_offset: Optional[timedelta] = None
            pending_vtt_text_lines: List[str] = []

            def _flush_vtt_cue() -> None:
                nonlocal pending_vtt_offset, pending_vtt_text_lines, line_segments_found
                if pending_vtt_offset is not None and parsed_doc_dt is not None and pending_vtt_text_lines:
                    cue_dt = parsed_doc_dt + pending_vtt_offset
                    cue_text = " ".join(pending_vtt_text_lines).strip()
                    if len(cue_text) > 10:
                        win = self._assign_circadian_window(cue_dt.time())
                        segments.append({
                            "text": cue_text,
                            "timestamp": cue_dt,
                            "window": win,
                            "source_doc": doc.get("file_name", f"doc_{doc_idx}"),
                        })
                        line_segments_found = True
                pending_vtt_offset = None
                pending_vtt_text_lines = []

            for line in lines:
                line_str = line.strip()
                if not line_str:
                    _flush_vtt_cue()
                    continue

                upper_line = line_str.upper()
                if "[INTERLOCUTOR_CONTEXT]" in upper_line:
                    in_interlocutor_block = True
                    continue
                if "[TARGET_PRIMARY]" in upper_line:
                    in_interlocutor_block = False
                    line_str = re.sub(r"\[TARGET_PRIMARY\]:\s*", "", line_str, flags=re.IGNORECASE).strip()

                # 1. Chat line timestamp
                chat_match = chat_ts_pattern.search(line_str)
                if chat_match:
                    _flush_vtt_cue()
                    if in_interlocutor_block:
                        continue
                    ts_str = chat_match.group(1)
                    parsed_dt = self._parse_iso_or_custom(ts_str, require_time=True)
                    if parsed_dt:
                        clean_line = chat_ts_pattern.sub("", line_str).strip()
                        if len(clean_line) > 10:
                            win = self._assign_circadian_window(parsed_dt.time())
                            segments.append({
                                "text": clean_line,
                                "timestamp": parsed_dt,
                                "window": win,
                                "source_doc": doc.get("file_name", f"doc_{doc_idx}"),
                            })
                            line_segments_found = True
                            continue

                # 2. Inline ISO-8601 timestamp with clock time
                iso_match = iso_pattern.search(line_str)
                if iso_match:
                    _flush_vtt_cue()
                    if in_interlocutor_block:
                        continue
                    parsed_iso = self._parse_iso_or_custom(iso_match.group(1), require_time=True)
                    if parsed_iso:
                        clean_line = iso_pattern.sub("", line_str).lstrip(" :-|").strip()
                        if len(clean_line) > 10:
                            win = self._assign_circadian_window(parsed_iso.time())
                            segments.append({
                                "text": clean_line,
                                "timestamp": parsed_iso,
                                "window": win,
                                "source_doc": doc.get("file_name", f"doc_{doc_idx}"),
                            })
                            line_segments_found = True
                            continue

                # 3. VTT subtitle cue offset: ONLY valid when anchored to an absolute recording start datetime
                vtt_match = vtt_time_pattern.search(line_str)
                if vtt_match:
                    _flush_vtt_cue()
                    if parsed_doc_dt is not None:
                        hh, mm, ss = int(vtt_match.group(1)), int(vtt_match.group(2)), int(vtt_match.group(3))
                        pending_vtt_offset = timedelta(hours=hh, minutes=mm, seconds=ss)
                    continue

                if in_interlocutor_block:
                    continue

                if pending_vtt_offset is not None and parsed_doc_dt is not None:
                    if not line_str.isdigit() and not line_str.upper().startswith("WEBVTT"):
                        pending_vtt_text_lines.append(line_str)

            _flush_vtt_cue()

            # Document-level paragraphs: ONLY when document itself has an explicit clock timestamp
            if not line_segments_found and parsed_doc_dt is not None:
                win = self._assign_circadian_window(parsed_doc_dt.time())
                paragraphs = [p.strip() for p in content.split("\n\n") if len(p.strip()) > 30]
                for p in paragraphs:
                    if "[INTERLOCUTOR_CONTEXT]" in p.upper():
                        continue
                    p_clean = re.sub(r"\[TARGET_PRIMARY\]:\s*", "", p, flags=re.IGNORECASE).strip()
                    if len(p_clean) > 30:
                        segments.append({
                            "text": p_clean,
                            "timestamp": parsed_doc_dt,
                            "window": win,
                            "source_doc": doc.get("file_name", f"doc_{doc_idx}"),
                        })

        return segments

    def analyze_circadian_drift(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Execute full cognitive chronomics analysis comparing circadian windows.
        Calculates TTR, epistemic calibration, and sentiment divergence between Day and Night.
        """
        logger.info(f"Executing Cognitive Chronomics analysis across {len(documents)} documents.")
        segments = self.extract_timestamp_segments(documents)

        if not segments:
            return self._empty_chronomics_report()

        # Group texts by window
        windows_data: Dict[str, List[str]] = {w: [] for w in CIRCADIAN_WINDOWS.keys()}
        for seg in segments:
            win = seg.get("window", "DAY")
            if win in windows_data:
                windows_data[win].append(seg["text"])

        # Compute metrics per window
        metrics_by_window: Dict[str, Dict[str, Any]] = {}
        for win_name, texts in windows_data.items():
            metrics_by_window[win_name] = self._compute_window_metrics(texts)

        day_metrics = metrics_by_window["DAY"]
        night_metrics = metrics_by_window["NIGHT"]

        has_night_data = night_metrics["total_words"] >= 20
        has_day_data = day_metrics["total_words"] >= 20

        if has_night_data and has_day_data:
            day_epistemic = day_metrics["epistemic_calibration_ratio"]
            night_epistemic = night_metrics["epistemic_calibration_ratio"]
            epistemic_decay_pct = round(((day_epistemic - night_epistemic) / (day_epistemic or 1.0)) * 100, 1)

            day_ttr = day_metrics["type_token_ratio"]
            night_ttr = night_metrics["type_token_ratio"]
            lexical_shift_pct = round(((day_ttr - night_ttr) / (day_ttr or 1.0)) * 100, 1)

            day_crit = day_metrics["critical_density"]
            night_crit = night_metrics["critical_density"]
            critical_drift_pct = round(((night_crit - day_crit) / (day_crit or 1.0)) * 100, 1)

            timestamp_confidence = min(0.92, 0.50 + (len(segments) / 80.0) * 0.4)
            probabilistic_stmt = (
                f"Circadian Drift: Based on observed corpus timestamps, nocturnal epistemic calibration "
                f"({'decreases' if epistemic_decay_pct >= 0 else 'increases'} by {abs(epistemic_decay_pct)}% compared to daytime). "
                f"Lexical diversity (TTR) shifts by {abs(lexical_shift_pct)}% and critical tone density changes by "
                f"{abs(critical_drift_pct)}% (Confidence: {int(timestamp_confidence * 100)}%)."
            )
        else:
            epistemic_decay_pct = 0.0
            lexical_shift_pct = 0.0
            critical_drift_pct = 0.0
            timestamp_confidence = 0.0
            probabilistic_stmt = (
                "Circadian Drift: Insufficient nocturnal timestamped corpus (0–5h window < 20 words) "
                "to measure day-vs-night cognitive drift (Confidence: 0%)."
            )

        report = {
            "circadian_windows_analyzed": {
                "night_hours": "00:00 - 05:00",
                "morning_hours": "05:00 - 09:00",
                "day_hours": "09:00 - 18:00",
                "evening_hours": "18:00 - 24:00",
            },
            "sample_counts": {
                "total_segments_parsed": len(segments),
                "day_segments": len(windows_data["DAY"]),
                "night_segments": len(windows_data["NIGHT"]),
                "evening_segments": len(windows_data["EVENING"]),
                "morning_segments": len(windows_data["MORNING"]),
            },
            "metrics_by_window": metrics_by_window,
            "circadian_drift_summary": {
                "epistemic_filter_decay_pct": epistemic_decay_pct,
                "lexical_diversity_decay_pct": lexical_shift_pct,
                "critical_valence_increase_pct": critical_drift_pct,
                "confidence_score": round(timestamp_confidence, 2),
                "has_direct_night_corpus": has_night_data and has_day_data,
            },
            "probabilistic_statement": probabilistic_stmt,
        }

        # Persist report if output_dir provided
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_file = self.output_dir / "chronomics.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str, ensure_ascii=False)
            logger.info(f"Saved Cognitive Chronomics report to {out_file}")

        return report

    def _compute_window_metrics(self, texts: List[str]) -> Dict[str, Any]:
        """Compute lexical, epistemic, and emotional density for a specific text collection."""
        if not texts:
            return {
                "total_words": 0,
                "type_token_ratio": 0.0,
                "epistemic_calibration_ratio": 1.0,
                "certainty_density": 0.0,
                "tentative_density": 0.0,
                "positive_density": 0.0,
                "critical_density": 0.0,
            }

        combined = " ".join(texts).lower()
        words = re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ']+\b", combined)
        total_words = len(words)
        if total_words == 0:
            return {"total_words": 0, "type_token_ratio": 0.0, "epistemic_calibration_ratio": 1.0}

        unique_words = len(set(words))
        ttr = unique_words / total_words

        cert_count = sum(1 for w in words if w in CERTAINTY_LEXICON)
        tent_count = sum(1 for w in words if w in TENTATIVE_LEXICON)
        pos_count = sum(1 for w in words if w in POSITIVE_LEXICON)
        crit_count = sum(1 for w in words if w in CRITICAL_LEXICON)

        return {
            "total_words": total_words,
            "type_token_ratio": round(ttr, 3),
            "epistemic_calibration_ratio": round(tent_count / (cert_count or 1), 2),
            "certainty_density": round((cert_count / total_words) * 1000, 2),
            "tentative_density": round((tent_count / total_words) * 1000, 2),
            "positive_density": round((pos_count / total_words) * 1000, 2),
            "critical_density": round((crit_count / total_words) * 1000, 2),
        }

    def _assign_circadian_window(self, t: time) -> str:
        """Map a datetime time object to CIRCADIAN_WINDOWS."""
        for win, (start, end) in CIRCADIAN_WINDOWS.items():
            if start <= t <= end:
                return win
        return "DAY"

    def _parse_iso_or_custom(self, s: str, require_time: bool = False) -> Optional[datetime]:
        """Attempt to parse common date/time formats; optionally reject date-only strings lacking clock time."""
        s_clean = s.strip()
        s_clean = re.sub(r"^[\[\(]+|[\]\)]+$", "", s_clean).strip()
        # Trim timezone suffix (Z, +03:00) and fractional seconds if present for clean strptime matching
        s_no_tz = re.sub(r"(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})$", "", s_clean).strip()
        s_norm = re.sub(r",\s*", " ", s_no_tz)

        datetime_formats = [
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%d.%m.%Y %H:%M:%S",
            "%d.%m.%Y %H:%M",
            "%d/%m/%Y %H:%M:%S",
            "%d/%m/%Y %H:%M",
        ]
        date_only_formats = [
            "%Y-%m-%d",
            "%d.%m.%Y",
            "%d/%m/%Y",
        ]
        formats = datetime_formats if require_time else (datetime_formats + date_only_formats)
        for candidate in [s_norm, s_no_tz, s_clean]:
            for fmt in formats:
                try:
                    return datetime.strptime(candidate, fmt)
                except ValueError:
                    pass
        return None

    def _empty_chronomics_report(self) -> Dict[str, Any]:
        return {
            "circadian_windows_analyzed": {},
            "sample_counts": {"total_segments_parsed": 0},
            "circadian_drift_summary": {
                "epistemic_filter_decay_pct": 0.0,
                "lexical_diversity_decay_pct": 0.0,
                "critical_valence_increase_pct": 0.0,
                "confidence_score": 0.0,
                "has_direct_night_corpus": False,
            },
            "probabilistic_statement": "Insufficient timestamped data to perform circadian drift analysis.",
        }
