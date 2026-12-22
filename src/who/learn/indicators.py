"""
The text indicators from `learn`, in plain words. An indicator without enough data says so and shows no number.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

NOT_ENOUGH = "not enough data"


def _per_k(value: Any) -> str:
    return f"{float(value or 0.0):g}"


def indicator_rows(features: Dict[str, Any], graph_metrics: Optional[Dict[str, Any]] = None) -> List[Tuple[str, str]]:
    """(name, value) pairs; every value is a count from the texts or "not enough data"."""
    rows: List[Tuple[str, str]] = []

    manip = features.get("epistemic_manipulation_index") or {}
    rows.append((
        "Absolute statements",
        f"{_per_k(manip.get('dogmatic_density_per_k'))} absolute words and {_per_k(manip.get('evidence_density_per_k'))} "
        "words that point to evidence, per 1000 words"
        if manip.get("sufficient_signal") else NOT_ENOUGH,
    ))

    loss = features.get("loss_aversion_index") or {}
    rows.append((
        "Words about loss and gain",
        f"{loss.get('loss_hits', 0)} about losing, {loss.get('gain_hits', 0)} about gaining"
        if loss.get("sufficient_signal") else NOT_ENOUGH,
    ))

    pref = features.get("stated_vs_revealed_preference") or {}
    stated, done = int(pref.get("stated_sample_count") or 0), int(pref.get("revealed_sample_count") or 0)
    rows.append((
        "Stated views and reported actions",
        f"{stated} stated view(s), {done} reported action(s)" if stated and done else NOT_ENOUGH,
    ))

    caps = features.get("caps_contextual_matrix") or {}
    seen = int(caps.get("observed_contexts_count") or 0)
    rows.append((
        "Kinds of situation",
        f"{seen} kinds of situation in {caps.get('classified_sentences_count', 0)} sentence(s)" if seen >= 2 else NOT_ENOUGH,
    ))

    chron = features.get("chronomics") or {}
    stamped = int((chron.get("sample_counts") or {}).get("total_segments_parsed") or 0)
    rows.append((
        "Time of day",
        f"{stamped} passage(s) with a time" if stamped and (chron.get("circadian_drift_summary") or {}).get("has_direct_night_corpus")
        else f"{NOT_ENOUGH} (texts need times of day, day and night)",
    ))

    if graph_metrics is not None:
        clusters = (graph_metrics.get("cognitive_dissonance") or {}).get("dissonance_clusters") or []
        relations = int(graph_metrics.get("total_relationships") or 0)
        if clusters:
            groups = "; ".join(" / ".join(c.get("concepts", [])[:3]) for c in clusters[:3])
            rows.append(("Conflicting statements", f"{len(clusters)} group(s) of related ideas with conflicting statements: {groups}"))
        else:
            rows.append(("Conflicting statements", f"none found among {relations} relation(s) between ideas"))

    pub = features.get("public_vs_private_divergence") or {}
    if pub.get("available"):
        rows.append((
            "Public and private texts",
            f"{pub.get('public_word_count', 0)} public words, {pub.get('private_word_count', 0)} private words",
        ))
    return rows


def own_word_count(raw_data_dir: Path) -> Tuple[int, int]:
    """Words of the person's own text in raw_data/ (other speakers and context files left out), and the sources."""
    from who.learn.feature_extractor import FeatureExtractor
    from who.utils.provenance import is_excluded_non_primary_corpus_file, parse_yaml_frontmatter_and_body

    words = sources = 0
    raw_data_dir = Path(raw_data_dir)
    if not raw_data_dir.exists():
        return 0, 0
    for path in sorted([*raw_data_dir.glob("*.md"), *raw_data_dir.glob("*.txt")]):
        try:
            text = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if not text or is_excluded_non_primary_corpus_file(path.name, parse_yaml_frontmatter_and_body(text)[0])[0]:
            continue
        found = len(FeatureExtractor._extract_target_body(text, source_id=path.name).split())
        words += found
        sources += bool(found)
    return words, sources


# Fields with a percentage, a label from a threshold or an interval around a guessed value. Profile files, the SDK
# and MCP leave them out; the counts they were made from stay.
UNMEASURED_FIELDS = frozenset({
    "score_pct", "probabilistic_statement", "tier", "credible_interval_95", "evidence_density_tier",
    "uncertainty_margin", "theory", "summary_statement",
})


def without_unmeasured(value: Any) -> Any:
    """A copy of `value` without UNMEASURED_FIELDS and without any text that contains a percentage."""
    if isinstance(value, dict):
        return {
            k: without_unmeasured(v)
            for k, v in value.items()
            if k not in UNMEASURED_FIELDS and not (isinstance(v, str) and "%" in v)
        }
    if isinstance(value, list):
        return [without_unmeasured(v) for v in value if not (isinstance(v, str) and "%" in v)]
    return value
