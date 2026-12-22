"""
`who-twin psych-insights`: counts from the person's own texts, the reference literature that was retrieved, and,
with an AI provider, a short written report that may cite only that literature.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from who.config import ProviderCallError, call_llm
from who.engine.provider_gate import provider_missing
from who.harvest.social_context_ingestor import load_cultural_signals
from who.learn.indicators import NOT_ENOUGH, indicator_rows
from who.learn.research.benchmarks import RETRACTED_CATALOG_DOIS, THEORETICAL_BACKGROUND, upgrade_weights
from who.learn.skill_synthesizer import writing_style
from who.utils.logger import get_logger

logger = get_logger("who.engine.psych_insights")


class PsychInsights:
    """Text counts plus retrieved literature; a written report only with an AI provider."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs

    def generate_report(self) -> Dict[str, Any]:
        """Build the report. Without an AI provider it holds the counts and the literature, and no written text."""
        logger.info(f"Generating behavioral insight report for {self.target_name}")

        # 1. Load academic literature & calibrated scientific weights
        lit_file = self.dirs.learned_skills_dir / "retrieved_academic_literature.json"
        literature = []
        if lit_file.exists():
            try:
                with open(lit_file, "r", encoding="utf-8") as f:
                    literature = json.load(f)
            except Exception:
                pass
        if not isinstance(literature, list):
            literature = []
        # Older runs padded this file with reference "priors" whose r/N were not in the cited papers.
        # Only genuinely retrieved records are shown or allowed as citations.
        literature = [
            lit for lit in literature
            if isinstance(lit, dict)
            and not lit.get("is_reference_prior")
            and lit.get("evidence_type") != "REFERENCE_BASELINE_PRIOR"
            and not any(bad in json.dumps(lit, ensure_ascii=False) for bad in RETRACTED_CATALOG_DOIS)
        ]

        # Load scientific weights (dynamically calibrated by Autonomous Academic Research Agent)
        weights_file = self.dirs.learned_skills_dir / "scientific_weights.json"
        global_weights_file = (
            self.dirs.base_dir.parent / "scientific_weights.json"
            if hasattr(self.dirs, "base_dir")
            else Path("profiles/scientific_weights.json")
        )

        scientific_weights_catalog: Dict[str, Any] = {}
        if weights_file.exists():
            try:
                with open(weights_file, "r", encoding="utf-8") as f:
                    scientific_weights_catalog = json.load(f)
            except Exception:
                pass
        elif global_weights_file.exists():
            try:
                with open(global_weights_file, "r", encoding="utf-8") as f:
                    scientific_weights_catalog = json.load(f)
            except Exception:
                pass

        calibrated_weights = scientific_weights_catalog.get("calibrated_weights", {}) or {}
        if calibrated_weights:
            # Stores written before 1.5.2 carry reference priors with numbers the cited papers never
            # reported; read them through the verified catalog instead (the file itself is not changed).
            calibrated_weights = upgrade_weights(
                calibrated_weights, (scientific_weights_catalog.get("meta") or {}).get("schema_version")
            )
        agent_reasoning_items = []
        for key, w in calibrated_weights.items():
            if len(agent_reasoning_items) >= 5:
                break
            if not isinstance(w, dict):
                continue
            blob = json.dumps(w, ensure_ascii=False)
            if any(bad in blob for bad in RETRACTED_CATALOG_DOIS):
                # Stale entry from an older weights store; its numbers were never in the cited paper.
                continue
            marker = w.get("behavioral_marker", "")
            trait = w.get("correlated_psychometric", "")
            raw_r = w.get("correlation_coefficient_r")
            raw_n = w.get("sample_size_total")
            raw_conf = w.get("confidence_score")
            evidence_type = w.get("evidence_type", THEORETICAL_BACKGROUND)
            legacy_prior = evidence_type == "REFERENCE_BASELINE_PRIOR"
            # Only verified published effects and effects extracted from retrieved papers carry numbers.
            show_numbers = raw_r is not None and not legacy_prior
            doi = w.get("evidence_source", "")
            doi_url = w.get("doi_url") or (f"https://doi.org/{doi.replace('DOI:', '')}" if doi.startswith("DOI:") else "")

            agent_reasoning_items.append({
                "marker": marker,
                "trait": trait,
                "r": raw_r if show_numbers else None,
                "ci_95": w.get("correlation_ci_95") if show_numbers else None,
                "confidence_pct": int(float(raw_conf) * 100) if (show_numbers and raw_conf is not None) else None,
                "doi": doi,
                "doi_url": doi_url,
                "citation": w.get("citation", ""),
                "evidence_sources": [str(x) for x in (w.get("evidence_sources") or []) if x],
                "sample_size": raw_n if show_numbers else None,
                "evidence_type": THEORETICAL_BACKGROUND if legacy_prior else evidence_type,
                "note": w.get("agent_reasoning_note", "") if not legacy_prior else "",
            })

        # 2. What the texts show: counts from learn and build-vault, or "not enough data".
        features = _load_json(self.dirs.learned_skills_dir / "features.json")
        graph_metrics_file = self.dirs.vault_dir / "graph_metrics.json"
        graph_metrics = _load_json(graph_metrics_file)
        pub_priv = features.get("public_vs_private_divergence", {})
        cultural_signals = load_cultural_signals(self.dirs.vault_dir)
        quotes = _load_json(self.dirs.vault_dir / "character.json").get("postExamples", []) or []

        rows = dict(indicator_rows(features, graph_metrics if graph_metrics_file.exists() else None))
        chronomics_stmt = f"Time of day: {rows.get('Time of day', NOT_ENOUGH)}"
        manipulation_stmt = f"Absolute statements: {rows.get('Absolute statements', NOT_ENOUGH)}"
        if not graph_metrics_file.exists():
            dissonance_stmt = "Conflicting statements: not computed yet (run 'who-twin build-vault')."
        else:
            dissonance_stmt = f"Conflicting statements: {rows.get('Conflicting statements', NOT_ENOUGH)}"
        public_vs_private_stmt = (
            f"Public and private texts: {rows['Public and private texts']}"
            if "Public and private texts" in rows
            else "Public and private texts: not enough data (needs both public posts and private conversations)."
        )
        style, style_note = writing_style(features)
        indicators_md = "\n".join(
            [f"- **Writing style:** {style or style_note}"] + [f"- **{name}:** {value}" for name, value in rows.items()]
        )

        literature_md = ""
        if agent_reasoning_items:
            notes_lines = []
            for it in agent_reasoning_items:
                if it["r"] is not None:
                    ci = it.get("ci_95")
                    n_txt = f", N={it['sample_size']}" if it.get("sample_size") is not None else ""
                    ci_txt = f", 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
                    effect = f"Published effect: `r={float(it['r']):.2f}{ci_txt}{n_txt}`"
                else:
                    effect = "No verified effect size (theoretical basis only)"
                source = it.get("citation") or it["doi"]
                line = (
                    f"- **{it['marker']}** -> **{it['trait']}** ({effect}; Tier: `{it['evidence_type']}`)\n"
                    f"  * **Source:** {source} [{it['doi']}]({it['doi_url']})"
                )
                if it.get("note"):
                    line += f"\n  * {it['note']}"
                notes_lines.append(line)
            literature_md = (
                "\n\n### Reference Literature (theoretical background)\n"
                "These papers are about people in general. They do not describe this person.\n"
                + "\n".join(notes_lines) + "\n"
            )

        cultural_md = ""
        if cultural_signals and (
            cultural_signals.get("playlists") or cultural_signals.get("top_artists")
            or cultural_signals.get("visual_showcase_observations")
        ):
            artists_str = ", ".join(
                a.get("name", "") for a in cultural_signals.get("top_artists", [])[:5] if a.get("name")
            ) or "none"
            themes_str = ", ".join(str(t) for t in cultural_signals.get("cultural_themes", [])[:6]) or "none"
            cultural_md = (
                "\n\n### Music and pictures (context only)\n"
                f"- **Artists:** {artists_str}\n- **Themes:** {themes_str}\n"
            )

        header = (
            f"# Text report: {self.target_name}\n\n"
            "Counts from the person's own texts. They describe the texts, not the person's character.\n\n"
            f"## What the texts show\n{indicators_md}\n"
        )

        if provider_missing():
            written = "\n_A written report needs an AI provider; the counts above are all who?? can show without one._\n"
            removed_items = 0
        else:
            system_prompt = (
                f"You write a short report on the texts of {self.target_name}.\n"
                "RULES:\n"
                "- Base every statement on the person's quotes and the counts given; cite quotes when you use them.\n"
                "- Cite only the papers listed in the prompt, and give a statistic only if that exact value is listed.\n"
                "- If no literature is listed, write 'No retrieved literature is available for this profile.'\n"
                "- Do not diagnose the person or describe their character as fixed.\n"
                "- Do not give percentages or scores of certainty.\n"
                "- Where a count says 'not enough data', say that the texts do not show it."
            )
            user_prompt = (
                f"COUNTS FROM THE TEXTS:\n{indicators_md}\n"
                f"QUOTES: {json.dumps(quotes[:4], ensure_ascii=False)}\n\n"
                f"REFERENCE LITERATURE (r/N present only where the cited paper reports them):\n"
                f"{json.dumps(agent_reasoning_items, indent=2)}\n\n"
                f"RETRIEVED LITERATURE:\n{json.dumps(literature[:4])}\n\n"
                "Write: 1. What the texts are about (with quotes). 2. What the counts show and what they cannot show. "
                "3. How the listed literature relates to these counts."
            )
            try:
                written = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.2, fallback=False)
            except ProviderCallError as exc:
                written = f"_{exc} No written report._"
            written, removed_items = _strip_unverified_scholarship(written, agent_reasoning_items, literature)
            if removed_items:
                logger.warning(f"Removed {removed_items} unverified statistic(s)/citation(s) from the generated report.")
            written = f"\n## Written report (by the AI model)\n{written}\n"

        report_content = header + written + literature_md + cultural_md

        # Deprecated: an amount of input, not the chance of being right. Not shown; removed in 2.0.
        has_any_evidence = bool(quotes or features or literature or graph_metrics)
        if not has_any_evidence:
            report_confidence = 0.0
            evidence_status = "INSUFFICIENT_DATA"
        else:
            quote_part = min(0.35, len(quotes) * 0.12)
            word_cnt = float(features.get("corpus_stats", {}).get("total_words", 0)) if features else 0.0
            feat_part = min(0.25, (word_cnt / 150.0) * 0.25) if features else 0.0
            lit_part = min(0.20, len(literature) * 0.07)
            graph_part = 0.15 if graph_metrics else 0.0
            report_confidence = round(min(0.92, quote_part + feat_part + lit_part + graph_part), 2)
            evidence_status = "EVIDENCE_GROUNDED"

        return {
            "target_name": self.target_name,
            "report_markdown": report_content,
            "indicators": rows,
            "academic_citations": [lit.get("doi_or_url") for lit in literature[:4]],
            "observed_quotes_cited": quotes[:3],
            "chronomics_statement": chronomics_stmt,
            "dissonance_statement": dissonance_stmt,
            "manipulation_statement": manipulation_stmt,
            "public_vs_private_divergence": pub_priv,
            "public_vs_private_statement": public_vs_private_stmt,
            "cultural_signals": cultural_signals,
            "scientific_weights": _displayable_weights(calibrated_weights),
            "agent_reasoning_items": agent_reasoning_items,
            "evidence_status": evidence_status,
            "confidence_score": report_confidence,
            "unverified_items_removed": removed_items,
        }


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _displayable_weights(calibrated_weights: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Weights safe to show: retracted-DOI entries dropped, numbers kept only where they are verified."""
    out: List[Dict[str, Any]] = []
    for w in calibrated_weights.values():
        if not isinstance(w, dict):
            continue
        if any(bad in json.dumps(w, ensure_ascii=False) for bad in RETRACTED_CATALOG_DOIS):
            continue
        item = dict(w)
        if item.get("evidence_type") == "REFERENCE_BASELINE_PRIOR":
            # Legacy prior from an old weights store: its numbers were never in the cited paper.
            item.update({
                "correlation_coefficient_r": None,
                "sample_size_total": None,
                "confidence_score": None,
                "agent_reasoning_note": "",
                "evidence_type": THEORETICAL_BACKGROUND,
            })
        out.append(item)
    return out


_R_VALUE_RE = re.compile(r"\$?\s*\br\s*=\s*\$?\s*(-?\d*\.\d+)\s*\$?")
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\)\]\"'>,;]+", re.IGNORECASE)


def _strip_unverified_scholarship(
    text: str,
    weight_items: List[Dict[str, Any]],
    literature: List[Dict[str, Any]],
) -> Tuple[str, int]:
    """
    Remove correlation coefficients and DOIs that do not come from retrieved literature / calibrated weights.
    The report may only repeat statistics and citations the research pipeline actually retrieved.
    """
    allowed_r = set()
    allowed_doi = set()
    for it in weight_items:
        if isinstance(it.get("r"), (int, float)):
            allowed_r.add(round(float(it["r"]), 2))
        for key in ("doi", "doi_url", "evidence_sources"):
            for m in _DOI_RE.findall(str(it.get(key) or "")):
                allowed_doi.add(m.lower().rstrip("."))
    for lit in literature:
        blob = json.dumps(lit, ensure_ascii=False)
        for m in _DOI_RE.findall(blob):
            allowed_doi.add(m.lower().rstrip("."))
        for key in ("correlation_coefficient_r", "r", "effect_size_r"):
            val = lit.get(key) if isinstance(lit, dict) else None
            if isinstance(val, (int, float)):
                allowed_r.add(round(float(val), 2))

    removed = 0

    def _r_sub(m: "re.Match[str]") -> str:
        nonlocal removed
        try:
            val = round(float(m.group(1)), 2)
        except ValueError:
            return m.group(0)
        if val in allowed_r:
            return m.group(0)
        removed += 1
        return "[unverified statistic removed]"

    def _doi_sub(m: "re.Match[str]") -> str:
        nonlocal removed
        if m.group(0).lower().rstrip(".") in allowed_doi:
            return m.group(0)
        removed += 1
        return "[unverified citation removed]"

    text = _R_VALUE_RE.sub(_r_sub, text)
    text = _DOI_RE.sub(_doi_sub, text)
    return text, removed
