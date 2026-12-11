"""
Built-in reference catalog: verified theoretical background for the behavioral markers.

Every reference below was checked against Crossref (authors, title, journal, year, DOI).
Only one entry carries a numeric effect size, because only that one is reported in the
cited paper exactly as stated here (Tackman et al., 2019). All other entries are
theoretical background: they explain why a marker is measured, but they do not supply
a correlation, sample size or confidence value, so those fields are None.

The numeric thresholds who?? applies to marker scores are its own heuristics; they are
not taken from these papers.
"""

from __future__ import annotations

from typing import Any, Dict, List

CATALOG_SCHEMA_VERSION = "2.0.0"

#: evidence_type for references that justify a marker but report no usable effect size.
THEORETICAL_BACKGROUND = "THEORETICAL_BACKGROUND_NO_EFFECT_SIZE"
#: evidence_type for an effect size stated exactly as reported in the cited paper.
VERIFIED_PUBLISHED_EFFECT = "VERIFIED_PUBLISHED_EFFECT"

#: DOIs that earlier releases attached to statistics the cited papers do not contain,
#: or that could not be verified at all. They must never be shown again.
RETRACTED_CATALOG_DOIS = frozenset({
    "10.1016/j.chb.2024.108123",
    "10.1037/xge0000451",
    "10.1016/j.smrv.2023.101824",
    "10.1016/j.cogsys.2021.04.002",
    "10.1016/j.jrp.2013.08.003",
    "10.1037/0022-3514.89.5.795",
})


def _ref(
    marker: str,
    construct: str,
    citation: str,
    doi: str,
    background: str,
    *,
    extra_sources: List[str] | None = None,
    r: float | None = None,
    n: int | None = None,
    ci_95: List[float] | None = None,
    reported_parameter: str | None = None,
) -> Dict[str, Any]:
    sources = [f"DOI:{doi}"] + [f"DOI:{d}" for d in (extra_sources or [])]
    has_effect = r is not None
    return {
        "behavioral_marker": marker,
        "correlated_psychometric": construct,
        "correlation_coefficient_r": r,
        "correlation_ci_95": ci_95,
        "sample_size_total": n,
        "confidence_score": None,
        "evidence_source": f"DOI:{doi}",
        "evidence_sources": sources,
        "doi_url": f"https://doi.org/{doi}",
        "citation": citation,
        "reported_parameter": reported_parameter,
        "evidence_type": VERIFIED_PUBLISHED_EFFECT if has_effect else THEORETICAL_BACKGROUND,
        "is_reference_prior": True,
        "bayesian_updates_count": 0,
        "agent_reasoning_note": background,
    }


_CATALOG_ENTRIES: List[Dict[str, Any]] = [
    _ref(
        "high_pronoun_density_I",
        "Depression (self-referential language)",
        "Tackman, A. M., Sbarra, D. A., Carey, A. L., Donnellan, M. B., Horn, A. B., Holtzman, N. S., et al. (2019). "
        "Depression, negative emotionality, and self-referential language: A multi-lab, multi-measure, and "
        "multi-language-task research synthesis. Journal of Personality and Social Psychology, 116(5), 817-834.",
        "10.1037/pspp0000187",
        "First-person singular pronoun use (I-talk) showed a small positive association with depression "
        "(r = .10, 95% CI [.07, .13], N = 4,754). Negative emotionality showed a similar small pattern. "
        "The effect is small: I-talk alone says little about any one person.",
        r=0.10,
        n=4754,
        ci_95=[0.07, 0.13],
    ),
    _ref(
        "high_pronoun_density_we",
        "Social focus (first-person plural language)",
        "Tausczik, Y. R., & Pennebaker, J. W. (2010). The psychological meaning of words: LIWC and computerized "
        "text analysis methods. Journal of Language and Social Psychology, 29(1), 24-54.",
        "10.1177/0261927X09351676",
        "Review of LIWC-based research on how function words such as pronouns relate to attention and social "
        "processes. Theoretical background only; no single effect size is taken from it.",
    ),
    _ref(
        "high_need_for_cognitive_closure",
        "Need for cognitive closure",
        "Webster, D. M., & Kruglanski, A. W. (1994). Individual differences in need for cognitive closure. "
        "Journal of Personality and Social Psychology, 67(6), 1049-1062.",
        "10.1037/0022-3514.67.6.1049",
        "Introduces and validates the Need for Closure Scale (preference for order, predictability, "
        "decisiveness, discomfort with ambiguity, closed-mindedness). Theoretical background only.",
    ),
    _ref(
        "heightened_loss_aversion_threat_vigilance",
        "Loss aversion (prospect theory)",
        "Kahneman, D., & Tversky, A. (1979). Prospect theory: An analysis of decision under risk. Econometrica, "
        "47(2), 263-291. Tversky, A., & Kahneman, D. (1992). Advances in prospect theory: Cumulative "
        "representation of uncertainty. Journal of Risk and Uncertainty, 5(4), 297-323.",
        "10.2307/1914185",
        "Prospect theory: losses loom larger than gains. The 1979 paper reports no correlation; the median "
        "loss-aversion coefficient (lambda about 2.25) comes from Tversky & Kahneman (1992). Neither paper "
        "links loss-related vocabulary to loss aversion; who?? uses the theory as background only.",
        extra_sources=["10.1007/BF00122574"],
        reported_parameter="Median loss-aversion coefficient lambda ≈ 2.25 (Tversky & Kahneman, 1992)",
    ),
    _ref(
        "machiavellian_strategic_orientation",
        "Machiavellianism (Dark Triad)",
        "Paulhus, D. L., & Williams, K. M. (2002). The Dark Triad of personality: Narcissism, Machiavellianism, and "
        "psychopathy. Journal of Research in Personality, 36(6), 556-563. Jones, D. N., & Paulhus, D. L. (2014). "
        "Introducing the Short Dark Triad (SD3). Assessment, 21(1), 28-41.",
        "10.1016/S0092-6566(02)00505-6",
        "Paulhus & Williams (2002) describe the Dark Triad (narcissism, Machiavellianism, psychopathy) as "
        "overlapping but distinct traits; the Short Dark Triad (SD3) questionnaire was introduced later by "
        "Jones & Paulhus (2014). Theoretical background only.",
        extra_sources=["10.1177/1073191113514105"],
    ),
    _ref(
        "moral_foundation_individual_fairness",
        "Moral foundations (care/fairness)",
        "Graham, J., Nosek, B. A., Haidt, J., Iyer, R., Koleva, S., & Ditto, P. H. (2011). Mapping the moral "
        "domain. Journal of Personality and Social Psychology, 101(2), 366-385.",
        "10.1037/a0021847",
        "Develops the Moral Foundations Questionnaire and distinguishes individualizing foundations "
        "(care, fairness) from binding foundations (loyalty, authority, sanctity). Theoretical background only; "
        "who?? measures foundation vocabulary, which the paper does not validate.",
    ),
]


def verified_catalog_weights() -> Dict[str, Dict[str, Any]]:
    """The verified reference catalog keyed as in scientific_weights.json (fresh copies)."""
    return {f"{e['behavioral_marker']}::{e['correlated_psychometric']}": dict(e) for e in _CATALOG_ENTRIES}


def is_stale_weight_entry(entry: Any) -> bool:
    """True for reference priors from stores before 2.0.0, or any entry citing a retracted catalog DOI."""
    import json

    if not isinstance(entry, dict):
        return True
    if entry.get("evidence_type") == "REFERENCE_BASELINE_PRIOR":
        return True
    blob = json.dumps(entry, ensure_ascii=False)
    return any(doi in blob for doi in RETRACTED_CATALOG_DOIS)


def upgrade_weights(calibrated_weights: Dict[str, Any], schema_version: Any) -> Dict[str, Any]:
    """
    Return weights with stale reference priors replaced by the verified catalog (no file is written).
    Effect sizes extracted from retrieved papers are kept.
    """
    if schema_version == CATALOG_SCHEMA_VERSION and not any(
        is_stale_weight_entry(v) for v in calibrated_weights.values()
    ):
        return dict(calibrated_weights)
    legacy = schema_version != CATALOG_SCHEMA_VERSION
    kept = {
        k: v for k, v in calibrated_weights.items()
        if not is_stale_weight_entry(v) and not (legacy and isinstance(v, dict) and v.get("is_reference_prior") is True)
    }
    for k, v in verified_catalog_weights().items():
        kept.setdefault(k, v)
    return kept


class BenchmarkCatalogMixin:
    """Verified reference catalog (theoretical background, at most one published effect size)."""

    def _get_canonical_benchmark_catalog(self) -> Dict[str, Any]:
        """Return the verified reference catalog in the scientific_weights.json schema."""
        return {
            "meta": {
                "schema_version": CATALOG_SCHEMA_VERSION,
                "total_reference_markers": len(_CATALOG_ENTRIES),
                "description": (
                    "Verified references used as theoretical background. Entries with "
                    f"evidence_type {THEORETICAL_BACKGROUND} carry no effect size; only values reported in the "
                    "cited paper are stored."
                ),
            },
            "calibrated_weights": {
                f"{e['behavioral_marker']}::{e['correlated_psychometric']}": dict(e) for e in _CATALOG_ENTRIES
            },
        }

    def _canonical_psychological_benchmarks(self) -> List[Dict[str, Any]]:
        """Verified references as literature records (never used to pad search results)."""
        out: List[Dict[str, Any]] = []
        for e in _CATALOG_ENTRIES:
            doi = e["evidence_source"].replace("DOI:", "")
            out.append({
                "title": e["citation"],
                "doi_or_url": e["doi_url"],
                "doi": e["evidence_source"],
                "abstract": e["agent_reasoning_note"],
                "repository": "Verified reference catalog",
                "query_matched": f"reference_{e['behavioral_marker']}",
                "correlated_psychometric": e["correlated_psychometric"],
                "reference_r": e["correlation_coefficient_r"],
                "reference_n": e["sample_size_total"],
                "evidence_type": e["evidence_type"],
                "is_reference_prior": True,
                "agent_reasoning_note": e["agent_reasoning_note"],
                "doi_plain": doi,
            })
        return out
