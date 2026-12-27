"""
Literature integrity (1.5.2): no effect size, sample size or citation may appear without a verified source.

Earlier releases shipped reference "priors" whose r / N / confidence values were not reported by the
cited papers, and DOIs that could not be verified. These offline tests keep them out for good.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from who.learn.autonomous_researcher import AutonomousAcademicResearcher
from who.learn.boundary_synthesizer import BoundarySynthesizer
from who.learn.research.benchmarks import (
    RETRACTED_CATALOG_DOIS,
    THEORETICAL_BACKGROUND,
    VERIFIED_PUBLISHED_EFFECT,
)
from who.learn.scientific_referee import UNINFORMATIVE_DEFAULT_PRIOR, ScientificReferee

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_PY = REPO_ROOT / "src" / "who" / "learn" / "research" / "benchmarks.py"

TACKMAN_DOI = "10.1037/pspp0000187"
VERIFIED_DOIS = {
    TACKMAN_DOI,
    "10.1177/0261927X09351676",
    "10.1037/0022-3514.67.6.1049",
    "10.2307/1914185",
    "10.1007/BF00122574",
    "10.1016/S0092-6566(02)00505-6",
    "10.1177/1073191113514105",
    "10.1037/a0021847",
}


def _agent(tmp_path: Path) -> AutonomousAcademicResearcher:
    return AutonomousAcademicResearcher(output_dir=tmp_path / "out", profiles_dir=tmp_path / "profiles")


# --------------------------------------------------------------------------- catalog content
def test_retracted_dois_appear_nowhere_outside_the_blocklist():
    offenders = []
    for root in (REPO_ROOT / "src", REPO_ROOT / "docs", REPO_ROOT / "examples"):
        for path in root.rglob("*"):
            if path.suffix not in {".py", ".md", ".json", ".yml", ".yaml"} or "__pycache__" in path.parts:
                continue
            if path == BENCHMARKS_PY:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for doi in RETRACTED_CATALOG_DOIS:
                if doi in text:
                    offenders.append(f"{path.relative_to(REPO_ROOT)}: {doi}")
    assert offenders == []
    for name in ("README.md", "CHANGELOG.md"):
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert not any(doi in text for doi in RETRACTED_CATALOG_DOIS), name


def test_catalog_numbers_only_where_verified(tmp_path: Path):
    catalog = _agent(tmp_path)._get_canonical_benchmark_catalog()
    entries = list(catalog["calibrated_weights"].values())
    assert entries
    with_r = [e for e in entries if e["correlation_coefficient_r"] is not None]
    # Exactly one published effect size, stated as Tackman et al. (2019) report it.
    assert len(with_r) == 1
    tackman = with_r[0]
    assert tackman["evidence_type"] == VERIFIED_PUBLISHED_EFFECT
    assert tackman["evidence_source"] == f"DOI:{TACKMAN_DOI}"
    assert tackman["correlation_coefficient_r"] == 0.10
    assert tackman["sample_size_total"] == 4754
    assert tackman["correlation_ci_95"] == [0.07, 0.13]
    assert "Depression" in tackman["correlated_psychometric"]
    assert tackman["behavioral_marker"] == "high_pronoun_density_I"

    for e in entries:
        assert e["confidence_score"] is None
        doi = e["evidence_source"].replace("DOI:", "")
        assert doi in VERIFIED_DOIS
        for src in e["evidence_sources"]:
            assert src.replace("DOI:", "") in VERIFIED_DOIS
        if e is not tackman:
            assert e["evidence_type"] == THEORETICAL_BACKGROUND
            assert e["sample_size_total"] is None
            assert e["correlation_ci_95"] is None

    meta_blob = json.dumps(catalog["meta"])
    assert "Bayesian" not in meta_blob and "Meta-Analytic" not in meta_blob


def test_catalog_source_has_no_invented_statistics():
    text = BENCHMARKS_PY.read_text(encoding="utf-8")
    # The only r value written in the catalog is Tackman's r = .10.
    r_values = set(re.findall(r"\br\s*=\s*(-?\d*\.\d+)", text))
    assert r_values <= {".10", "0.10"}, r_values
    assert not re.search(r"p\s*[<=]\s*0?\.0", text)
    for phrase in ("cohort", "multi-site", "Meta-Analytic", "r=0.42", "1850", "2450"):
        assert phrase not in text
    # Corrected attributions
    assert "Introducing the Short Dark Triad (SD3)" in text
    assert "Paulhus and Williams introduce the Short Dark Triad" not in text
    from who.learn.research.benchmarks import _CATALOG_ENTRIES

    citations = " ".join(e["citation"] for e in _CATALOG_ENTRIES).lower()
    assert "computerized text analysis methods" in citations
    assert "jones, d. n., & paulhus, d. l. (2014)" in citations
    assert "tversky, a., & kahneman, d. (1992)" in citations


# --------------------------------------------------------------------------- pipeline: no padding, no findings
def test_empty_search_is_not_padded_with_reference_entries(tmp_path: Path):
    agent = _agent(tmp_path)
    features = {"pronoun_ratios": {"first_person_singular_pct": 6.0}, "epistemic_markers": {"epistemic_calibration_ratio": 0.4}}
    papers = agent.research_markers(features, [], max_papers_per_query=1)
    assert papers == []
    lit = json.loads((tmp_path / "out" / "retrieved_academic_literature.json").read_text(encoding="utf-8"))
    assert lit == []


def test_reference_entries_never_become_findings(tmp_path: Path):
    agent = _agent(tmp_path)
    refs = agent._canonical_psychological_benchmarks()
    anomalies = [{"marker": "high_pronoun_density_I", "phenomenon": "Self-focus", "academic_keywords": ["pronoun"]}]
    assert agent.extract_metrics_from_papers(refs, anomalies) == []
    # Even a legacy-tagged reference record with numbers is ignored.
    legacy = {"title": "x", "abstract": "", "is_reference_prior": True, "evidence_type": "REFERENCE_BASELINE_PRIOR",
              "reference_r": 0.42, "reference_n": 2450}
    assert agent.extract_metrics_from_papers([legacy], anomalies) == []


# --------------------------------------------------------------------------- migration of old stores
def test_old_weights_store_is_migrated(tmp_path: Path):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    old = {
        "meta": {"schema_version": "1.3.1", "epistemic_standard": "Bayesian Meta-Analytic Calibration"},
        "calibrated_weights": {
            "high_pronoun_density_I::Neuroticism": {
                "behavioral_marker": "high_pronoun_density_I",
                "correlated_psychometric": "Neuroticism",
                "correlation_coefficient_r": 0.42,
                "sample_size_total": 2450,
                "confidence_score": 0.88,
                "evidence_source": "DOI:10.1016/j.chb.2024.108123",
                "evidence_type": "REFERENCE_BASELINE_PRIOR",
                "is_reference_prior": True,
            },
            "custom_marker::Custom Trait": {
                "behavioral_marker": "custom_marker",
                "correlated_psychometric": "Custom Trait",
                "correlation_coefficient_r": 0.21,
                "sample_size_total": 300,
                "confidence_score": 0.8,
                "evidence_source": "DOI:10.0000/retrieved.2025",
                "evidence_type": "QUANTITATIVE_EXTRACTED",
                "is_reference_prior": False,
            },
        },
    }
    (profiles / "scientific_weights.json").write_text(json.dumps(old), encoding="utf-8")
    AutonomousAcademicResearcher(output_dir=tmp_path / "out", profiles_dir=profiles)
    text = (profiles / "scientific_weights.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert not any(doi in text for doi in RETRACTED_CATALOG_DOIS)
    assert "high_pronoun_density_I::Neuroticism" not in data["calibrated_weights"]
    assert "custom_marker::Custom Trait" in data["calibrated_weights"]
    assert "Meta-Analytic" not in json.dumps(data["meta"])


# --------------------------------------------------------------------------- psych-insights output
def _dirs(base: Path) -> SimpleNamespace:
    root = base / "target"
    d = SimpleNamespace(
        base_dir=root,
        vault_dir=root / "vault",
        learned_skills_dir=root / "learned_skills",
        raw_data_dir=root / "raw_data",
    )
    for p in (d.vault_dir, d.learned_skills_dir, d.raw_data_dir):
        p.mkdir(parents=True, exist_ok=True)
    return d


def test_psych_insights_never_shows_unverified_numbers(tmp_path: Path, monkeypatch):
    import who.engine.psych_insights as pi

    dirs = _dirs(tmp_path)
    legacy_weights = {
        "calibrated_weights": {
            "high_pronoun_density_I::Neuroticism": {
                "behavioral_marker": "high_pronoun_density_I", "correlated_psychometric": "Neuroticism",
                "correlation_coefficient_r": 0.42, "sample_size_total": 2450, "confidence_score": 0.88,
                "evidence_source": "DOI:10.1016/j.chb.2024.108123", "evidence_type": "REFERENCE_BASELINE_PRIOR",
                "is_reference_prior": True,
            },
            "moral::Fairness": {
                "behavioral_marker": "moral_foundation_individual_fairness", "correlated_psychometric": "Fairness",
                "correlation_coefficient_r": 0.46, "sample_size_total": 4500, "confidence_score": 0.93,
                "evidence_source": "DOI:10.1037/a0021847", "evidence_type": "REFERENCE_BASELINE_PRIOR",
                "is_reference_prior": True, "agent_reasoning_note": "(r=0.46) in N=4500",
            },
        }
    }
    (dirs.learned_skills_dir / "scientific_weights.json").write_text(json.dumps(legacy_weights), encoding="utf-8")
    padded = [{"title": "Prospect Theory", "doi_or_url": "https://doi.org/10.2307/1914185", "is_reference_prior": True,
               "evidence_type": "REFERENCE_BASELINE_PRIOR", "reference_r": 0.52, "reference_n": 3200}]
    (dirs.learned_skills_dir / "retrieved_academic_literature.json").write_text(json.dumps(padded), encoding="utf-8")
    (dirs.vault_dir / "character.json").write_text(json.dumps({"postExamples": ["Systems fail at the seams."]}), encoding="utf-8")

    prompts = []

    def fake_llm(prompt, system_prompt=None, **k):
        prompts.append((system_prompt or "") + prompt)
        return "## Report\nBased on observed evidence the data suggests a plausible alignment."

    monkeypatch.setattr(pi, "call_llm", fake_llm)
    monkeypatch.setattr(pi, "provider_missing", lambda: False)  # 1.7.0: the written report needs a provider
    result = pi.PsychInsights("Target X", dirs).generate_report()

    sent = "\n".join(prompts)
    report = result["report_markdown"]
    for blob in (sent, report, json.dumps(result, ensure_ascii=False)):
        assert "0.42" not in blob and "0.46" not in blob and "0.52" not in blob
        assert "2450" not in blob and "4500" not in blob and "3200" not in blob
        assert "10.1016/j.chb.2024.108123" not in blob
    assert prompts, "the LLM path must have been exercised"
    assert "No verified effect size" in report
    assert result["academic_citations"] == []
    # Stale priors are read through the verified catalog: the only number left is Tackman et al. (2019).
    numbers = {w["correlation_coefficient_r"] for w in result["scientific_weights"]} - {None}
    assert numbers == {0.10}
    assert "r=0.10, 95% CI [0.07, 0.13], N=4754" in report


# --------------------------------------------------------------------------- referee and boundaries
def test_default_prior_is_not_reported_as_literature(tmp_path: Path):
    ref = ScientificReferee(profiles_dir=tmp_path)
    res = ref.evaluate_and_rank_corpus([], marker="m")
    assert res["consensus_source"] == UNINFORMATIVE_DEFAULT_PRIOR
    assert res["consensus_is_default_prior"] is True
    assert "not an estimate from the literature" in res["consensus_note"]

    bs = BoundarySynthesizer()
    b = bs.synthesize_metric_boundaries("m", consensus_r=0.25, consensus_is_default_prior=True)
    assert b["meta_analytic_consensus_r"] is None
    assert b["default_prior_r"] == 0.25
    assert "heuristic" in b["threshold_basis"]


def test_behavioral_rules_cite_correctly_and_label_thresholds():
    bs = BoundarySynthesizer()
    features = {
        "corpus_stats": {"total_words": 1000},
        "machiavellianism_index": {"score": 0.9, "sufficient_signal": True, "machiavellian_hits": 15},
        "need_for_closure_index": {"score": 0.9, "sufficient_signal": True, "closure_hits": 15},
        "loss_aversion_index": {"loss_to_gain_ratio": 3.0, "score": 0.9, "sufficient_signal": True, "loss_hits": 15, "gain_hits": 5},
        "affective_volatility_index": {"volatility_score": 0.9, "sufficient_signal": True, "arousal_hits": 15},
        "moral_foundations_profile": {"dominant_foundation": "BİREY & HAKKANİYET ODAKLI", "sufficient_signal": True, "individualizing_hits": 9},
    }
    rules = bs.generate_behavioral_rules(features)
    assert rules
    for r in rules:
        assert "heuristic" in r["threshold_basis"]
    src = (REPO_ROOT / "src" / "who" / "learn" / "boundary_synthesizer.py").read_text(encoding="utf-8")
    assert "Risk Aversion in Choices Involving Gains and Losses" not in src
    assert "Prospect Theory: An Analysis of Decision under Risk" in src
    assert "Williams (2002) Dark Triad SD3" not in src
    assert "Jones & Paulhus (2014)" in src


def test_social_disclaimer_has_no_unverified_range():
    from who.harvest import social_context_ingestor as sci

    src = Path(sci.__file__).read_text(encoding="utf-8")
    assert "0.15-0.30" not in src
    assert "Rentfrow & Gosling, 2003" in src
