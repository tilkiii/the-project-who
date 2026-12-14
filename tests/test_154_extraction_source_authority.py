"""1.5.4: model-reported statistics must never override the source text."""

import who.learn.research.extraction as ex

ABSTRACT = "In this sample (N = 120), the association was r = 0.12, p = 0.04."


def _run(monkeypatch, payload):
    monkeypatch.setattr(ex, "call_llm", lambda *a, **k: payload)
    out = ex.MetricExtractionMixin()._llm_metric_extraction(
        "Study", ABSTRACT, "absolutist_language", "x", "10.1/x", "https://doi.org/10.1/x"
    )
    assert len(out) == 1
    return out[0]


def test_fabricated_model_stats_are_rejected(monkeypatch):
    item = _run(
        monkeypatch,
        '[{"correlation_coefficient_r": -0.91, "p_value": "<0.0001", '
        '"sample_size_n": 99000, "confidence_score": 0.99}]',
    )
    assert item["correlation_coefficient_r"] == 0.12
    assert item["sample_size_n"] == 120
    assert item["p_value"] == "p = 0.04"
    assert item["verification_status"] == "NEEDS_REVIEW"
    assert set(item["source_mismatch_fields"]) == {"r", "N", "p"}
    assert item["eligible_for_bayesian_update"] is False
    assert item["confidence_score"] <= 0.30


def test_matching_model_stats_are_accepted(monkeypatch):
    item = _run(
        monkeypatch,
        '[{"correlation_coefficient_r": 0.12, "p_value": "0.04", '
        '"sample_size_n": 120, "confidence_score": 0.99}]',
    )
    assert item["verification_status"] == "SOURCE_VERIFIED"
    assert item["eligible_for_bayesian_update"] is True
    assert item["confidence_score"] <= 0.85


def test_rejected_finding_never_reaches_weights(monkeypatch, tmp_path):
    from who.learn.autonomous_researcher import AutonomousAcademicResearcher

    item = _run(
        monkeypatch,
        '[{"correlation_coefficient_r": -0.91, "sample_size_n": 99000}]',
    )
    agent = AutonomousAcademicResearcher(output_dir=tmp_path, profiles_dir=tmp_path / "profiles")
    catalog = agent.update_scientific_weights([item])
    dumped = str(catalog)
    assert "-0.91" not in dumped and "99000" not in dumped
