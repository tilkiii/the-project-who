"""1.5.4: two certainty words must not put a person in a manipulation-risk tier."""

import pytest

from who.learn.feature_extractor import FeatureExtractor


@pytest.mark.parametrize(
    "text",
    [
        "Asla asla",
        "Kesinlikle emniyet kemeri takmalıyız. Mutlaka emniyet kemeri takmalıyız.",
    ],
)
def test_tiny_inputs_are_insufficient(text):
    feats = FeatureExtractor(output_dir=None).extract_features([text])
    emi = feats["epistemic_manipulation_index"]
    assert emi["sufficient_signal"] is False
    assert emi["risk_tier"] == "INSUFFICIENT_DATA"


def test_high_tier_requires_narrow_interval(monkeypatch):
    text = " ".join(["Asla taviz vermem, kesinlikle haklıyım, mutlaka böyle olacak, her zaman doğruyum."] * 6)
    extra = {"posterior_precision": 0.3, "evidence_density_tier": "MODERATE_EVIDENCE_DENSITY",
             "interval_method": "beta_normal_approximation"}
    wide = {"posterior_mean": 0.80, "credible_interval_95": [0.333, 1.0], "uncertainty_margin": 0.33, **extra}
    monkeypatch.setattr(FeatureExtractor, "_compute_bayesian_credible_interval", lambda self, *a, **k: dict(wide))
    emi = FeatureExtractor(output_dir=None).extract_features([text])["epistemic_manipulation_index"]
    assert not emi["risk_tier"].startswith("HIGH")
    narrow = {"posterior_mean": 0.80, "credible_interval_95": [0.62, 0.93], "uncertainty_margin": 0.15, **extra}
    monkeypatch.setattr(FeatureExtractor, "_compute_bayesian_credible_interval", lambda self, *a, **k: dict(narrow))
    emi = FeatureExtractor(output_dir=None).extract_features([text])["epistemic_manipulation_index"]
    assert emi["risk_tier"].startswith("HIGH")
