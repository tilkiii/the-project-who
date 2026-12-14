"""1.5.4: explain must not confirm details (time, place, domain, 'only') that no passage mentions."""

import pytest

from who.config import settings
from who.engine.explainability_engine import ExplainabilityEngine

QUOTE = (
    "Strategic trust is never granted on rhetoric or goodwill; I require empirical verification, "
    "transparent audit checkpoints, and symmetric commitments before endorsing any institutional proposal."
)


@pytest.fixture
def engine():
    dirs = settings.get_target_dirs("ExplainUser")
    (dirs.raw_data_dir / "doctrine.md").write_text(
        "---\nauthorship_mode: self\n---\n\n" + QUOTE + "\n", encoding="utf-8"
    )
    return ExplainabilityEngine("ExplainUser", dirs)


def test_core_claim_supported(engine):
    res = engine.explain_claim("Requires empirical verification")
    assert res["evidence_alignment_status"] == "SUPPORTED"
    assert res["unverified_details"] == []


@pytest.mark.parametrize(
    "claim, detail",
    [
        ("Requires empirical verification only on Sundays", "Sundays"),
        ("Requires empirical verification on Mars", "Mars"),
        ("Requires empirical verification in pediatric medicine", "pediatric"),
    ],
)
def test_unevidenced_details_downgrade(engine, claim, detail):
    core = engine.explain_claim("Requires empirical verification")
    res = engine.explain_claim(claim)
    assert res["evidence_alignment_status"] == "PARTIALLY_SUPPORTED"
    assert detail in res["unverified_details"]
    assert res["confidence_score"] <= core["confidence_score"]
