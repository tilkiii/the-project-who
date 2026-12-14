"""1.5.5: short parts of the target's name ("X" in "Target X") are not unverified claim details."""

import pytest

from who.config import settings
from who.engine.explainability_engine import ExplainabilityEngine

QUOTE = (
    "Strategic trust is never granted on rhetoric or goodwill; I require empirical verification, "
    "transparent audit checkpoints, and symmetric commitments before endorsing any institutional proposal."
)


@pytest.mark.parametrize("name", ["Target X", "Al Example"])
def test_supported_claim_with_short_name_part(name):
    dirs = settings.get_target_dirs(name, create=True)
    (dirs.raw_data_dir / "doctrine.md").write_text(
        "---\nauthorship_mode: self\n---\n\n" + QUOTE + "\n", encoding="utf-8"
    )
    engine = ExplainabilityEngine(name, dirs)
    res = engine.explain_claim(f"{name} requires empirical verification before endorsing a proposal")
    assert res["unverified_details"] == []
    assert res["evidence_alignment_status"] == "SUPPORTED"

    res = engine.explain_claim(f"{name} requires empirical verification only on Sundays")
    assert res["evidence_alignment_status"] == "PARTIALLY_SUPPORTED"
    assert res["unverified_details"] == ["only", "Sundays"]
