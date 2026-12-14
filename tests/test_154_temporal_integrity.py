"""1.5.4: temporal holdout ignores undated docs; leakage gate perturbs every future field."""

from who.config import settings
from who.engine.evaluation.action_labels import ActionLabelEvaluationMixin as ObservedActionLabeler
from who.engine.evaluator import ProfileEvaluator

SENT = (
    "I think careful verification probably matters for every contract. "
    "We should perhaps review the audit evidence before we decide anything. "
    "Independent checks might reduce the risk of costly agreement failures. "
    "Transparent records likely help both sides trust the shared process."
)


def test_undated_document_is_not_used_as_future_holdout():
    dirs = settings.get_target_dirs("TemporalUser")
    for name, date in (("doc_a.md", "2026-01-01"), ("doc_b.md", "2026-01-02"), ("doc_c.md", None)):
        header = f"---\ndate: {date}\nauthorship_mode: self\n---\n\n" if date else "---\nauthorship_mode: self\n---\n\n"
        (dirs.raw_data_dir / name).write_text(header + SENT, encoding="utf-8")
    bt = ProfileEvaluator("TemporalUser", dirs).run_temporal_backtest(holdout_ratio=0.25)
    assert bt["temporal_verified"] is True
    assert bt["undated_documents_excluded"] == ["doc_c.md"]
    used = {p.get("source_id") for p in bt.get("sample_predictions", [])}
    assert "doc_c.md" not in used


def test_future_observed_action_leak_is_detected():
    turns = [
        {"text": "offer", "observed_action": "COUNTER"},
        {"text": "reply", "observed_action": "ACCEPT"},
        {"text": "close", "observed_action": "WALK_AWAY"},
    ]
    res = ObservedActionLabeler.verify_temporal_causality_invariance(
        turns, lambda ts, t: ts[t + 1]["observed_action"], check_indices=[0]
    )
    assert res["is_causally_invariant"] is False
    assert res["leakage_violations"] == [0]


def test_past_only_feature_is_invariant():
    turns = [{"text": "a", "observed_action": "X"}, {"text": "b", "observed_action": "Y"}]
    res = ObservedActionLabeler.verify_temporal_causality_invariance(
        turns, lambda ts, t: [x["observed_action"] for x in ts[: t + 1]]
    )
    assert res["is_causally_invariant"] is True
