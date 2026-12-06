"""
Fast PR gate tests for independent TR/EN/mixed benchmark integrity, statistical helpers, and dev threshold checks.
"""

from __future__ import annotations

import copy

import pytest

from benchmarks.run import (
    compute_cohens_kappa,
    evaluate_benchmark,
    load_benchmark_bundle,
    verify_split_integrity,
    wilson_interval,
)


def test_wilson_and_cohens_kappa_statistics():
    """Verify exact Wilson 95% interval bounds and Cohen's kappa edge cases."""
    assert wilson_interval(0, 0) is None
    lo, hi = wilson_interval(0, 200)
    assert lo == 0.0
    assert hi == pytest.approx(0.0189, abs=0.0005)

    perfect = compute_cohens_kappa([("a", "a"), ("b", "b"), ("a", "a"), ("b", "b")])
    assert perfect["status"] == "COMPUTED"
    assert perfect["kappa"] == 1.0

    single_cls = compute_cohens_kappa([("a", "a"), ("a", "a")])
    assert single_cls["status"] == "N/A_SINGLE_CLASS"
    assert single_cls["kappa"] is None

    empty = compute_cohens_kappa([])
    assert empty["status"] == "N/A_NO_DATA"
    assert empty["kappa"] is None


def test_benchmark_split_integrity_catches_leakage():
    """verify_split_integrity must fail if any speaker/family/template or near-duplicate leaks across dev and heldout."""
    documents, cases, annotations, manifest = load_benchmark_bundle()
    clean = verify_split_integrity(documents, cases, annotations, manifest)
    assert clean["ok"] is True
    assert clean["split_leakage_count"] == 0
    assert clean["invalid_gold_spans_count"] == 0

    leaked_docs = copy.deepcopy(documents)
    # Inject shared speaker across dev and heldout
    held_doc = next(d for d in leaked_docs if d["split"] == "heldout")
    dev_doc = next(d for d in leaked_docs if d["split"] == "dev")
    held_doc["speaker_ids"].append(dev_doc["speaker_ids"][0])

    leaked = verify_split_integrity(leaked_docs, cases, annotations, None)
    assert leaked["ok"] is False
    assert leaked["split_leakage_count"] >= 1


def test_benchmark_dev_gate_and_heldout_discipline():
    """Dev split passes all PR gate criteria with zero critical failures; heldout stays guarded without explicit opt-in."""
    with pytest.raises(ValueError, match="--allow-heldout-eval"):
        evaluate_benchmark(split="heldout", allow_heldout_eval=False)

    report = evaluate_benchmark(split="dev")
    crit = report["critical_failures"]
    assert crit["split_leakage_count"] == 0
    assert crit["invalid_gold_spans_count"] == 0
    assert crit["unsupported_to_verbatim_count"] == 0
    assert crit["explicit_interlocutor_false_attribution_count"] == 0

    assert report["tasks"]["quote_verification"]["all"]["macro_f1"] >= 0.90
    assert report["tasks"]["reported_exclusion"]["all"]["reported_exclusion_metrics"]["recall"] >= 0.85
    assert report["tasks"]["negation_reversal"]["all"]["reversal_metrics"]["f1"] >= 0.85
