"""
Tests for Module 4: who_engine (Oracle, Simulator, Composer, Psych Insights, Explainability, Evaluator, Twin Chat).
Includes tests for Temporal Holdout Brier Score Backtesting, Stylometric JSD Verification,
Context-Conditional CAPS Matrix, Dual-Layer Stated vs. Revealed Preference Simulation,
and Boltzmann-Gibbs Statistical Mechanics / Quantal Response Equilibrium (QRE).
"""

import json
from pathlib import Path

import pytest

from who.config import settings
from who.engine.composer import Composer
from who.engine.evaluation.metrics import compute_jensen_shannon_divergence
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.psych_insights import PsychInsights
from who.engine.simulator import Simulator
from who.engine.twin_chat import TwinChat


@pytest.fixture
def target_dirs(tmp_path: Path):
    dirs = settings.get_target_dirs("Alice")
    (dirs.vault_dir / "mindset_summary.md").write_text("# Mindset\nEmpirical, calibrated.", encoding="utf-8")
    (dirs.vault_dir / "character.json").write_text('{"name": "Alice", "bio": ["Calibrated researcher"], "postExamples": ["Empirical evidence is crucial."]}', encoding="utf-8")
    (dirs.learned_skills_dir / "features.json").write_text('{"epistemic_markers": {"epistemic_calibration_ratio": 1.2}, "top_characteristic_terms": ["consensus", "evidence"]}', encoding="utf-8")
    (dirs.learned_skills_dir / "retrieved_academic_literature.json").write_text('[{"title": "Cognitive Reflection in Linguistics", "doi_or_url": "https://doi.org/10.1037", "repository": "Psychology"}]', encoding="utf-8")
    (dirs.raw_data_dir / "doc1.md").write_text(
        "Empirical evidence is crucial for Byzantine agreement and probable consensus.\n\n"
        "We suggest a plausible framework for cooperative governance and transparent dialogue.\n\n"
        "Perhaps probabilistic verification suggests better institutional alignment.\n\n"
        "Collaborative research indicates that dialogue and consensus remain essential.",
        encoding="utf-8",
    )
    return dirs


def test_oracle(target_dirs):
    oracle = Oracle("Alice", target_dirs)
    res = oracle.ask("What is your view on decentralized governance?")

    assert "answer" in res
    assert "confidence_score" in res
    # 1.7.0: offline, ask lists the closest passages instead of writing an answer.
    assert res["evidence_status"] in ("PASSAGES_ONLY", "NO_RELEVANT_EVIDENCE")
    assert res["provider_invoked"] is False


def test_simulator(target_dirs):
    """Offline, simulate produces nothing (the hand-weighted model was removed in 1.8)."""
    sim = Simulator("Alice", target_dirs)
    assert sim.simulate_scenario("x")["status"] == "REQUIRES_LLM_PROVIDER"
    assert not hasattr(sim, "_heuristic_simulate_scenario")


def test_composer(target_dirs):
    composer = Composer("Alice", target_dirs)
    res = composer.compose_outreach("Request a technical collaboration on verifiable proofs")

    # 1.7.0: without a provider compose writes nothing.
    assert res["status"] == "REQUIRES_LLM_PROVIDER"
    assert "initial_draft" not in res


def test_psych_insights(target_dirs):
    pi = PsychInsights("Alice", target_dirs)
    res = pi.generate_report()

    assert "report_markdown" in res
    assert "academic_citations" in res
    assert len(res["academic_citations"]) > 0


def test_explainability_engine(target_dirs):
    ee = ExplainabilityEngine("Alice", target_dirs)
    res = ee.explain_claim("Determine exactly how the target thinks about centralized control")

    assert "infer likely reasoning patterns" in res["calibrated_probabilistic_statement"]
    assert "confidence_score" in res
    assert "required_phrasing" in res


def test_profile_evaluator(target_dirs):
    evaluator = ProfileEvaluator("Alice", target_dirs)
    res = evaluator.evaluate_profile()

    # 1.7.0: counts only, no overall score.
    assert "overall_evaluation_score" not in res
    assert "metrics" in res
    assert "citation_validity" in res["metrics"]
    assert "profile_consistency" not in res["metrics"]
    assert "hallucination_rate" not in res["metrics"]
    assert res["own_text"]["words"] > 0
    assert res["evaluation_verdict"] == "MISSING_INDEX"  # no build-vault here; index problems come first
    # 1.8: the Brier backtest and parameter recovery were removed.
    assert not hasattr(evaluator, "run_temporal_backtest")
    assert not hasattr(evaluator, "run_synthetic_parameter_recovery")


def test_stylometric_jsd_and_referee_gate(target_dirs):
    assert compute_jensen_shannon_divergence([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0.0
    assert compute_jensen_shannon_divergence([0.9, 0.05, 0.05], [0.05, 0.05, 0.9]) > 0.2

    evaluator = ProfileEvaluator("Alice", target_dirs)
    audit = evaluator.verify_stylometric_and_epistemic_fidelity(
        "Empirical evidence is crucial for probable consensus and transparent governance."
    )
    assert "stylometric_jsd" in audit
    assert "stylometric_fidelity_score" in audit
    assert "evidence_ledger" in audit
    assert len(audit["evidence_ledger"]) >= 1
    assert audit["referee_gate_passed"] is True


def test_twin_chat(target_dirs):
    chat = TwinChat("Alice", target_dirs, mode="formal")
    resp_formal = chat.respond("Could you present your theoretical position on verifiable systems?")
    assert len(resp_formal) > 0
    assert "stylometric_jsd" in chat.last_turn_diagnostics
    assert "active_caps_context" in chat.last_turn_diagnostics

    chat_informal = TwinChat("Alice", target_dirs, mode="informal")
    resp_informal = chat_informal.respond("Hey Alice, what's up?")
    assert len(resp_informal) > 0


def test_twin_chat_dynamic_character_voice(target_dirs):
    casual_dirs = settings.get_target_dirs("CasualPersona")
    casual_character = {
        "name": "CasualPersona",
        "bio": ["Günlük konuşma dilini kullanan sentetik test profili."],
        "lore": ["Kısa ve samimi mesajlaşma ritmiyle yanıt verir."],
        "adjectives": ["casual", "concise"],
        "style": {
            "all": ["küçük harfli samimi Türkçe yazım", "sıfır ünlem işareti"],
            "chat": ["kısa mesaj patlamaları", "doğal sohbet tonu"],
        },
        "postExamples": ["kahve icmeye cikicam birazdan hava baya guzel"],
        "messageExamples": [
            [
                {"user": "{{user1}}", "content": {"text": "yarınki toplantı kaçta başlıyor"}},
                {"user": "CasualPersona", "content": {"text": "sanirim 10 gibi basliyo ama tekrar bakarim birazdan"}},
            ]
        ],
    }
    (casual_dirs.vault_dir / "character.json").write_text(
        json.dumps(casual_character, ensure_ascii=False), encoding="utf-8"
    )
    (casual_dirs.raw_data_dir / "doc1.md").write_text(
        "kahve icmeye cikicam birazdan hava baya guzel\n\nsanirim 10 gibi basliyo ama tekrar bakarim birazdan",
        encoding="utf-8",
    )

    chat_casual = TwinChat("CasualPersona", casual_dirs, mode="autodetect")
    msg = "yarın akşamki etkinlik için saat kaçta buluşsak daha iyi olur"
    prompt = chat_casual.build_system_prompt(msg)

    assert "Efendim, haklısınız" not in prompt
    assert "Şöyle izah edeyim" not in prompt
    assert "vakarını" not in prompt
    assert "küçük harfli samimi Türkçe yazım" in prompt
    assert "kahve icmeye cikicam birazdan hava baya guzel" in prompt
    assert "sanirim 10 gibi basliyo ama tekrar bakarim birazdan" in prompt

    assert chat_casual._resolve_tone(msg) == "informal"
    resp = chat_casual.respond(msg)
    assert len(resp) > 0
    assert chat_casual.last_turn_diagnostics["active_tone"] == "informal"

    chat_formal = TwinChat("Alice", target_dirs, mode="autodetect")
    assert (
        chat_formal._resolve_tone("Could you present your theoretical position on verifiable systems?")
        == "formal"
    )


def test_simulator_monte_carlo(target_dirs):
    sim = Simulator("Alice", target_dirs)
    assert sim.simulate_monte_carlo("x", iterations=3)["status"] == "REQUIRES_LLM_PROVIDER"
    assert not hasattr(sim, "_heuristic_sweep")
