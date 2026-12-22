"""
Claude (Anthropic SDK) provider contract and evidence-bootstrap ensemble simulation.
All model calls are faked; no network access.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import pytest

from who.config import Settings, call_llm, settings
from who.engine import ensemble_simulator as ens_mod
from who.engine.ensemble_simulator import EnsembleSimulator
from who.engine.simulator import Simulator
from who.providers import anthropic_provider as ap
from who.providers.anthropic_provider import AnthropicProvider, AnthropicRefusalError
from who.providers.manager import provider_manager


class _Block:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _Resp:
    def __init__(self, text: str, stop_reason: str = "end_turn", model: str = "claude-opus-5-5") -> None:
        self.content = [_Block(text)]
        self.stop_reason = stop_reason
        self.model = model
        self.stop_details = type("SD", (), {"category": "cyber"})() if stop_reason == "refusal" else None


def _fake_client(calls: List[Dict[str, Any]], resp: _Resp) -> Any:
    class _Messages:
        def create(self, **kwargs: Any) -> _Resp:
            calls.append(kwargs)
            return resp

    class _Client:
        def __init__(self) -> None:
            self.messages = _Messages()
            self.beta = type("Beta", (), {"messages": self.messages})()

    return _Client()


# ---------------------------------------------------------------- provider
def test_anthropic_is_first_priority_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WHO_PROVIDER", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    assert provider_manager.detect_active_provider().provider_id == "anthropic"


def test_anthropic_request_shape(monkeypatch: pytest.MonkeyPatch):
    calls: List[Dict[str, Any]] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("ANTHROPIC_EFFORT", "low")
    monkeypatch.setattr(AnthropicProvider, "_make_client", lambda self: _fake_client(calls, _Resp("ok")))

    assert AnthropicProvider().generate("Hi", system_prompt="Sys", temperature=0.9, max_tokens=300) == "ok"
    sent = calls[0]
    assert sent["model"] == "claude-opus-5-5"
    assert "temperature" not in sent
    assert sent["max_tokens"] >= 16000
    assert sent["output_config"] == {"effort": "low"}
    assert sent["fallbacks"] == "default" and sent["betas"] == [ap.FALLBACK_BETA]

    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_FALLBACKS", "off")
    AnthropicProvider().generate("Hi")
    assert calls[1]["model"] == "claude-sonnet-5-5"
    assert "fallbacks" not in calls[1] and "betas" not in calls[1]


def test_anthropic_refusal_raises_and_strict_mode(monkeypatch: pytest.MonkeyPatch):
    calls: List[Dict[str, Any]] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(AnthropicProvider, "_make_client", lambda self: _fake_client(calls, _Resp("", "refusal")))
    with pytest.raises(AnthropicRefusalError):
        AnthropicProvider().generate("Hi")

    # call_llm falls back to offline by default, but fails loudly in strict mode
    assert isinstance(call_llm("Hi", provider_id="anthropic"), str)
    monkeypatch.setenv("WHO_STRICT_PROVIDER", "1")
    with pytest.raises(RuntimeError):
        call_llm("Hi", provider_id="anthropic")


def test_anthropic_embed_falls_back_to_hash_without_local_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ap, "local_embeddings_available", lambda: False)
    prov = AnthropicProvider()
    vec = prov.embed("merhaba dünya")
    assert len(vec) == 128
    assert prov.last_embed_was_fallback is True
    assert prov.default_embedding_model == "offline/lexical-feature-hash"


def test_anthropic_embed_uses_local_model_when_available(monkeypatch: pytest.MonkeyPatch):
    class _FakeST:
        def encode(self, text: str, normalize_embeddings: bool = True) -> List[float]:
            return [0.6, 0.8, 0.0]

    monkeypatch.setattr(ap, "local_embeddings_available", lambda: True)
    monkeypatch.setattr(ap, "_load_local_embedder", lambda name: _FakeST())
    prov = AnthropicProvider()
    assert prov.embed("merhaba") == [0.6, 0.8, 0.0]
    assert prov.last_embed_was_fallback is False
    assert prov.last_embed_model == f"local/{ap.DEFAULT_LOCAL_EMBEDDING_MODEL}"


# ---------------------------------------------------------------- ensemble
@pytest.fixture
def subject_dirs():
    dirs = settings.get_target_dirs("Bora")
    (dirs.raw_data_dir / "doc1.md").write_text(
        "I never accept a governance proposal without an independent audit mechanism.\n\n"
        "Transparent audit checkpoints are the minimum condition for any institutional agreement.\n\n"
        "If a counterparty refuses an audit, I propose a phased agreement with verification milestones.\n\n"
        "Unilateral control over shared resources is something I reject outright.",
        encoding="utf-8",
    )
    return dirs


@pytest.fixture
def llm_active(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Settings, "active_provider", property(lambda self: "anthropic"))


def _fake_llm_factory(stances: List[str], seen_prompts: List[str], extra_cites: Any = None):
    counter = {"i": 0}

    def _fake(prompt: str, system_prompt: Any = None, **kwargs: Any) -> str:
        seen_prompts.append(prompt)
        refs = re.findall(r"^\[(Q\d+)\]", prompt, flags=re.MULTILINE)
        stance = stances[counter["i"] % len(stances)]
        counter["i"] += 1
        cited = refs[:1] + list(extra_cites or [])
        return json.dumps({"stance": stance, "reaction": "Audit first.", "cited": cited, "reasoning": "r"})

    return _fake


def test_ensemble_offline_requires_llm(subject_dirs):
    res = EnsembleSimulator("Bora", subject_dirs).simulate("Proposal with no audit", samples=3)
    assert res["status"] == "REQUIRES_LLM_PROVIDER"
    assert res["samples_run"] == 0


def test_ensemble_distribution_and_citations(subject_dirs, llm_active, monkeypatch: pytest.MonkeyPatch):
    prompts: List[str] = []
    monkeypatch.setattr(ens_mod, "call_llm", _fake_llm_factory(["COUNTER", "COUNTER", "COUNTER", "WALK_AWAY"], prompts))

    res = EnsembleSimulator("Bora", subject_dirs).simulate(
        "A counterparty proposes unilateral control with no audit mechanism.", samples=8, random_seed=7
    )
    assert res["status"] == "OK"
    assert res["samples_run"] == 8
    assert res["dominant_stance"] == "COUNTER"
    assert res["stance_distribution"]["COUNTER"] == 0.75
    assert res["stance_distribution"]["WALK_AWAY"] == 0.25
    assert res["verdict"] == "CONSISTENT"
    assert res["valid_samples"] == 8
    assert res["citation_validity"] == 1.0
    # passages shown are the subject's own text only
    assert all("audit" in p["text"].lower() or "unilateral" in p["text"].lower() or "agreement" in p["text"].lower()
               for p in res["evidence_pool"])
    assert len(prompts) == 8


def test_ensemble_is_reproducible_with_seed(subject_dirs, llm_active, monkeypatch: pytest.MonkeyPatch):
    def run() -> List[List[str]]:
        monkeypatch.setattr(ens_mod, "call_llm", _fake_llm_factory(["ACCEPT"], []))
        res = EnsembleSimulator("Bora", subject_dirs).simulate("audit proposal agreement", samples=5, random_seed=3)
        return [r["passages_shown"] for r in res["runs"]]

    assert run() == run()


def test_ensemble_handles_unparseable_output(subject_dirs, llm_active, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ens_mod, "call_llm", lambda prompt, **kw: "not json at all")
    res = EnsembleSimulator("Bora", subject_dirs).simulate("audit agreement", samples=3)
    # 1.5.4: unparseable output is never turned into a default ACCEPT vote
    assert res["status"] == "NO_VALID_SAMPLES"
    assert res["dominant_stance"] is None
    assert res["stance_distribution"]["UNPARSEABLE"] == 1.0


def test_ensemble_insufficient_evidence(llm_active):
    dirs = settings.get_target_dirs("Empty Person")
    res = EnsembleSimulator("Empty Person", dirs).simulate("anything at all", samples=3)
    assert res["status"] == "INSUFFICIENT_EVIDENCE"


def test_monte_carlo_routes_to_ensemble_with_llm(subject_dirs, llm_active, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ens_mod, "call_llm", _fake_llm_factory(["COUNTER"], []))
    res = Simulator("Bora", subject_dirs).simulate_monte_carlo("unilateral control without audit", iterations=50)
    assert res["method"] == "evidence_bootstrap_ensemble"
    assert res["samples_run"] == 20  # capped

    # 1.7.0: WHO_SIMULATION_MODE=heuristic no longer switches a command to the hand-weighted sweep.
    monkeypatch.setenv("WHO_SIMULATION_MODE", "heuristic")
    res_h = Simulator("Bora", subject_dirs).simulate_monte_carlo("unilateral control without audit", iterations=5)
    assert res_h["method"] == "evidence_bootstrap_ensemble"


def test_monte_carlo_offline_requires_a_provider(subject_dirs):
    """1.7.0: offline the sweep with hand-set weights is not shown; the result says a provider is needed."""
    res = Simulator("Bora", subject_dirs).simulate_monte_carlo("unilateral control without audit", iterations=5)
    assert res["status"] == "REQUIRES_LLM_PROVIDER"
    assert "branch_probabilities" not in res
    # The heuristic code stays (unused) until 1.8.
    assert Simulator("Bora", subject_dirs)._heuristic_sweep("x", iterations=5)["method"] == "heuristic_sensitivity_sweep"


def test_ensemble_invalid_or_missing_citations_do_not_vote(subject_dirs, llm_active, monkeypatch: pytest.MonkeyPatch):
    """1.5.4: invented refs (Q999), empty cite lists and a non-list 'cited' never count as votes."""
    for payload in (
        {"stance": "ACCEPT", "reaction": "x", "cited": ["Q999"]},
        {"stance": "ACCEPT", "reaction": "x", "cited": []},
        {"stance": "ACCEPT", "reaction": "x", "cited": 7},
    ):
        monkeypatch.setattr(ens_mod, "call_llm", lambda prompt, _p=payload, **kw: json.dumps(_p))
        res = EnsembleSimulator("Bora", subject_dirs).simulate("audit agreement", samples=3)
        assert res["status"] == "NO_VALID_SAMPLES", payload
        assert res["dominant_stance"] is None
        assert res["stance_distribution"]["INVALID_SAMPLE"] == 1.0


def test_ensemble_mixed_invalid_samples_are_reported(subject_dirs, llm_active, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ens_mod, "call_llm", _fake_llm_factory(["COUNTER"], [], extra_cites=["Q99"]))
    res = EnsembleSimulator("Bora", subject_dirs).simulate("audit agreement", samples=4)
    assert res["status"] == "NO_VALID_SAMPLES"
    assert all(r["rejection_reason"] == "invalid_citation" for r in res["runs"])


def test_ensemble_pool_rejects_unknown_speaker(subject_dirs, llm_active, monkeypatch: pytest.MonkeyPatch):
    sim = EnsembleSimulator("Bora", subject_dirs)
    fake_hits = [
        {"text": "No speaker metadata here at all.", "metadata": {"source_id": "s1"}, "similarity_score": 0.9},
        {"text": "No source id here.", "metadata": {"speaker": "TARGET_PRIMARY"}, "similarity_score": 0.9},
        {"text": "Valid target passage.", "metadata": {"speaker": "TARGET_PRIMARY", "source_id": "s2"}, "similarity_score": 0.9},
    ]
    monkeypatch.setattr(sim.vector_store, "search_similar", lambda *a, **k: fake_hits)
    monkeypatch.setattr(sim.dirs, "raw_data_dir", subject_dirs.raw_data_dir / "does_not_exist")
    pool = sim.retrieve_evidence_pool("anything", pool_size=10)
    assert [p["text"] for p in pool] == ["Valid target passage."]
