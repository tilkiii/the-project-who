"""
Extreme Torture & Numerical Stability Test Suite for who??.
Stress-tests pathological corpora, numerical extremes in the JSD, Fisher-z singularities,
degenerate graph topologies, and zero-corpus resilience across the CognitiveTwin SDK methods, SwarmArena, and MCP.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from who.agent.sdk import CognitiveTwin
from who.engine.arena import SwarmArena
from who.engine.evaluation.metrics import compute_jensen_shannon_divergence
from who.learn.feature_extractor import FeatureExtractor
from who.learn.scientific_referee import ScientificReferee, fisher_z, inv_fisher_z
from who.mcp_server import MCPServer
from who.vault.graph_analytics import GraphAnalytics
from who.vault.graph_store import GraphStore


def test_torture_feature_extractor_pathological_corpora():
    fe = FeatureExtractor()
    for corpus in [
        [],
        [""],
        ["   \n\t  "],
        ["!!! ??? ... @@@ ### 🚀🔥"],
        ["değil yok asla not never"],
        ["risk tehlike korku değil yok asla kazanç fırsat başarı " * 1000],
    ]:
        res = fe.extract_features(corpus)
        assert "loss_aversion_index" in res
        assert "caps_contextual_matrix" in res
        assert "stated_vs_revealed_preference" in res


def test_torture_jsd_numerical_extremes():
    assert compute_jensen_shannon_divergence([], []) == 0.0
    assert compute_jensen_shannon_divergence([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) == 0.0
    assert compute_jensen_shannon_divergence([-5.0, 10.0, 0.0], [0.0, 0.0, 1.0]) >= 0.0


def test_torture_fisher_z_and_referee_singularities(tmp_path: Path):
    for r_val in [-999.0, -1.0, -0.999999, 0.0, 0.999999, 1.0, 999.0]:
        z = fisher_z(r_val)
        r_back = inv_fisher_z(z)
        assert -1.0 <= r_back <= 1.0

    ref = ScientificReferee(profiles_dir=tmp_path)
    weird_papers = [
        {"title": "", "abstract": "", "sample_size": -50, "r": 5.0, "p_value": -1.0},
        {"title": "Zero N", "abstract": "N=0, r=-1.0, p=99", "sample_size": 0, "r": -1.0, "p_value": 99.0},
    ]
    ev = ref.evaluate_and_rank_corpus(weird_papers, marker="torture_marker")
    assert "fisher_meta_analysis" in ev


def test_torture_graph_analytics_degenerate_topologies(tmp_path: Path):
    cases = [
        ("empty", [], []),
        ("singleton", [{"name": "Lonely", "type": "Concept"}], []),
        (
            "self_loop",
            [{"name": "Loop", "type": "Concept"}],
            [{"source": "Loop", "target": "Loop", "relation": "CONTRADICTS", "weight": 0.0}],
        ),
        (
            "disconnected_frustrated",
            [
                {"name": "A", "type": "C"},
                {"name": "B", "type": "C"},
                {"name": "C", "type": "C"},
                {"name": "X", "type": "C"},
                {"name": "Y", "type": "C"},
            ],
            [
                {"source": "A", "target": "B", "relation": "CONTRADICTS", "weight": 1.0},
                {"source": "B", "target": "C", "relation": "CONTRADICTS", "weight": 1.0},
                {"source": "A", "target": "C", "relation": "CONTRADICTS", "weight": 1.0},
                {"source": "X", "target": "Y", "relation": "SUPPORTS", "weight": 0.0},
            ],
        ),
    ]
    for case_name, ents, rels in cases:
        gs = GraphStore(f"graph_{case_name}", vault_dir=tmp_path / case_name)
        gs.store_graph(ents, rels)
        ga = GraphAnalytics(gs, vault_dir=tmp_path / case_name)
        m = ga.run_analytics()
        assert "network_physics" in m
        gs.close()


def test_torture_zero_corpus_ghost_target_all_engines(tmp_path: Path):
    ghost = CognitiveTwin("Ghost Target Zero")
    assert isinstance(ghost.get_profile(), dict)
    assert isinstance(ghost.chat("Hello from empty vault!"), str)
    assert isinstance(ghost.simulate_scenario("Sudden crisis with zero corpus"), dict)
    assert isinstance(ghost.simulate_monte_carlo("Sudden crisis with zero corpus", iterations=5), dict)
    assert isinstance(ghost.verify_response("Test response on empty corpus"), dict)
    assert isinstance(ghost.analyze_drift(), dict)
    assert isinstance(ghost.explain("Absolute claim without corpus"), dict)
    assert isinstance(ghost.ask("Question on empty corpus?"), dict)
    assert isinstance(ghost.compose_outreach("Outreach on empty corpus"), dict)

    arena = SwarmArena(
        ["Ghost Target Zero", "Ghost Target Two"],
        topic="Zero corpus debate",
        rounds=1,
        output_dir=tmp_path / "arena",
    )
    # 1.5.1 Zero-Substitution: the arena refuses participants without a profile instead of inventing voices
    with pytest.raises(ValueError, match="not found"):
        arena.run_debate()

    mcp = MCPServer()
    err_resp = mcp.handle_request(
        {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "nonexistent_tool", "arguments": {}}}
    )
    assert err_resp is not None and "error" in err_resp


def test_zero_evidence_symmetric_prior():
    """Neutral text with 0 stated and 0 revealed samples must yield preference_divergence_index == 0.0 (not 0.20)."""
    fe = FeatureExtractor()
    neutral_feats = fe.extract_features(["Bugün hava oldukça güneşli ve rüzgar hafif esiyor."])
    pref = neutral_feats["stated_vs_revealed_preference"]
    assert pref["stated_sample_count"] == 0
    assert pref["revealed_sample_count"] == 0
    assert pref["stated_cooperation_polarity"] == 0.50
    assert pref["revealed_cooperation_polarity"] == 0.50
    assert pref["preference_divergence_index"] == 0.0


def test_referee_imputed_n_guard(tmp_path: Path):
    """ScientificReferee must NOT fabricate Fisher information (120 / 1200) for papers lacking observed N >= 10."""
    ref = ScientificReferee(profiles_dir=tmp_path)
    papers = [
        {"title": "Observed Sample Study", "abstract": "N = 400, r = 0.40, p < 0.001", "sample_size": 400, "r": 0.40, "p_value": 0.0005, "venue": "nature"},
        {"title": "Missing Sample Study", "abstract": "Qualitative discussion r = 0.35 without reported sample size.", "sample_size": None, "r": 0.35, "p_value": 0.01, "venue": "journal"},
    ]
    res = ref.evaluate_and_rank_corpus(papers, marker="test_marker", prior_mean_r=0.35)
    fma = res["fisher_meta_analysis"]
    assert fma["total_fisher_information"] == pytest.approx(397.0, abs=1e-4)
    assert fma["observed_n_studies"] == 1
    assert fma["imputed_n_studies_excluded_from_fisher"] == 1


def test_monte_carlo_zero_iterations_guard():
    """simulate_monte_carlo(iterations=0) must raise ValueError cleanly instead of IndexError."""
    sim = CognitiveTwin("Ghost Target Zero").simulator
    with pytest.raises(ValueError, match="iterations"):
        sim.simulate_monte_carlo("Test scenario", iterations=0)


def test_harary_balanced_counterfactual():
    """GraphAnalytics.construct_harary_balanced_counterfactual balances the graph and keeps edge sizes and topology."""

    nodes = ["A", "B", "C"]
    frust_couplings = [("A", "B", 1.0), ("B", "C", 1.0), ("A", "C", -1.0)]
    bal = GraphAnalytics.construct_harary_balanced_counterfactual(nodes, frust_couplings)
    assert bal["flipped_bonds_count"] == 1
    assert bal["balanced_signed_lambda_min"] < 1e-5
    assert [abs(j) for _, _, j in bal["balanced_couplings"]] == [1.0, 1.0, 1.0]
