"""
who?? v1.1.3 Round-3 Audit Regression Suite.
Verifies:
- P0-02: purge identity collision block + fail-closed on corrupt/missing profile_meta.json
- P0-03: Raw corpus fallback rejects [INTERLOCUTOR_CONTEXT] turns + social JSON filters explicit mismatched authors
- P1-01: Reversed negation quotes & duplicate quotes rejected by evaluator + unverified ratio not capped at 0.15
- P1-02: Empty stylometric audit & empty PsychInsights report return INSUFFICIENT_DATA / 0.0 honestly
- P1-03: Playlist: header in .txt routes tracks to cultural_signals.json (0 raw_data writes)
- P1-04: ExplainabilityEngine._find_graph_paths returns [] on disconnected 2-node 0-edge graph
- P1-05: Tracked Target X demo profile write-lock prevents accidental mutations unless WHO_ALLOW_DEMO_WRITE=1
- P1-06: Neo4j GraphStore constraint & Cypher queries strictly scope nodes/relationships by target_owner
- P2-02 & P3-01: evaluate-profile shows N/A on None hallucination_rate; _fallback_llm_generation removed
- Bilimsel Karne: run_temporal_backtest strips interlocutor turns; Simulator marks 90% mass set uncalibrated
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from who import CognitiveTwin
from who.cli import app
from who.config import ProfileSlugCollisionError, settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.psych_insights import PsychInsights
from who.engine.simulator import Simulator
from who.harvest.social_context_ingestor import SocialContextIngestor, load_cultural_signals
from who.vault.graph_store import GraphStore
from who.vault.mindset_profiler import MindsetProfiler

runner = CliRunner()


def test_p0_02_purge_collision_and_corrupt_or_missing_profile_meta():
    """purge refuses cross-identity deletion; corrupt or missing profile_meta.json fails closed."""
    dirs = settings.get_target_dirs("Işık")
    (dirs.vault_dir / "mindset_summary.md").write_text("# Target Identity Secret", encoding="utf-8")

    # 1. Attempting to purge "Isik" when stored canonical is "Işık" must fail and preserve directory
    res_purge = runner.invoke(app, ["purge", "--target", "Isik", "--force"])
    assert res_purge.exit_code == 1
    assert dirs.base_dir.exists()
    assert (dirs.vault_dir / "mindset_summary.md").exists()

    # 2. Corrupt profile_meta.json blocks SDK reads fail-closed
    dirs.meta_file.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ProfileSlugCollisionError):
        settings.get_target_dirs("Işık", create=False)
    with pytest.raises(ProfileSlugCollisionError):
        CognitiveTwin("Işık").get_profile()

    # 3. Missing profile_meta.json on populated dir (without character.json name) blocks SDK reads fail-closed
    dirs.meta_file.unlink()
    with pytest.raises(ProfileSlugCollisionError):
        CognitiveTwin("Isik").get_profile()


def test_p0_03_oracle_rejects_interlocutor_and_social_json_filters_authors(tmp_path: Path):
    """Oracle must never treat [INTERLOCUTOR_CONTEXT] text as primary evidence; social JSON drops foreign authors."""
    dirs = settings.get_target_dirs("AttributionGuardTarget")
    (dirs.raw_data_dir / "dialogue_wa.md").write_text(
        "---\nvisibility: private_dialogue\nsource_type: whatsapp\n---\n\n"
        "# Diarized Dialogue: wa (whatsapp)\n\n"
        "[10:00] [INTERLOCUTOR_CONTEXT]: UnrelatedInterlocutorPhrase888 about nuclear submarine telemetry!\n"
        "[10:01] [TARGET_PRIMARY]: I only discuss software testing pipelines and release audits.\n",
        encoding="utf-8",
    )

    oracle = Oracle("AttributionGuardTarget", dirs)
    res_interlocutor = oracle.ask("What did they say about nuclear submarine telemetry UnrelatedInterlocutorPhrase888?")
    assert res_interlocutor["confidence_score"] == 0.0
    assert res_interlocutor["evidence_status"] == "NO_RELEVANT_EVIDENCE"
    assert res_interlocutor["primary_quotes"] == []

    # Social JSON with two distinct explicit authors
    social_json = tmp_path / "x_thread.json"
    social_json.write_text(
        json.dumps([
            {"author": "AttributionGuardTarget", "text": "We enforce strict empirical verification before shipping releases."},
            {"author": "AnotherUserB", "text": "ForeignAuthorStatement999 endorsing reckless unverified shortcuts!"},
        ]),
        encoding="utf-8",
    )
    ing_res = SocialContextIngestor("AttributionGuardTarget", dirs).ingest_social_text_file(social_json)
    assert ing_res["status"] == "OK"
    saved_blob = "\n".join(p.read_text(encoding="utf-8") for p in dirs.raw_data_dir.glob("social_*.md"))
    assert "empirical verification" in saved_blob
    assert "ForeignAuthorStatement999" not in saved_blob


def test_p1_01_evaluator_blocks_negation_reversal_and_duplicate_padding():
    """Evaluator must reject reversed ('never' removed) quotes, deduplicate identical quotes, and expose true ratio."""
    dirs = settings.get_target_dirs("QuoteParityTarget")
    (dirs.raw_data_dir / "policy.md").write_text(
        "[TARGET_PRIMARY]: The committee will never approve the proposal under unverified assumptions.",
        encoding="utf-8",
    )
    (dirs.vault_dir / "character.json").write_text(
        json.dumps({
            "name": "QuoteParityTarget",
            "postExamples": [
                "The committee will approve the proposal",
                "The committee will approve the proposal",
            ],
        }),
        encoding="utf-8",
    )

    res = ProfileEvaluator("QuoteParityTarget", dirs).evaluate_profile()
    assert res["metrics"]["citation_validity"]["quotes_checked"] == 1
    assert res["metrics"]["citation_validity"]["verified_in_corpus"] == 0
    assert res["metrics"]["citation_validity"]["score"] == 0.0
    # 1.7.0: hallucination_rate (1 minus the quote score) is gone; the quote count above says the same.
    assert "hallucination_rate" not in res["metrics"]


def test_p1_02_empty_stylometric_audit_and_psych_insights_honesty():
    """Empty corpus/candidate and empty PsychInsights profile must emit INSUFFICIENT_DATA / None / 0.0 honestly."""
    dirs = settings.get_target_dirs("EmptyScientificTarget")

    ev = ProfileEvaluator("EmptyScientificTarget", dirs)
    audit_empty_cand = ev.verify_stylometric_and_epistemic_fidelity("")
    assert audit_empty_cand["status"] == "INSUFFICIENT_DATA"
    assert audit_empty_cand["stylometric_jsd"] is None
    assert audit_empty_cand["stylometric_fidelity_score"] is None
    assert audit_empty_cand["referee_gate_passed"] is False
    assert audit_empty_cand["evidence_ledger"] == []

    # Real candidate against empty corpus is ALSO insufficient
    audit_empty_corp = ev.verify_stylometric_and_epistemic_fidelity("Empirical verification matters.")
    assert audit_empty_corp["status"] == "INSUFFICIENT_DATA"
    assert audit_empty_corp["stylometric_fidelity_score"] is None
    assert audit_empty_corp["referee_gate_passed"] is False

    # Empty PsychInsights profile must not return hardcoded 0.88 or claim "0% dissonance"
    report = PsychInsights("EmptyScientificTarget", dirs).generate_report()
    assert report["evidence_status"] == "INSUFFICIENT_DATA"
    assert report["confidence_score"] == 0.0
    assert "0% dissonance" not in report["dissonance_statement"]
    assert "not computed yet" in report["dissonance_statement"]


def test_p1_03_playlist_header_routes_to_cultural_signals_even_below_50_pct(tmp_path: Path):
    """Playlist: header inside export.txt must route tracks to cultural_signals.json without contaminating raw_data."""
    dirs = settings.get_target_dirs("PlaylistHeaderTarget")
    social_dir = tmp_path / "social_mix"
    social_dir.mkdir()
    (social_dir / "export.txt").write_text(
        "Playlist: Late Focus\n"
        "A curated focus selection saved from mobile player.\n"
        "Radiohead - Nude\n",
        encoding="utf-8",
    )

    res = SocialContextIngestor("PlaylistHeaderTarget", dirs).ingest_social_directory(social_dir)
    assert len(res) == 1
    assert res[0]["status"] == "OK"
    assert list(dirs.raw_data_dir.glob("*.md")) == []

    signals = load_cultural_signals(dirs.vault_dir)
    assert signals["playlists"][0]["title"] == "Late Focus"
    assert any(a["name"] == "Radiohead" for a in signals["top_artists"])


def test_p1_04_explainability_never_fabricates_disconnected_graph_path():
    """_find_graph_paths on 2-node 0-edge graph must return empty paths."""
    dirs = settings.get_target_dirs("DisconnectedTarget")
    (dirs.vault_dir / "concept_network.json").write_text(
        json.dumps({
            "nodes": [
                {"name": "DisconnectedTarget", "type": "Person"},
                {"name": "Algorithmic Governance", "type": "Concept"},
            ],
            "relationships": [],
        }),
        encoding="utf-8",
    )

    ee = ExplainabilityEngine("DisconnectedTarget", dirs)
    paths = ee._find_graph_paths("Target endorses Algorithmic Governance")
    assert paths == []


def test_p1_05_demo_profile_write_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tracked 'Target X' demo folder (with systems_doctrine.md) refuses accidental overwrites unless opted in."""
    demo_dir = settings.profiles_dir / "target_x"
    (demo_dir / "raw_data").mkdir(parents=True, exist_ok=True)
    (demo_dir / "vault").mkdir(parents=True, exist_ok=True)
    (demo_dir / "raw_data" / "systems_doctrine.md").write_text("# Doctrine\nOriginal content.", encoding="utf-8")
    (demo_dir / "vault" / "character.json").write_text('{"name": "Target X"}', encoding="utf-8")

    # Read access remains allowed
    twin = CognitiveTwin("Target X")
    assert twin.target_name == "Target X"

    # Write access / mutations raise ProfileSlugCollisionError by default
    with pytest.raises(ProfileSlugCollisionError):
        settings.get_target_dirs("Target X", create=True)

    with pytest.raises(ProfileSlugCollisionError):
        MindsetProfiler("Target X", vault_dir=demo_dir / "vault").build_profile({}, {"top_influential_concepts": []}, [])

    # Explicit opt-in environment variable lifts guard when intentionally regenerating demo
    monkeypatch.setenv("WHO_ALLOW_DEMO_WRITE", "1")
    allowed_dirs = settings.get_target_dirs("Target X", create=True)
    assert allowed_dirs.target_slug == "target_x"


def test_p1_06_neo4j_queries_strictly_scope_by_target_owner():
    """All Neo4j schema, delete, entity MERGE, and relationship MERGE queries must include target_owner."""
    dirs = settings.get_target_dirs("Neo4jScopedTarget")
    executed_queries = []

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def run(self, query: str, **params):
            executed_queries.append((query, params))

    class _FakeDriver:
        def verify_connectivity(self):
            return None

        def session(self, database: str = "neo4j"):
            return _FakeSession()

        def close(self):
            return None

    gs = GraphStore("Neo4jScopedTarget", vault_dir=dirs.vault_dir)
    gs.driver = _FakeDriver()
    gs.connected_to_neo4j = True
    gs._setup_schema()
    gs.store_graph(
        entities=[{"name": "Open Audits", "type": "Concept"}],
        relationships=[{"source": "Neo4jScopedTarget", "target": "Open Audits", "relation": "ADVOCATES"}],
        replace=True,
    )

    assert len(executed_queries) >= 4
    assert any("e.target_owner" in q for q, _ in executed_queries)
    merge_queries = [(q, p) for q, p in executed_queries if "MERGE (" in q or "DETACH DELETE" in q]
    assert len(merge_queries) == 3
    for q, p in merge_queries:
        assert "target_owner: $owner" in q
        assert p["owner"] == "Neo4jScopedTarget"


def test_p2_02_p3_01_and_bilimsel_karne_cli_na_backtest_conformal():
    """Verify CLI prints N/A for None hallucination rate, dead helper gone, backtest target-only, and Simulator honest label."""
    import who.config as cfg

    # P3-01: unused helper removed
    assert not hasattr(cfg, "_fallback_llm_generation")

    # P2-02: evaluate-profile renders N/A instead of 0.0% when quotes_checked == 0
    ev_dirs = settings.get_target_dirs("CLINaTarget")
    (ev_dirs.vault_dir / "character.json").write_text('{"name": "CLINaTarget"}', encoding="utf-8")
    res_cli = runner.invoke(app, ["evaluate-profile", "--target", "CLINaTarget"])
    assert res_cli.exit_code == 0
    assert "none stored" in res_cli.output and "%" not in res_cli.output

    # Bilimsel Karne 1: run_temporal_backtest strips [INTERLOCUTOR_CONTEXT] segments
    bt_dirs = settings.get_target_dirs("BacktestCleanTarget")
    (bt_dirs.raw_data_dir / "chat1.md").write_text(
        "[10:00] [INTERLOCUTOR_CONTEXT]: Positive cheerful happy agreement sentence one.\n"
        "[10:01] [INTERLOCUTOR_CONTEXT]: Another amazing wonderful cheerful happy agreement sentence two.\n",
        encoding="utf-8",
    )
    (bt_dirs.raw_data_dir / "chat2.md").write_text(
        "[10:02] [INTERLOCUTOR_CONTEXT]: More wonderful awesome interlocutor agreement sentence three.\n"
        "[10:03] [INTERLOCUTOR_CONTEXT]: Final cheerful interlocutor agreement sentence four.\n",
        encoding="utf-8",
    )
    bt = ProfileEvaluator("BacktestCleanTarget", bt_dirs).run_temporal_backtest()
    assert bt["is_prior_fallback"] is True

    # Bilimsel Karne 2: Simulator conformal_prediction_set_90 honestly declares uncalibrated model cumulative mass
    sim_dirs = settings.get_target_dirs("SimLabelTarget")
    # 1.7.0: the sweep no longer runs behind a command; its internal label is still checked until 1.8.
    sim_res = Simulator("SimLabelTarget", sim_dirs)._heuristic_sweep(
        "Proposal to sign open verification charter", iterations=5, random_seed=7
    )
    cps = sim_res["conformal_prediction_set_90"]
    assert cps["calibration_method"] == "model_cumulative_probability_mass_uncalibrated"
    assert cps["empirical_coverage_guaranteed"] is False
