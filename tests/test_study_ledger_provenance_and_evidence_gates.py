"""
who?? v1.2.0 Audit Roadmap Verification Suite:
- P0-1: Idempotent Bayesian study_ledger pooling & multi-study pairing guard
- P0-2: Cross-channel passage provenance, line spans, third-party & TR/EN indirect speech isolation
- P0-3: Pre-generation Oracle/TwinChat evidence gates & lexical feature-hashing offline embeddings
- P1-1: Observed-only CAPS matrix, filename-invariant holdout backtest, JSD vs epistemic support split, dual-stance dissonance
- P1-4: Whole-token word-boundary quote verifier (verbatim vs approximate vs unsupported)
- P1-5 / P1-6: Explicit SDK/MCP profile status lifecycle & full offline CLI + MCP E2E validation
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from who import CognitiveTwin
from who.cli import app
from who.config import settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.oracle import Oracle
from who.engine.quote_verifier import verify_quote_in_document
from who.engine.twin_chat import TwinChat
from who.harvest.dialogue_harvester import DialogueHarvester
from who.harvest.document_ingestor import DocumentIngestor
from who.harvest.web_harvester import WebHarvester
from who.learn.autonomous_researcher import AutonomousAcademicResearcher
from who.learn.feature_extractor import FeatureExtractor
from who.mcp_server import MCPServer
from who.providers.offline_provider import hash_embedding
from who.utils.provenance import extract_target_primary_passages
from who.utils.text_cleaner import search_raw_corpus_paragraphs
from who.vault.graph_builder import GraphBuilder

runner = CliRunner()


def _cos_sim(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1)) or 1e-9
    n2 = math.sqrt(sum(b * b for b in v2)) or 1e-9
    return dot / (n1 * n2)


def test_p0_1_academic_weight_idempotency_and_multistudy_guard(tmp_path: Path):
    """Repeated identical study inputs must not inflate N or confidence; multi-study abstracts must need review."""
    agent = AutonomousAcademicResearcher(
        output_dir=tmp_path / "skills",
        profiles_dir=tmp_path / "profiles",
    )

    single_finding = [{
        "behavioral_marker": "epistemic_humility",
        "correlated_psychometric": "Openness",
        "correlation_coefficient_r": 0.20,
        "sample_size_n": 100,
        "confidence_score": 0.80,
        "evidence_source": "DOI:10.1000/synthetic.single",
        "doi_url": "https://doi.org/10.1000/synthetic.single",
        "evidence_type": "QUANTITATIVE_EXTRACTED",
        "eligible_for_bayesian_update": True,
        "agent_reasoning_note": "Single study N=100, r=0.20",
    }]

    first = agent.update_scientific_weights(single_finding)
    latest = first
    for _ in range(9):
        latest = agent.update_scientific_weights(single_finding)

    entry = latest["calibrated_weights"]["epistemic_humility::Openness"]
    assert entry["sample_size_total"] == 100
    assert entry["confidence_score"] == 0.80
    assert entry["bayesian_updates_count"] == 1
    assert latest["meta"]["duplicate_findings_skipped"] == 1

    # Multi-study abstract must be marked NEEDS_REVIEW and never pooled
    multi = agent.extract_metrics_from_papers(
        papers=[{
            "title": "Two-Study Comparison of Closure",
            "abstract": "Study 1 (N=100) showed r=0.25, whereas Study 2 (N=200) showed r=0.45.",
            "doi": "DOI:10.1000/multi.study",
            "query_matched": "closure",
        }],
        anomalies=[{"marker": "high_need_for_cognitive_closure", "academic_keywords": ["closure"]}],
    )
    assert len(multi) == 1
    assert multi[0]["evidence_type"] == "NEEDS_REVIEW"
    assert multi[0]["pairing_status"] == "NEEDS_REVIEW"
    assert multi[0]["eligible_for_bayesian_update"] is False
    assert multi[0]["correlation_coefficient_r"] is None
    assert multi[0]["sample_size_n"] is None

    # Pre-existing catalog entry missing sample_size_total must never default to N=1000
    legacy_path = agent.weights_file
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps({
            "meta": {},
            "calibrated_weights": {
                "missing_n_marker::Trait": {
                    "behavioral_marker": "missing_n_marker",
                    "correlated_psychometric": "Trait",
                    "correlation_coefficient_r": 0.30,
                    "sample_size_total": None,
                    "confidence_score": 0.70,
                }
            },
        }),
        encoding="utf-8",
    )
    after_missing = agent.update_scientific_weights([{
        "behavioral_marker": "missing_n_marker",
        "correlated_psychometric": "Trait",
        "correlation_coefficient_r": 0.40,
        "sample_size_n": 120,
        "confidence_score": 0.82,
        "evidence_source": "DOI:10.1000/clean.n",
        "evidence_type": "QUANTITATIVE_EXTRACTED",
        "eligible_for_bayesian_update": True,
    }])
    assert after_missing["calibrated_weights"]["missing_n_marker::Trait"]["sample_size_total"] == 120


def test_p0_2_cross_channel_provenance_and_tr_en_indirect_speech_isolation(tmp_path: Path):
    """Document, web HTML, and dialogue channels isolate identical target sentences and block indirect/third-party prose."""
    target = "Ayşe Kaya"
    target_sent = "Her karardan önce deneysel doğrulama ve şeffaf denetim isteriz."
    interviewer_q = "Gazeteci: Neden tek taraflı devri hızla onaylamıyorsunuz?"

    # 1. Document channel
    doc_file = tmp_path / "interview.txt"
    doc_file.write_text(f"{interviewer_q}\nAyşe Kaya: {target_sent}\n", encoding="utf-8")
    doc_rec = DocumentIngestor(output_dir=tmp_path / "raw_doc", target_name=target, authorship="interview").ingest_file(doc_file)
    doc_target_texts = [p["text"] for p in doc_rec["target_passages"]]

    # 2. Web channel (mocked crawl4ai fallback / direct HTML parsing via BS4 response)
    html_payload = f"<html><title>Interview</title><body><p>{interviewer_q}</p><p>Ayşe Kaya: {target_sent}</p></body></html>"

    class _FakeResp:
        status_code = 200
        text = html_payload

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *args, **kwargs):
            return _FakeResp()

    with patch("who.harvest.web_harvester.httpx.AsyncClient", _FakeClient):
        web_rec = asyncio.run(
            WebHarvester(output_dir=tmp_path / "raw_web", target_name=target, authorship="interview").scrape_url(
                "https://example.org/interview"
            )
        )
    web_target_texts = [p["text"] for p in web_rec["target_passages"]]

    # 3. Dialogue channel
    chat_file = tmp_path / "chat.txt"
    chat_file.write_text(
        f"[2026-12-01, 10:00] Gazeteci: Neden tek taraflı devri hızla onaylamıyorsunuz?\n"
        f"[2026-12-01, 10:01] Ayşe Kaya: {target_sent}\n",
        encoding="utf-8",
    )
    DialogueHarvester(output_dir=tmp_path / "raw_chat", target_alias=target).parse_whatsapp(chat_file)
    chat_md = (tmp_path / "raw_chat" / "dialogue_chat.md").read_text(encoding="utf-8")
    chat_target_texts = [p["text"] for p in extract_target_primary_passages(chat_md, target_name=target)]

    assert doc_target_texts == [target_sent]
    assert web_target_texts == [target_sent]
    assert chat_target_texts == [target_sent]

    # TR/EN indirect speech and third_party narrative must be excluded from FeatureExtractor & Oracle
    tr_indirect = 'Onun "kesinlikle tüm koşulları kabul ediyorum" dediğini aktardı.'
    en_indirect = 'Reporters claimed that she said "we accept every unilateral concession".'
    assert FeatureExtractor._extract_target_body(f"{tr_indirect}\n{en_indirect}") == ""

    tp_file = tmp_path / "biography.md"
    tp_file.write_text("Observer note alleging SecretNarrative999 dominates her strategy.", encoding="utf-8")
    dirs = settings.get_target_dirs("ThirdPartyIsolation")
    DocumentIngestor(output_dir=dirs.raw_data_dir, target_name="ThirdPartyIsolation", authorship="third_party").ingest_file(tp_file)
    assert search_raw_corpus_paragraphs(dirs.raw_data_dir, "SecretNarrative999") == []
    with patch("who.engine.oracle.call_llm", side_effect=AssertionError("LLM must not be called for third_party docs")):
        res = Oracle("ThirdPartyIsolation", dirs).ask("What about SecretNarrative999?")
    assert res["evidence_status"] == "NO_RELEVANT_EVIDENCE"
    assert res["provider_invoked"] is False


def test_p0_3_pre_generation_gate_and_lexical_hash_embedding():
    """Oracle/TwinChat must never invoke LLM on empty evidence; failed chat claims stay out of history."""
    empty_dirs = settings.get_target_dirs("GateEmptyTarget")
    with patch("who.engine.oracle.call_llm", side_effect=AssertionError("Oracle must short-circuit before call_llm")):
        o_res = Oracle("GateEmptyTarget", empty_dirs).ask("What does GateEmptyTarget think about auditability?")
    assert o_res["evidence_status"] == "NO_RELEVANT_EVIDENCE"
    assert o_res["provider_invoked"] is False
    assert o_res["confidence_score"] == 0.0

    with patch("who.engine.twin_chat.call_llm", side_effect=AssertionError("TwinChat must short-circuit before call_llm")):
        chat = TwinChat("GateEmptyTarget", empty_dirs)
        reply = chat.respond("Tell me your concrete stance on regulatory audits.")
    assert "Insufficient" in reply
    assert chat.history == []
    assert chat.last_turn_diagnostics["history_committed"] is False
    assert chat.last_turn_diagnostics["provider_invoked"] is False

    # Populated corpus:
    # (A) If mocked LLM contradicts corpus while topic has verified quotes, grounded fallback repairs reply
    pop_dirs = settings.get_target_dirs("GatePopulatedTarget")
    (pop_dirs.raw_data_dir / "doc1.md").write_text(
        "We strongly support empirical governance and transparent audit protocols.",
        encoding="utf-8",
    )
    pop_chat = TwinChat("GatePopulatedTarget", pop_dirs)
    with patch("who.engine.twin_chat.call_llm", return_value="We reject empirical governance and transparent audit protocols."):
        repaired_reply = pop_chat.respond("Do you support audits?")
    assert "Based on my documented statements" in repaired_reply
    assert pop_chat.last_turn_diagnostics["referee_gate_passed"] is True
    assert pop_chat.last_turn_diagnostics["history_committed"] is True

    # (B) If mocked LLM hallucinates unsupported factual claim with no matching fallback quotes, reply is gated & omitted from history
    pop_chat_ungrounded = TwinChat("GatePopulatedTarget", pop_dirs)
    with patch("who.engine.twin_chat.call_llm", return_value="We exclusively endorse pineapple pizza investments everywhere."):
        gated_reply = pop_chat_ungrounded.respond("What is your stance on pineapple pizza investments?")
    assert "Unable to verify" in gated_reply
    assert pop_chat_ungrounded.history == []
    assert pop_chat_ungrounded.last_turn_diagnostics["referee_gate_passed"] is False
    assert pop_chat_ungrounded.last_turn_diagnostics["history_committed"] is False

    # Lexical feature-hashing embeddings must score inflected TR/EN similarity > 0.45 and unrelated < 0.20
    v_tr_a = hash_embedding("deneysel doğrulama ve şeffaf denetim süreçleri")
    v_tr_b = hash_embedding("deneysel doğrulanabilirlik ile şeffaf denetimler")
    v_unrel = hash_embedding("tropical mango smoothie ingredients kitchen blender")
    assert _cos_sim(v_tr_a, v_tr_b) > 0.45
    assert abs(_cos_sim(v_tr_a, v_unrel)) < 0.20


def test_p1_1_caps_unobserved_backtest_invariant_jsd_split_and_dissonance(tmp_path: Path):
    """Unobserved CAPS stays null; untimestamped holdout is filename-invariant; JSD vs epistemic support separate; co-occurrence != contradiction."""
    # 1. CAPS without crisis context
    fe = FeatureExtractor(output_dir=None)
    feats = fe.extract_features([
        "General neutral observation about routine community schedules and ordinary correspondence. "
        "Perhaps we can consider mutual dialogue and calm open collaboration in this community."
    ])
    crisis_ctx = feats["caps_contextual_matrix"]["contexts"]["HIGH_STAKES_CRISIS"]
    assert crisis_ctx["evidence_status"] == "UNOBSERVED_CONTEXT"
    assert crisis_ctx["dominant_posture"] is None
    assert crisis_ctx["if_then_signature"] is None
    assert not any(sig["if_context"] == "HIGH_STAKES_CRISIS" for sig in feats["caps_contextual_matrix"]["if_then_signatures"])

    # 2. Untimestamped backtest filename invariance
    dirs_a = settings.get_target_dirs("RenameInvariantA")
    (dirs_a.raw_data_dir / "a.md").write_text(
        "We collaborate through transparent consensus and empirical auditing.", encoding="utf-8"
    )
    (dirs_a.raw_data_dir / "b.md").write_text(
        "However, unilateral control must never override verifiable peer evidence.", encoding="utf-8"
    )
    bt_a = ProfileEvaluator("RenameInvariantA", dirs_a).run_temporal_backtest()

    dirs_b = settings.get_target_dirs("RenameInvariantB")
    (dirs_b.raw_data_dir / "z_renamed.md").write_text(
        "We collaborate through transparent consensus and empirical auditing.", encoding="utf-8"
    )
    (dirs_b.raw_data_dir / "a_renamed.md").write_text(
        "However, unilateral control must never override verifiable peer evidence.", encoding="utf-8"
    )
    bt_b = ProfileEvaluator("RenameInvariantB", dirs_b).run_temporal_backtest()

    assert bt_a["temporal_verified"] is False
    assert bt_a["split_method"] == "unindexed_document_lexical_holdout"
    assert bt_a["brier_score"] == bt_b["brier_score"]

    # 3. JSD vs Epistemic alignment separation
    st_dirs = settings.get_target_dirs("JsdVsSupportTarget")
    (st_dirs.raw_data_dir / "policy.md").write_text(
        "We support centralized governance because empirical evidence confirms accountability.",
        encoding="utf-8",
    )
    ev = ProfileEvaluator("JsdVsSupportTarget", st_dirs)
    supported_res = ev.verify_stylometric_and_epistemic_fidelity("We support centralized governance.")
    reversed_res = ev.verify_stylometric_and_epistemic_fidelity("We reject centralized governance.")

    assert supported_res["stylometric_alignment"]["stylometric_jsd"] <= 0.25
    assert reversed_res["stylometric_alignment"]["stylometric_jsd"] <= 0.25
    assert supported_res["epistemic_claim_support"]["alignment_status"] == "SUPPORTED"
    assert supported_res["referee_gate_passed"] is True
    assert reversed_res["epistemic_claim_support"]["alignment_status"] == "CONTRADICTED_BY_CORPUS"
    assert reversed_res["referee_gate_passed"] is False

    # 4. Neutral co-occurrence of tension terms must NOT emit CONTRADICTS edges
    gb = GraphBuilder("NeutralObserver")
    neutral_edges = gb._detect_cognitive_dissonance(
        entities=[{"name": "Gelenek", "type": "Concept"}, {"name": "Yenilikcilik", "type": "Concept"}],
        relationships=[],
    )
    assert neutral_edges == []
    assert len(gb.last_tension_candidates) == 1
    assert gb.last_tension_candidates[0]["relation"] == "CONCEPTUAL_TENSION_CANDIDATE"


def test_p1_4_word_boundary_quote_verifier():
    """Word-boundary quote verifier must reject prefix truncation ('reform' vs 'reformulation') and reconstruct spans cleanly."""
    doc_text = "Header line\n[TARGET_PRIMARY]: We support reformulation and empirical audits."
    trunc = verify_quote_in_document("We support reform", doc_text, source_id="doc.md")
    assert trunc["verified"] is False
    assert trunc["match_type"] == "unsupported"

    exact = verify_quote_in_document("We support reformulation", doc_text, source_id="doc.md")
    assert exact["verified"] is True
    assert exact["match_type"] == "verbatim"
    assert exact["source_id"] == "doc.md"
    assert exact["line_start"] == 2
    assert exact["reconstructed_span"] == "We support reformulation"


def test_p1_5_and_p1_6_profile_lifecycle_and_offline_cli_mcp_e2e(tmp_path: Path):
    """Profile states (NOT_FOUND, RAW_ONLY, CORRUPT_ARTIFACT) and full offline CLI -> MCP E2E flow work cleanly."""
    missing = CognitiveTwin("NonExistentProfile999").get_profile()
    assert missing["status"] == "NOT_FOUND"
    assert missing["cognitive_style"] is None
    assert missing["next_action"] is not None

    raw_only_dirs = settings.get_target_dirs("RawOnlyState")
    (raw_only_dirs.raw_data_dir / "note.md").write_text("Empirical observation text.", encoding="utf-8")
    raw_only = CognitiveTwin("RawOnlyState").get_profile()
    assert raw_only["status"] == "RAW_ONLY"
    assert raw_only["cognitive_style"] is None
    assert "raw_data" in raw_only["available_components"]

    corrupt_dirs = settings.get_target_dirs("CorruptFeaturesState")
    (corrupt_dirs.learned_skills_dir / "features.json").write_text("{corrupt_json", encoding="utf-8")
    corrupt_prof = CognitiveTwin("CorruptFeaturesState").get_profile()
    assert corrupt_prof["status"] == "CORRUPT_ARTIFACT"
    assert "features.json" in corrupt_prof["corrupt_artifacts"]
    assert len(corrupt_prof["warnings"]) >= 1

    # Full offline CLI + MCP E2E flow
    docs_in = tmp_path / "e2e_docs"
    docs_in.mkdir()
    target = "E2E Researcher"
    (docs_in / "interview.txt").write_text(
        "Interviewer: Why do you reject unverified shortcuts?\n"
        f"{target}: We support independent peer audit and advocate transparent evidence before any agreement.\n"
        f"{target}: Without verifiable empirical metrics, hasty consensus breaks institutional accountability.\n",
        encoding="utf-8",
    )

    h_res = runner.invoke(app, ["harvest", "--target", target, "--docs-dir", str(docs_in), "--authorship", "interview"])
    assert h_res.exit_code == 0, h_res.output
    l_res = runner.invoke(app, ["learn", "--target", target])
    assert l_res.exit_code == 0, l_res.output
    v_res = runner.invoke(app, ["build-vault", "--target", target])
    assert v_res.exit_code == 0, v_res.output
    a_res = runner.invoke(app, ["ask", "--target", target, "--prompt", "What is required before any agreement?"])
    assert a_res.exit_code == 0, a_res.output

    server = MCPServer()
    mcp_prof = server.execute_tool("who_get_profile", {"target": target})
    assert mcp_prof["status"] == "THIN"  # 1.7.0: a few sentences are under 100 words; still usable
    assert mcp_prof["own_words"] < 100
    assert "raw_data" in mcp_prof["available_components"]

    mcp_exp = server.execute_tool("who_explain", {"target": target, "claim": "Target supports peer audit before agreement"})
    assert mcp_exp["evidence_alignment_status"] == "SUPPORTED"
