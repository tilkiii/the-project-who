"""
Regression tests for the evidence-honesty and fail-clean fixes (bug hunt on 1.5.0).

All tests are offline: the provider is forced to `offline` by conftest, literature
repositories are mocked, and the fictional Target X demo profile is copied into the
isolated temporary profiles directory.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from who.cli import app
from who.config import settings
from who.engine.stance import analyze_stance, contradicts, is_verbatim_in, normalize_text

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SRC = REPO_ROOT / "profiles" / "target_x"

VERBATIM_QUOTE = (
    'Based on my documented statements: "Strategic trust is never granted on rhetoric or goodwill; '
    "I require empirical verification, transparent audit checkpoints, and symmetric skin-in-the-game "
    'commitments before endorsing any institutional or technical propos"'
)
OPPOSITE_CLAIM = "Strategic trust is granted on rhetoric and goodwill alone."
CONSISTENT_REPLY = (
    "Examining the parameter: a contract lacking an audit clause removes empirical verification and "
    "transparent telemetry from the governance structure. I reject unilateral exposures of this nature. "
    "Strategic trust requires verifiable audit checkpoints and symmetric skin-in-the-game commitments."
)


@pytest.fixture
def target_x():
    """Copy the fictional Target X demo profile into the isolated profiles dir."""
    if not DEMO_SRC.exists():
        pytest.skip("bundled Target X demo profile not present")
    dest = Path(settings.profiles_dir) / "target_x"
    shutil.copytree(DEMO_SRC, dest)
    return settings.get_target_dirs("Target X", create=False)


# --------------------------------------------------------------------------- C1: stance module
def test_stance_negation_applies_to_shared_claim():
    corpus = analyze_stance("Strategic trust is never granted on rhetoric or goodwill.")
    opposite = analyze_stance(OPPOSITE_CLAIM)
    assert contradicts(corpus, opposite)


def test_stance_negated_verb_does_not_negate_object():
    # "do not reject audits" is an endorsement of audits, not a denial of them.
    a = analyze_stance("We do not reject independent audit checkpoints.")
    b = analyze_stance("Independent audit checkpoints are required.")
    assert not contradicts(a, b)


def test_stance_unrelated_sentences_never_contradict():
    a = analyze_stance("Strategic trust is never granted on rhetoric or goodwill.")
    b = analyze_stance("I enjoy baking sourdough bread on weekends.")
    assert not contradicts(a, b)


def test_verbatim_detection_handles_quote_wrappers():
    corpus = normalize_text("Strategic trust is never granted on rhetoric or goodwill; I require empirical verification.")
    assert is_verbatim_in('"Strategic trust is never granted on rhetoric or goodwill"', corpus)


# --------------------------------------------------------------------------- C1: fidelity gate
def test_fidelity_never_flags_verbatim_corpus_quote(target_x):
    from who.engine.evaluator import ProfileEvaluator

    ev = ProfileEvaluator("Target X", target_x)
    res = ev.verify_stylometric_and_epistemic_fidelity(VERBATIM_QUOTE)
    assert res["epistemic_claim_support"]["alignment_status"] != "CONTRADICTED_BY_CORPUS"
    assert res["epistemic_claim_support"]["contradicting_quotes"] == []


def test_fidelity_does_not_flag_consistent_reply(target_x):
    from who.engine.evaluator import ProfileEvaluator

    ev = ProfileEvaluator("Target X", target_x)
    res = ev.verify_stylometric_and_epistemic_fidelity(CONSISTENT_REPLY)
    assert res["epistemic_claim_support"]["contradicting_quotes"] == []


def test_fidelity_flags_real_contradiction(target_x):
    from who.engine.evaluator import ProfileEvaluator

    ev = ProfileEvaluator("Target X", target_x)
    res = ev.verify_stylometric_and_epistemic_fidelity(OPPOSITE_CLAIM)
    assert res["epistemic_claim_support"]["contradicting_quotes"], "an opposite-stance claim must be flagged"


# --------------------------------------------------------------------------- H2: explain statuses
def test_explain_distinguishes_supported_contradicted_unrelated(target_x):
    from who import CognitiveTwin

    twin = CognitiveTwin("Target X")
    contradicted = twin.explain("Trusts proposals based on goodwill and rhetoric alone")
    unrelated = twin.explain("Enjoys baking sourdough bread on weekends")
    supported = twin.explain("Prioritizes empirical verification")

    assert contradicted["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"
    assert unrelated["evidence_alignment_status"] == "UNSUPPORTED"
    assert supported["evidence_alignment_status"] == "SUPPORTED"
    assert unrelated["evidence"]["supporting"] == 0
    assert contradicted["evidence"]["supporting"] == 0 < supported["evidence"]["supporting"]
    # Unrelated claims must not borrow quotes as "evidence".
    assert not unrelated.get("primary_evidence_quotes")


# --------------------------------------------------------------------------- H1: explain CLI shows the status
def test_explain_cli_shows_evidence_status(target_x):
    res = runner.invoke(app, ["explain", "-t", "Target X", "-c", "Enjoys baking sourdough bread on weekends"])
    assert res.exit_code == 0, res.output
    # 1.7.0: plain answer and passage counts instead of the status code and a percentage.
    assert "No evidence" in res.output
    assert "0 passages for, 0 against" in res.output
    assert "%" not in res.output


# --------------------------------------------------------------------------- H4: missing targets fail cleanly
@pytest.mark.parametrize(
    "args",
    [
        ["ask", "-t", "Nobody Here", "-p", "What do you think?"],
        ["explain", "-t", "Nobody Here", "-c", "Prioritizes verification"],
        ["simulate", "-t", "Nobody Here", "-s", "A partner changes the contract."],
        ["compose", "-t", "Nobody Here", "-g", "Propose a meeting"],
        ["psych-insights", "-t", "Nobody Here"],
        ["evaluate-profile", "-t", "Nobody Here"],
        ["topics", "-t", "Nobody Here"],
        ["graph", "-t", "Nobody Here"],
        ["chat", "-t", "Nobody Here"],
        ["arena", "-t", "Nobody Here,Also Nobody", "-p", "x"],
    ],
)
def test_commands_fail_cleanly_for_missing_target(args):
    res = runner.invoke(app, args, input="exit\n")
    assert res.exit_code != 0, res.output
    assert "not found" in res.output.lower()
    assert not (Path(settings.profiles_dir) / "nobody_here").exists()


def test_empty_target_rejected():
    res = runner.invoke(app, ["ask", "-t", "", "-p", "x"])
    assert res.exit_code == 2
    assert "must not be empty" in res.output


def test_mcp_tool_on_missing_target_returns_not_found():
    from who.mcp_server import MCPServer

    mcp = MCPServer()
    resp = mcp.handle_request({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": "who_explain", "arguments": {"target": "Nobody Here", "claim": "x"}},
    })
    assert resp["error"]["code"] == -32004


def test_mcp_tool_missing_argument_is_reported():
    from who.mcp_server import MCPServer

    mcp = MCPServer()
    resp = mcp.handle_request({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call",
        "params": {"name": "who_explain", "arguments": {}},
    })
    assert "error" in resp
    assert "Missing required argument" in json.dumps(resp)


# --------------------------------------------------------------------------- H3: legacy graph metrics
def test_graph_reads_legacy_metrics_schema(target_x):
    res = runner.invoke(app, ["graph", "-t", "Target X"])
    assert res.exit_code == 0, res.output
    assert "Legacy graph metrics file" in res.output
    legacy = json.loads((target_x.vault_dir / "graph_metrics.json").read_text(encoding="utf-8"))
    first = (legacy.get("top_influencers") or [{}])[0].get("name")
    if first:
        assert first in res.output


# --------------------------------------------------------------------------- H5: no placeholder papers
def test_research_returns_no_results_instead_of_baseline_papers(tmp_path):
    from who.learn.autonomous_researcher import AutonomousAcademicResearcher

    agent = AutonomousAcademicResearcher(output_dir=tmp_path, profiles_dir=tmp_path / "profiles")
    res = agent.research_topic("Bayesian mechanism design", sources=["arxiv"], limit=1)
    assert res["papers"] == []
    assert res["status"] == "NO_RESULTS"


def test_research_reports_failed_repositories(tmp_path, monkeypatch):
    from who.learn.autonomous_researcher import AutonomousAcademicResearcher

    agent = AutonomousAcademicResearcher(output_dir=tmp_path, profiles_dir=tmp_path / "profiles")

    def _boom(q, max_results=3):
        agent._note_source_error("arXiv", RuntimeError("HTTP 429"))
        return []

    monkeypatch.setattr(agent, "query_arxiv", _boom)
    res = agent.research_topic("Bayesian mechanism design", sources=["arxiv"], limit=1)
    assert res["status"] == "FAILED"
    assert res["papers"] == []
    assert any("429" in str(e) for e in res["source_errors"])


def test_research_cli_failed_status_exits_nonzero(monkeypatch):
    from who.learn.autonomous_researcher import AutonomousAcademicResearcher

    def _boom(self, q, max_results=3):
        self._note_source_error("arXiv", RuntimeError("HTTP 503"))
        return []

    monkeypatch.setattr(AutonomousAcademicResearcher, "query_arxiv", _boom)
    res = runner.invoke(app, ["research", "-q", "mechanism design", "-s", "arxiv", "-n", "1"])
    assert res.exit_code == 1
    assert "FAILED" in res.output
    assert "503" in res.output


# --------------------------------------------------------------------------- H9: ingest needs a topic + provenance
def _writable_target(name: str = "Research Target"):
    d = settings.get_target_dirs(name)
    (d.raw_data_dir / "doc.md").write_text(
        f"{name}: we require empirical verification before any agreement.", encoding="utf-8"
    )
    return d


def test_research_ingest_requires_explicit_topic():
    _writable_target()
    res = runner.invoke(app, ["research", "-t", "Research Target", "-s", "arxiv", "--ingest"])
    assert res.exit_code == 2
    assert "--topic" in res.output


def test_research_ingest_writes_provenance_and_manifest(monkeypatch):
    from who.learn.autonomous_researcher import AutonomousAcademicResearcher

    d = _writable_target()
    monkeypatch.setattr(AutonomousAcademicResearcher, "query_arxiv", lambda self, q, max_results=3: [{
        "title": "Audit Mechanisms in Institutional Trust",
        "authors": ["C. Author"],
        "year": "2022",
        "doi": "arXiv:2201.00003",
        "doi_or_url": "https://arxiv.org/abs/2201.00003",
        "abstract": "Audit mechanisms and institutional trust.",
        "repository": "arXiv",
    }])
    res = runner.invoke(app, ["research", "-t", "Research Target", "-q", "audit mechanisms", "-s", "arxiv", "-n", "1", "--ingest"])
    assert res.exit_code == 0, res.output

    files = list(d.raw_data_dir.glob("academic_*.md"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert text.startswith("---\nwho_provenance: trusted_v1\n")
    assert "authorship_mode: third_party" in text
    assert "speaker: BIBLIOGRAPHIC_CONTEXT" in text
    assert "research_query: audit mechanisms" in text

    manifest = json.loads((d.vault_dir / "source_manifest.json").read_text(encoding="utf-8"))
    names = [s.get("file_name") for s in manifest.get("sources", []) if s.get("status") == "active"]
    assert files[0].name in names


# --------------------------------------------------------------------------- H6: example 05 handles both schemas
def test_example_05_prints_ensemble_schema(capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("ex05", REPO_ROOT / "examples" / "05_monte_carlo_negotiation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.print_ensemble({
        "method": "evidence_bootstrap_ensemble",
        "status": "OK",
        "samples_run": 4,
        "valid_samples": 4,
        "evidence_pool_size": 6,
        "dominant_stance": "COUNTER",
        "stance_counts": {"COUNTER": 3, "WALK_AWAY": 1},
        "citations_total": 5,
        "citations_invalid": 0,
        "stance_support": {"COUNTER": {"example_reaction": "I reject this.", "top_passages": []}},
        "interpretation": "The counts show how consistent the texts are.",
    })
    out = capsys.readouterr().out
    assert "COUNTER" in out
    assert "3 of 4" in out
    assert "%" not in out
    assert "None" not in out


# --------------------------------------------------------------------------- H7: compose grounding
def test_compose_prompts_are_grounded_in_profile(target_x, monkeypatch):
    import who.engine.composer as composer_mod

    prompts = []

    def _fake_llm(prompt, *a, **k):
        prompts.append(prompt)
        return "draft"

    monkeypatch.setattr(composer_mod, "call_llm", _fake_llm)
    monkeypatch.setattr(composer_mod, "provider_missing", lambda: False)  # 1.7.0: compose needs a provider
    res = composer_mod.Composer("Target X", target_x).compose_outreach("Propose a joint research audit framework")
    assert len(prompts) == 3
    mindset_head = (target_x.vault_dir / "mindset_summary.md").read_text(encoding="utf-8").strip()[:60]
    for p in prompts:
        assert "individual person, not a company" in p
        assert "Do not invent statistics" in p
        assert mindset_head in p
    assert res["grounding"]["mindset_summary_used"] is True


# --------------------------------------------------------------------------- H8: psych-insights sanitizer
def test_psych_insights_strips_unverified_statistics_and_citations():
    from who.engine.psych_insights import _strip_unverified_scholarship

    text = (
        "Need for closure maps to rigidity (r = 0.84). Loss aversion (r=0.31). "
        "See doi:10.1234/fake.5678 and 10.1037/real.0001."
    )
    weights = [{"r": 0.31, "doi": "DOI:10.1037/real.0001"}]
    cleaned, removed = _strip_unverified_scholarship(text, weights, [])
    assert "0.84" not in cleaned
    assert "10.1234/fake.5678" not in cleaned
    assert "r=0.31" in cleaned
    assert "10.1037/real.0001" in cleaned
    assert removed == 2


# --------------------------------------------------------------------------- medium fixes
def test_unknown_provider_override_warns(monkeypatch, caplog):
    from who.providers.manager import ProviderManager, provider_manager

    ProviderManager._warned_messages.clear()
    monkeypatch.setenv("WHO_PROVIDER", "bogus")
    with caplog.at_level("WARNING"):
        provider_manager.detect_active_provider()
        provider_manager.detect_active_provider()
    hits = [r for r in caplog.records if "Unknown provider 'bogus'" in r.getMessage()]
    assert len(hits) == 1


def test_offline_fallback_notice_names_failed_provider(monkeypatch):
    import who.config as cfg

    class _Failing:
        provider_id = "gemini"
        display_name = "Google Gemini"

        def generate(self, **kw):
            raise RuntimeError("All Gemini candidate models failed to generate content. Last error: API key not valid")

    real_get = cfg.provider_manager.get_provider
    monkeypatch.setattr(cfg.provider_manager, "get_provider", lambda pid=None: real_get("offline") if pid == "offline" else _Failing())
    monkeypatch.delenv("WHO_STRICT_PROVIDER", raising=False)
    out = cfg.call_llm("Who are you?")
    assert "Configure an API key" not in out


def test_strict_provider_error_is_clean(monkeypatch):
    import who.config as cfg

    class _Failing:
        provider_id = "gemini"
        display_name = "Google Gemini"

        def generate(self, **kw):
            raise RuntimeError("boom")

    monkeypatch.setattr(cfg.provider_manager, "get_provider", lambda pid=None: _Failing())
    monkeypatch.setenv("WHO_STRICT_PROVIDER", "1")
    with pytest.raises(cfg.ProviderCallError):
        cfg.call_llm("x")


def test_gemini_error_redacts_api_key(monkeypatch):
    from who.providers.gemini_provider import GeminiProvider

    prov = GeminiProvider()
    monkeypatch.setattr(prov, "_client", None, raising=False)
    monkeypatch.setattr(prov, "_init_sdk", lambda: None)  # with the SDK installed this test asked Google
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFAKEKEY123")

    def _rest(**kw):
        raise RuntimeError("Client error 400 for url https://x/v1beta/models/m:generateContent?key=AIzaFAKEKEY123")

    monkeypatch.setattr(prov, "_generate_rest", _rest)
    with pytest.raises(RuntimeError) as exc:
        prov.generate("hi")
    assert "AIzaFAKEKEY123" not in str(exc.value)


def test_chat_rejects_unknown_mode(target_x):
    res = runner.invoke(app, ["chat", "-t", "Target X", "-m", "bogusmode"], input="exit\n")
    assert res.exit_code == 2
    assert "Invalid --mode" in res.output


def test_purge_refuses_protected_demo(target_x, monkeypatch):
    monkeypatch.delenv("WHO_ALLOW_DEMO_WRITE", raising=False)
    res = runner.invoke(app, ["purge", "-t", "Target X", "-f"])
    assert res.exit_code == 1
    assert "read-only" in res.output
    assert target_x.base_dir.exists()


def test_drift_without_feature_baseline_is_insufficient(target_x, monkeypatch):
    from who.learn.drift_detector import TemporalDriftDetector

    det = TemporalDriftDetector("Target X", target_x)
    baseline = det._load_baseline_metrics()
    assert baseline["baseline_from_profile"] is False


def test_simulation_footer_does_not_claim_brier_verification():
    src = (REPO_ROOT / "src" / "who" / "engine" / "simulator.py").read_text(encoding="utf-8")
    assert "out-of-sample Brier verification" not in src
