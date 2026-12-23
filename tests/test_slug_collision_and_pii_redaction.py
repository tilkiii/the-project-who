"""
who?? v1.1.2 Round-2 Audit Regression Suite.
Verifies:
- P0-01: Read-path slug collision guard & canonical stored name resolution in CognitiveTwin
- P1-02: Narrowed .gitignore/.dockerignore allowlist for profiles/target_x/ (7 files only)
- P1-03: Full PII redaction across all 4 Vision screenshot fields persisted in cultural_signals.json
- P1-04: OfflineProvider never outputs hardcoded 85% or claims corpus analysis on empty freeform mindset requests
- P2-02: MANIFEST.in includes tests/conftest.py and limits profiles/ to demo allowlist
- P2-03: purge surfaces remaining shared files in arena_debates/ and social_graphs/
- P3-01: TopicMapper preserves English capital 'I' ('Institutional' -> 'institutional') without corrupting ASCII text
- Bilimsel Karne:
  * ExplainabilityEngine status-accurate required_phrasing for UNSUPPORTED / TOPICAL_OVERLAP_ONLY / CONTESTED
  * Target X character.json postExamples match verified excerpts in systems_doctrine.md
  * ProfileEvaluator validates quotes per single target-only document (rejects cross-doc word soup & interlocutor leakage)
  * FeatureExtractor credible interval exposes interval_method='beta_normal_approximation'
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from who import CognitiveTwin
from who.cli import app
from who.config import ProfileSlugCollisionError, settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.harvest.social_context_ingestor import SocialContextIngestor, load_cultural_signals
from who.learn.feature_extractor import FeatureExtractor
from who.learn.topic_mapper import TopicMapper
from who.providers.offline_provider import OfflineProvider

runner = CliRunner()
_REPO_ROOT = Path(__file__).resolve().parent.parent

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_p0_01_read_path_blocks_display_collision_and_uses_canonical_slug_name():
    """Read paths must reject mismatched display names (Isik vs Işık) and resolve canonical name on slug lookup."""
    dirs = settings.get_target_dirs("Işık")
    (dirs.vault_dir / "mindset_summary.md").write_text("# Private Marker 991\nStrict verification.", encoding="utf-8")

    # Conflicting display name must raise on read too (zero cross-person data leak)
    with pytest.raises(ProfileSlugCollisionError):
        settings.get_target_dirs("Isik", create=False)

    with pytest.raises(ProfileSlugCollisionError):
        CognitiveTwin("Isik").get_profile()

    # Intentional exact slug lookup works and reports the stored canonical identity
    twin = CognitiveTwin("isik")
    assert twin.target_name == "Işık"
    profile = twin.get_profile()
    assert profile["name"] == "Işık"
    assert "Private Marker 991" in profile["mindset_summary"]


def test_p1_02_gitignore_allowlist_restricts_target_x_to_demo_files():
    """git check-ignore must keep the 9 Target X demo files tracked while ignoring ad-hoc artifacts."""
    allowed_paths = [
        "profiles/.gitkeep",
        "profiles/target_x/learned_skills/generated_mapping_skill.json",
        "profiles/target_x/raw_data/systems_doctrine.md",
        "profiles/target_x/vault/character.json",
        "profiles/target_x/vault/chroma/local_vector_index.json",
        "profiles/target_x/vault/chroma/vector_index_meta.json",
        "profiles/target_x/vault/concept_network.json",
        "profiles/target_x/vault/graph_metrics.json",
        "profiles/target_x/vault/knowledge_graph.json",
        "profiles/target_x/vault/mindset_summary.md",
    ]
    for rel in allowed_paths:
        res = subprocess.run(
            ["git", "check-ignore", "--no-index", rel],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 1, f"Expected tracked allowlist file NOT ignored: {rel}"

    disallowed_paths = [
        "profiles/target_x/raw_data/new-session-notes.md",
        "profiles/target_x/vault/cultural_signals.json",
        "social_inputs/posts.json",
    ]
    for rel in disallowed_paths:
        res = subprocess.run(
            ["git", "check-ignore", "--no-index", rel],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Expected ad-hoc experiment file TO BE ignored: {rel}"


def test_p1_03_vision_redacts_pii_across_all_four_fields(tmp_path: Path):
    """PII in observed_themes, presentation_style, captions, and summary must all be redacted before persistence."""
    dirs = settings.get_target_dirs("VisionPIITarget")
    shot = tmp_path / "ig_profile.png"
    shot.write_bytes(_PNG_1X1)

    vision_payload = json.dumps({
        "platform": "instagram",
        "observed_themes": ["studio design reach user.secret@example.com", "coffee"],
        "presentation_style": "minimalist card listing +90 532 555 0199",
        "extracted_bio_or_captions": ["Contact user.secret@example.com for studio inquiries today."],
        "observable_summary": "Profile screenshot shows user.secret@example.com and +90 532 555 0199.",
    })
    with patch("who.harvest.social_context_ingestor.call_llm_vision", return_value=vision_payload):
        res = SocialContextIngestor("VisionPIITarget", dirs).ingest_social_screenshot(shot)
    assert res["status"] == "OK"

    signals_raw = json.dumps(load_cultural_signals(dirs.vault_dir), ensure_ascii=False)
    assert "user.secret@example.com" not in signals_raw
    assert "+90 532 555 0199" not in signals_raw
    assert "[REDACTED_EMAIL]" in signals_raw
    assert "[REDACTED_PHONE]" in signals_raw


def test_p1_04_offline_provider_no_fabricated_85_confidence():
    """Freeform mindset prompt on OfflineProvider must never fabricate 85% confidence or primary corpus analysis."""
    out = OfflineProvider().generate("generate a mindset profile")
    assert "85%" not in out
    assert "Derived from primary corpus analysis" not in out
    assert "N/A" in out or "Offline" in out


def test_p2_02_manifest_includes_conftest_and_demo_allowlist():
    """MANIFEST.in must include tests/conftest.py so sdist preserves test isolation."""
    manifest = (_REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "include tests/conftest.py" in manifest
    assert "recursive-include tests *.py" in manifest
    assert "profiles/target_x/vault/character.json" in manifest


def test_p2_03_purge_lists_remaining_shared_arena_and_graph_files():
    """who purge must warn user about leftover shared files in arena_debates and social_graphs."""
    target = "SharedArtifactTarget"
    dirs = settings.get_target_dirs(target)
    (dirs.vault_dir / "mindset_summary.md").write_text("# Target", encoding="utf-8")

    arena_dir = Path(settings.profiles_dir) / "arena_debates"
    arena_dir.mkdir(parents=True, exist_ok=True)
    arena_file = arena_dir / "debate_shared_artifact_target.json"
    arena_file.write_text(json.dumps({"participants": [target, "Other"]}), encoding="utf-8")

    sg_dir = Path(settings.profiles_dir) / "social_graphs"
    sg_dir.mkdir(parents=True, exist_ok=True)
    sg_file = sg_dir / "network_alliance.json"
    sg_file.write_text(json.dumps({"nodes": [target, "Other"]}), encoding="utf-8")

    res = runner.invoke(app, ["purge", "--target", target, "--force"])
    assert res.exit_code == 0
    assert not dirs.base_dir.exists()
    assert "Remaining Shared Artifacts" in res.output
    assert "debate_shared_artifact_target.json" in res.output
    assert "network_alliance.json" in res.output


def test_p3_01_topic_mapper_preserves_english_capital_i_and_turkish_words():
    """TopicMapper fallback must lowercase ASCII 'Institutional' cleanly and preserve Turkish keywords."""
    tm = TopicMapper()
    res = tm._fallback_topic_modeling(
        [
            "Institutional accountability requires şeffaflık across empirical evaluations.",
            "Institutional standards and ölçülebilir metrics verify şeffaflık outcomes.",
        ],
        nr_topics=4,
    )
    all_kws = {kw for t in res["topics"] for kw in t.get("keywords", [])}
    assert "institutional" in all_kws
    assert "ınstitutional" not in all_kws
    assert any(k in all_kws for k in ("şeffaflık", "ölçülebilir"))


def test_bilimsel_karne_explainability_target_x_evaluator_and_interval_label():
    """Cover unsupported explain phrasing, Target X verbatim quotes, per-doc evaluator grounding, and CI label."""
    # 1. ExplainabilityEngine UNSUPPORTED must not claim "plausible alignment"
    empty_dirs = settings.get_target_dirs("UnsupportedExplainTarget")
    exp = ExplainabilityEngine("UnsupportedExplainTarget", empty_dirs).explain_claim("Arbitrary unbacked hypothesis")
    assert exp["evidence_alignment_status"] == "UNSUPPORTED"
    assert exp["evidence"]["supporting"] == 0
    assert "plausible alignment" not in exp["required_phrasing"].lower()
    assert "say nothing that supports this claim" in exp["required_phrasing"]  # 1.7.0 plain wording

    # 2. Target X character.json postExamples must appear verbatim in systems_doctrine.md
    tx_char = json.loads((_REPO_ROOT / "profiles" / "target_x" / "vault" / "character.json").read_text(encoding="utf-8"))
    tx_doc = (_REPO_ROOT / "profiles" / "target_x" / "raw_data" / "systems_doctrine.md").read_text(encoding="utf-8")
    assert len(tx_char["postExamples"]) == 3
    for q in tx_char["postExamples"]:
        assert q in tx_doc

    # 3. ProfileEvaluator rejects stitched cross-doc or interlocutor-only quotes, accepts genuine single-doc quote
    ev_dirs = settings.get_target_dirs("SingleDocEvalTarget")
    (ev_dirs.raw_data_dir / "doc1.md").write_text(
        "[INTERLOCUTOR_CONTEXT]: ScatteredInterlocutorAlpha ScatteredInterlocutorBeta\n"
        "[TARGET_PRIMARY]: AlphaToken empirical governance requires transparent telemetry checkpoints.\n",
        encoding="utf-8",
    )
    (ev_dirs.raw_data_dir / "doc2.md").write_text(
        "[TARGET_PRIMARY]: BetaToken verifiable cryptographic audit preserves accountability.\n",
        encoding="utf-8",
    )
    # Cross-doc stitched quote + interlocutor quote -> 0 verified; genuine single-doc quote -> 1 verified
    (ev_dirs.vault_dir / "character.json").write_text(
        json.dumps({
            "name": "SingleDocEvalTarget",
            "postExamples": [
                "AlphaToken telemetry BetaToken cryptographic",
                "ScatteredInterlocutorAlpha ScatteredInterlocutorBeta",
                "AlphaToken empirical governance requires transparent telemetry checkpoints.",
            ],
        }),
        encoding="utf-8",
    )
    ev_res = ProfileEvaluator("SingleDocEvalTarget", ev_dirs).evaluate_profile()
    assert ev_res["metrics"]["citation_validity"]["verified_in_corpus"] == 1
    assert ev_res["metrics"]["citation_validity"]["score"] == pytest.approx(0.33, abs=0.01)

    # 4. FeatureExtractor interval_method honesty
    ci_res = FeatureExtractor._compute_bayesian_credible_interval(4, 4, total_words=100)
    assert ci_res["interval_method"] == "beta_normal_approximation"
