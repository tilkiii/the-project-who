"""
who?? v1.1.1 Audit Regression Suite.
Verifies every P0, P1, P2, P3, and Scientific Calibration fix from the v1.1.0 audit:
- P0-01: Strict speaker matching (rejects partial first-name, extended name, 'Primary Support', generic 'Me')
- P0-02: Multi-line WhatsApp interlocutor isolation + target-only TTR / build-vault invariance
- P0-03: Single-line 'Artist - Track' export.txt isolated to cultural_signals.json
- P0-04: Slug collision protection ('Işık' vs 'Isik') via profile_meta.json
- P1-01: Evaluator never awards RESEARCH_GRADE without verified quotes, chunks, and empirical holdout
- P1-02: AutonomousAcademicResearcher binds r/p/N strictly by matching DOI/paper title (order-invariant)
- P1-03 & P3-01: Chronomics skips undated/date-only/unanchored VTT docs; parses anchored VTT text & inline ISO lines
- P1-04: Relative path keys prevent nested overwrites; 0-ingested CLI harvest exits non-zero; Spotify-only hint
- P1-05: build-vault with deleted source purges removed text from character.json, vector index, and concept graph
- P1-06: Oracle relevance floor (0.0 unrelated) & ExplainabilityEngine stance contradiction detection
- P2-01 & P2-02: 100+ track Spotify full aggregates & empty Vision '{}' rejected honestly
- Beta-Binomial neutral-word invariance & Simulator unbacked confidence floor < 0.50
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from who.cli import app
from who.config import ProfileSlugCollisionError, settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.simulator import Simulator
from who.harvest.dialogue_harvester import DialogueHarvester
from who.harvest.document_ingestor import DocumentIngestor
from who.harvest.social_context_ingestor import SocialContextIngestor, load_cultural_signals
from who.learn.autonomous_researcher import AutonomousAcademicResearcher
from who.learn.chronomics import CognitiveChronomics
from who.learn.feature_extractor import FeatureExtractor

runner = CliRunner()

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_p0_01_strict_speaker_matching(tmp_path: Path):
    """Target speaker matching must reject first-name-only, extended surnames, 'Primary Support', and implicit 'Me'."""
    dh = DialogueHarvester(output_dir=tmp_path / "out", target_alias="Ayşe Kaya")
    assert dh.is_target_speaker("Ayşe Kaya") is True
    assert dh.is_target_speaker("ayşe kaya") is True
    assert dh.is_target_speaker("Primary Support") is False
    assert dh.is_target_speaker("Ayşe Kaya Demir") is False
    assert dh.is_target_speaker("Ayşe") is False
    assert dh.is_target_speaker("Me") is False
    assert dh.is_target_speaker("[TARGET_PRIMARY]") is True

    dh_multi = DialogueHarvester(output_dir=tmp_path / "out2", target_alias="Ayşe Kaya, Ayşe")
    assert dh_multi.is_target_speaker("Ayşe") is True
    assert dh_multi.is_target_speaker("Ayşe Kaya") is True
    assert dh_multi.is_target_speaker("Ayşe Kaya Demir") is False
    assert dh_multi.is_target_speaker("Primary Support") is False


def test_p0_02_multiline_whatsapp_and_target_only_invariance(tmp_path: Path):
    """Multi-line interlocutor messages stay isolated across FeatureExtractor TTR, divergence, and build-vault."""
    wa_a = tmp_path / "chat_a.txt"
    wa_a.write_text(
        "12/05/2025, 10:15 - Alex: Are we shipping on Friday?\n"
        "Amazing awesome wonderful positive energy team spirit!\n"
        "12/05/2025, 10:16 - TargetUser: Verification failed. Broken audit check requires complete halt before launch.\n"
        "12/05/2025, 10:17 - TargetUser: Empirical latency benchmarks prove regression in core validation logic.\n",
        encoding="utf-8",
    )
    wa_b = tmp_path / "chat_b.txt"
    wa_b.write_text(
        "12/05/2025, 10:15 - Alex: Completely different question with twenty unrelated buzzwords?\n"
        "Quantum orchestra synergy moonlight espresso glaciervelvet horizon catalyst gratitude!\n"
        "Wonderful amazing joyful celebration brilliance harmony fellowship triumph!\n"
        "12/05/2025, 10:16 - TargetUser: Verification failed. Broken audit check requires complete halt before launch.\n"
        "12/05/2025, 10:17 - TargetUser: Empirical latency benchmarks prove regression in core validation logic.\n",
        encoding="utf-8",
    )

    dh_a = DialogueHarvester(output_dir=tmp_path / "out_a", target_alias="TargetUser")
    dh_b = DialogueHarvester(output_dir=tmp_path / "out_b", target_alias="TargetUser")
    dh_a.parse_whatsapp(wa_a)
    dh_b.parse_whatsapp(wa_b)

    md_a = (tmp_path / "out_a" / "dialogue_chat_a.md").read_text(encoding="utf-8")
    md_b = (tmp_path / "out_b" / "dialogue_chat_b.md").read_text(encoding="utf-8")

    # Every continuation line of interlocutor has explicit [INTERLOCUTOR_CONTEXT] tag
    assert "[INTERLOCUTOR_CONTEXT]: Amazing awesome" in md_a
    assert "[INTERLOCUTOR_CONTEXT]: Quantum orchestra" in md_b

    public_doc = {
        "file_name": "social_ig.md",
        "visibility": "public_persona",
        "source_type": "social_public_text",
        "content": (
            "---\nvisibility: public_persona\n---\n\n"
            "Grateful and excited to share collaborative open standards, transparent empirical audits, "
            "and positive architecture milestones with peers across communities."
        ),
    }
    fe = FeatureExtractor()
    feat_a = fe.extract_features(
        [md_a, public_doc["content"]],
        documents=[{"file_name": "dialogue_chat_a.md", "visibility": "private_dialogue", "content": md_a}, public_doc],
    )
    feat_b = fe.extract_features(
        [md_b, public_doc["content"]],
        documents=[{"file_name": "dialogue_chat_b.md", "visibility": "private_dialogue", "content": md_b}, public_doc],
    )

    assert feat_a["corpus_stats"]["total_words"] == feat_b["corpus_stats"]["total_words"]
    assert feat_a["corpus_stats"]["type_token_ratio"] == feat_b["corpus_stats"]["type_token_ratio"]
    assert feat_a["public_vs_private_divergence"]["private_metrics"] == feat_b["public_vs_private_divergence"]["private_metrics"]
    assert "glaciervelvet" not in md_a

    # CLI learn + build-vault must exclude multi-line legacy interlocutor text from postExamples & concept_network
    target = "MultilineGuard"
    dirs = settings.get_target_dirs(target)
    (dirs.raw_data_dir / "dialogue_legacy.md").write_text(
        "# Diarized Dialogue: legacy (whatsapp)\n\n"
        "[10:00] [INTERLOCUTOR_CONTEXT]: First interlocutor line.\n"
        "SecretInterlocutorContinuationPhraseThatMustNeverLeakIntoVaultOrQuotes.\n"
        "[10:01] [TARGET_PRIMARY]: Target requires strict empirical verification and explicit telemetry before deployment.\n",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["learn", "--target", target]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", target]).exit_code == 0

    char_blob = (dirs.vault_dir / "character.json").read_text(encoding="utf-8")
    graph_blob = (dirs.vault_dir / "concept_network.json").read_text(encoding="utf-8")
    assert "SecretInterlocutorContinuationPhrase" not in char_blob
    assert "SecretInterlocutorContinuationPhrase" not in graph_blob


def test_p0_03_single_line_spotify_txt_isolation(tmp_path: Path):
    """Single-line 'Artist - Track' without filename hint must go to cultural_signals.json, never raw_data."""
    dirs = settings.get_target_dirs("SingleTrackTarget")
    social_dir = tmp_path / "drop"
    social_dir.mkdir()
    (social_dir / "export.txt").write_text("Radiohead - Nude\n", encoding="utf-8")
    (social_dir / "real_note.txt").write_text(
        "Public statement - despite schedule constraints - ships empirical audits this week.",
        encoding="utf-8",
    )

    with patch(
        "who.harvest.social_context_ingestor.OCRProcessor.extract_text_from_image",
        return_value={"ocr_available": False, "content": "", "status": "OCR_ENGINE_UNAVAILABLE"},
    ):
        results = SocialContextIngestor("SingleTrackTarget", dirs).ingest_social_directory(social_dir)

    assert len(results) == 2
    signals = load_cultural_signals(dirs.vault_dir)
    assert any(a["name"] == "Radiohead" for a in signals["top_artists"])

    raw_blob = "\n".join(p.read_text(encoding="utf-8") for p in dirs.raw_data_dir.glob("*.md"))
    assert "Radiohead" not in raw_blob
    assert "Nude" not in raw_blob
    assert "ships empirical audits" in raw_blob


def test_p0_04_slug_collision_protection(tmp_path: Path):
    """Distinct target names sharing a slug (Işık vs Isik) must raise ProfileSlugCollisionError on create."""
    dirs_tr = settings.get_target_dirs("Işık")
    assert (dirs_tr.base_dir / "profile_meta.json").exists()

    with pytest.raises(ProfileSlugCollisionError):
        settings.get_target_dirs("Isik")

    # Exact case-insensitive equivalent succeeds (with distinct profile name avoiding Turkish capital I/ı ambiguity)
    dirs_ayse = settings.get_target_dirs("Ayşe Yılmaz")
    same_ayse = settings.get_target_dirs("ayşe yılmaz")
    assert same_ayse.base_dir == dirs_ayse.base_dir

    # Read-only lookup by slug works
    slug_dirs = settings.get_target_dirs("isik", create=False)
    assert slug_dirs.base_dir == dirs_tr.base_dir

    # CLI harvest refuses merging "Isik" into "Işık"
    doc = tmp_path / "note.md"
    doc.write_text("Empirical evidence sample note for testing collision.", encoding="utf-8")
    res = runner.invoke(app, ["harvest", "--target", "Isik", "--docs-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "collision" in res.output.lower()


def test_p1_01_evaluator_honest_floor_without_citations_or_chunks():
    """Evaluator must never assign RESEARCH_GRADE or inflated retrieval_quality on empty/zero-chunk vaults."""
    target = "EmptyEvalTarget"
    dirs = settings.get_target_dirs(target)
    (dirs.learned_skills_dir / "generated_mapping_skill.json").write_text("{}", encoding="utf-8")
    (dirs.vault_dir / "mindset_summary.md").write_text("# Empty", encoding="utf-8")
    (dirs.vault_dir / "concept_network.json").write_text('{"nodes": [], "relationships": []}', encoding="utf-8")
    (dirs.vault_dir / "character.json").write_text('{"name": "EmptyEvalTarget"}', encoding="utf-8")

    ev = ProfileEvaluator(target, dirs)
    res0 = ev.evaluate_profile()
    assert res0["metrics"]["citation_validity"]["score"] == 0.0
    # 1.7.0: no retrieval score, no hallucination rate and no overall score; a missing index is the status itself.
    assert res0["metrics"]["retrieval_quality"]["chunks_indexed"] == 0
    assert res0["metrics"]["retrieval_quality"]["index_status"] == "MISSING_INDEX"
    assert res0["evaluation_verdict"] == "MISSING_INDEX"
    assert "overall_evaluation_score" not in res0

    # Adding 1 indexed chunk must increase retrieval_quality monotonically (> 0.0)
    (dirs.chroma_dir / "local_vector_index.json").write_text(
        json.dumps([{"id": "c1", "text": "sample", "embedding": [0.1], "metadata": {}}]),
        encoding="utf-8",
    )
    res1 = ev.evaluate_profile()
    assert res1["metrics"]["retrieval_quality"]["chunks_indexed"] > res0["metrics"]["retrieval_quality"]["chunks_indexed"]
    assert res1["evaluation_verdict"] != "DATA_COMPLETE"  # one chunk of a 1-dimensional index is never complete


def test_p1_02_academic_researcher_strict_doi_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """r, p, and N findings must attach ONLY to their exact source paper regardless of paper order."""
    qual_paper = {
        "title": "Qualitative Philosophy of First-Person Pronouns",
        "doi": "DOI:10.1000/qual.2024.01",
        "doi_or_url": "https://doi.org/10.1000/qual.2024.01",
        "abstract": "Conceptual discussion with zero correlation statistics.",
        "query_matched": "high_pronoun_density_I",
        "repository": "arXiv",
    }
    quant_paper = {
        "title": "Empirical Study of First-Person Pronouns and Affect",
        "doi": "DOI:10.1000/quant.2024.02",
        "doi_or_url": "https://doi.org/10.1000/quant.2024.02",
        "abstract": "Across N=1200 adults, first-person pronouns correlated at r = 0.44, p < 0.001.",
        "query_matched": "high_pronoun_density_I",
        "repository": "Nature Human Behaviour",
    }

    features = {
        "pronoun_ratios": {"first_person_singular_pct": 14.0},
        "epistemic_markers": {},
        "epistemic_manipulation_index": {},
        "corpus_stats": {},
    }

    for idx, pair in enumerate(([qual_paper, quant_paper], [quant_paper, qual_paper])):
        ar = AutonomousAcademicResearcher(output_dir=tmp_path / f"run_{idx}", profiles_dir=tmp_path / f"prof_{idx}")
        monkeypatch.setattr(ar, "query_arxiv", lambda q, max_results=2, p=pair: list(p))
        monkeypatch.setattr(ar, "query_pubmed", lambda q, max_results=2: [])
        monkeypatch.setattr(ar, "query_semantic_scholar", lambda q, max_results=2: [])
        papers = ar.research_markers(features, topics=[], max_papers_per_query=2)

        by_doi = {p["doi"]: p for p in papers if p.get("doi")}
        assert "statistical_metrics" not in by_doi["DOI:10.1000/qual.2024.01"]
        assert by_doi["DOI:10.1000/quant.2024.02"]["statistical_metrics"]["correlation_coefficient_r"] == 0.44
        assert by_doi["DOI:10.1000/quant.2024.02"]["statistical_metrics"]["sample_size_n"] == 1200

    # Same invariance in research_topic()
    for idx, pair in enumerate(([qual_paper, quant_paper], [quant_paper, qual_paper])):
        ar = AutonomousAcademicResearcher(output_dir=tmp_path / f"topic_{idx}", profiles_dir=tmp_path / f"tprof_{idx}")
        monkeypatch.setattr(ar, "query_arxiv", lambda q, max_results=2, p=pair: list(p))
        monkeypatch.setattr(ar, "query_pubmed", lambda q, max_results=2: [])
        monkeypatch.setattr(ar, "query_semantic_scholar", lambda q, max_results=2: [])
        monkeypatch.setattr(ar, "query_crossref", lambda q, max_results=2: [])
        topic_res = ar.research_topic("empirical_topic_inquiry", limit=2, sources=["arxiv"])
        by_doi = {p["doi"]: p for p in topic_res["papers"] if p.get("doi")}
        assert "statistical_metrics" not in by_doi["DOI:10.1000/qual.2024.01"]
        assert by_doi["DOI:10.1000/quant.2024.02"]["statistical_metrics"]["correlation_coefficient_r"] == 0.44


def test_p1_03_and_p3_01_chronomics_no_synthetic_timestamps(tmp_path: Path):
    """Chronomics must reject undated/date-only/unanchored VTT docs and handle anchored VTT + inline ISO."""
    cc = CognitiveChronomics(output_dir=tmp_path / "chron")

    # 1. Undated prose -> 0 segments
    assert cc.extract_timestamp_segments([
        {"file_name": "essay.md", "content": "This essay discusses architecture cleanly with no timestamps anywhere."}
    ]) == []

    # 2. Date-only header without clock time -> 0 segments (never treated as 00:00 NIGHT)
    assert cc.extract_timestamp_segments([
        {"file_name": "dated.md", "content": "Date: 2024-05-01\n\nThis article has a calendar date but no hour of day."}
    ]) == []

    # 3. Unanchored VTT without clock start time -> 0 segments
    vtt_raw = (
        "WEBVTT\n\n"
        "00:02:00.000 --> 00:02:06.000\n"
        "[TARGET_PRIMARY]: Relative video minute two should never pretend to be midnight.\n"
    )
    assert cc.extract_timestamp_segments([{"file_name": "call.vtt", "content": vtt_raw}]) == []

    # 4. Anchored VTT (recording started at 10:00) -> DAY at 10:02 with subtitle text, not cue arrow line
    anchored_segs = cc.extract_timestamp_segments([
        {"file_name": "call.vtt", "timestamp": "2024-05-01T10:00:00", "content": vtt_raw}
    ])
    assert len(anchored_segs) == 1
    assert anchored_segs[0]["window"] == "DAY"
    assert anchored_segs[0]["timestamp"].hour == 10
    assert "-->" not in anchored_segs[0]["text"]
    assert "Relative video minute two" in anchored_segs[0]["text"]

    # 5. Inline ISO-8601 line (wiring iso_pattern)
    iso_segs = cc.extract_timestamp_segments([
        {
            "file_name": "iso.log",
            "content": "2024-05-01T02:30:00Z [TARGET_PRIMARY]: Nocturnal audit note checking protocol failure.",
        }
    ])
    assert len(iso_segs) == 1
    assert iso_segs[0]["window"] == "NIGHT"


def test_p1_04_nested_file_isolation_and_honest_harvest_cli(tmp_path: Path):
    """Nested identically named social/docs files must not overwrite; 0-success harvest exits 1."""
    target = "CollisionHarvestTarget"
    dirs = settings.get_target_dirs(target)

    social_dir = tmp_path / "social_tree"
    (social_dir / "instagram").mkdir(parents=True)
    (social_dir / "twitter").mkdir(parents=True)
    (social_dir / "instagram" / "posts.json").write_text(
        json.dumps([{"caption": "Instagram showcase caption discussing minimalist studio architecture."}]),
        encoding="utf-8",
    )
    (social_dir / "twitter" / "posts.json").write_text(
        json.dumps([{"text": "Twitter thread analyzing consensus failure recovery under adversarial load."}]),
        encoding="utf-8",
    )
    SocialContextIngestor(target, dirs).ingest_social_directory(social_dir)

    social_files = list(dirs.raw_data_dir.glob("social_*.md"))
    assert len(social_files) == 2
    platforms = {
        [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.startswith("platform:")][0]
        for f in social_files
    }
    assert "platform: instagram" in platforms
    assert "platform: twitter" in platforms

    # Nested DocumentIngestor same filename
    docs_dir = tmp_path / "docs_tree"
    (docs_dir / "sub1").mkdir(parents=True)
    (docs_dir / "sub2").mkdir(parents=True)
    (docs_dir / "sub1" / "notes.md").write_text("First sub1 empirical findings document.", encoding="utf-8")
    (docs_dir / "sub2" / "notes.md").write_text("Second sub2 empirical governance document.", encoding="utf-8")
    DocumentIngestor(output_dir=dirs.raw_data_dir).ingest_directory(docs_dir)
    assert len(list(dirs.raw_data_dir.glob("doc_*.md"))) == 2

    # All-failed CLI harvest must exit with code 1 and never say 'completed successfully'
    fail_social = tmp_path / "fail_only"
    fail_social.mkdir()
    (fail_social / "shot.png").write_bytes(_PNG_1X1)
    with patch(
        "who.harvest.social_context_ingestor.OCRProcessor.extract_text_from_image",
        return_value={"ocr_available": False, "content": "", "status": "OCR_ENGINE_UNAVAILABLE"},
    ):
        res_fail = runner.invoke(app, ["harvest", "--target", "FailHarvestTarget", "--social-dir", str(fail_social)])
    assert res_fail.exit_code == 1
    assert "Harvest completed successfully" not in res_fail.output

    # Spotify-only harvest must warn user to add speech sources instead of telling them to run `who learn` cleanly
    sp_only = tmp_path / "spotify_only"
    sp_only.mkdir()
    (sp_only / "mix.csv").write_text("Track Name,Artist Name(s),Genres\nNude,Radiohead,rock\n", encoding="utf-8")
    res_sp = runner.invoke(app, ["harvest", "--target", "SpotifyOnlyTarget", "--social-dir", str(sp_only)])
    assert res_sp.exit_code == 0
    assert "Only cultural signals" in res_sp.output


def test_p1_05_build_vault_reconciles_deleted_documents():
    """Deleting a source doc and re-running build-vault must purge old quotes, vectors, and graph concepts."""
    target = "ReconcileVaultTarget"
    dirs = settings.get_target_dirs(target)
    keep_doc = dirs.raw_data_dir / "keep.md"
    drop_doc = dirs.raw_data_dir / "drop.md"

    keep_doc.write_text(
        "Empirical verification and transparent audits remain permanent requirements across releases.",
        encoding="utf-8",
    )
    drop_doc.write_text(
        "LegacyObsoleteToken777 advocates EphemeralRemovedProtocol999 in legacy deployment workflows.",
        encoding="utf-8",
    )

    assert runner.invoke(app, ["learn", "--target", target]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", target]).exit_code == 0

    assert "LegacyObsoleteToken777" in (dirs.vault_dir / "character.json").read_text(encoding="utf-8")
    assert "LegacyObsoleteToken777" in (dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8")

    # Delete drop.md and rebuild vault
    drop_doc.unlink()
    assert runner.invoke(app, ["learn", "--target", target]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", target]).exit_code == 0

    assert "LegacyObsoleteToken777" not in (dirs.vault_dir / "character.json").read_text(encoding="utf-8")
    assert "LegacyObsoleteToken777" not in (dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8")
    assert "LegacyObsoleteToken777" not in (dirs.vault_dir / "concept_network.json").read_text(encoding="utf-8")


def test_p1_06_oracle_relevance_floor_and_explainability_contradiction():
    """Oracle returns 0.0 on irrelevant queries; Explainability distinguishes support vs corpus contradiction."""
    target = "StanceAuditTarget"
    dirs = settings.get_target_dirs(target)
    (dirs.raw_data_dir / "stance.md").write_text(
        "We firmly reject centralized control and oppose unilateral decrees in governance protocols.",
        encoding="utf-8",
    )
    from who.vault.vector_embedder import VectorEmbedder

    ve = VectorEmbedder(target, chroma_dir=dirs.chroma_dir)
    ve.add_documents([
        {
            "source_id": "stance.md",
            "source_type": "document_md",
            "visibility": "public_persona",
            "content": "We firmly reject centralized control and oppose unilateral decrees in governance protocols.",
        }
    ], replace=True)

    # Mock deterministic embeddings so topical similarity passes threshold reliably
    with patch("who.vault.vector_embedder.get_embedding", side_effect=lambda txt: [1.0, 0.0] if "centralized" in txt.lower() else [0.0, 1.0]):
        oracle = Oracle(target, dirs)
        unrel = oracle.ask("Favorite pizza dough hydration recipe?")
        assert unrel["confidence_score"] == 0.0
        assert unrel["evidence_status"] == "NO_RELEVANT_EVIDENCE"

        ee = ExplainabilityEngine(target, dirs)
        aligned = ee.explain_claim("Target rejects centralized control")
        opposed = ee.explain_claim("Target supports centralized control")
        assert aligned["evidence_alignment_status"] == "SUPPORTED"
        assert opposed["evidence_alignment_status"] == "CONTRADICTED_BY_CORPUS"
        assert aligned["confidence_score"] > opposed["confidence_score"]
        assert opposed["confidence_score"] <= 0.25


def test_p2_01_and_p2_02_spotify_150_tracks_and_empty_vision_json(tmp_path: Path):
    """P2-01 aggregates beyond 100 tracks; P2-02 rejects empty '{}' Vision JSON honestly."""
    dirs = settings.get_target_dirs("SpotifyAggAndVision")
    rows = ["Track Name,Artist Name(s),Genres"]
    for i in range(100):
        rows.append(f"Track{i},EarlyArtist{i % 20},indie")
    for j in range(50):
        rows.append(f"LateTrack{j},RareLateArtist,post-rock")

    big_csv = tmp_path / "big_playlist.csv"
    big_csv.write_text("\n".join(rows), encoding="utf-8")

    ing = SocialContextIngestor("SpotifyAggAndVision", dirs)
    res_csv = ing.ingest_spotify_file(big_csv)
    assert res_csv["track_count"] == 150

    signals = load_cultural_signals(dirs.vault_dir)
    assert signals["total_tracks_analyzed"] == 150
    assert signals["top_artists"][0]["name"] == "RareLateArtist"
    assert signals["top_artists"][0]["mentions"] == 50

    shot = tmp_path / "blank_vision.png"
    shot.write_bytes(_PNG_1X1)
    with patch("who.harvest.social_context_ingestor.call_llm_vision", return_value="{}"), patch(
        "who.harvest.social_context_ingestor.OCRProcessor.extract_text_from_image",
        return_value={"ocr_available": False, "content": "", "status": "OCR_ENGINE_UNAVAILABLE"},
    ):
        vis_res = ing.ingest_social_screenshot(shot)
    assert vis_res["status"] == "VISION_UNAVAILABLE"


def test_beta_binomial_invariance_and_simulator_floor():
    """Unrelated neutral filler words must not narrow 95% CI, and unbacked Simulator confidence can drop < 0.50."""
    ci_small = FeatureExtractor._compute_bayesian_credible_interval(4, 4, total_words=100)
    ci_large = FeatureExtractor._compute_bayesian_credible_interval(4, 4, total_words=10000)
    assert ci_small == ci_large
    assert ci_large["evidence_density_tier"] == "MODERATE_EVIDENCE_DENSITY"

    fe = FeatureExtractor()
    base_corpus = (
        "Risk, threat, failure, disaster require caution, while opportunity, gain, growth, reward create value."
    )
    filler = " ".join(["architecture module system record element note"] * 400)
    f_short = fe.extract_features([base_corpus])
    f_padded = fe.extract_features([f"{base_corpus} {filler}"])
    assert f_short["loss_aversion_index"]["credible_interval_95"] == f_padded["loss_aversion_index"]["credible_interval_95"]
    assert f_short["loss_aversion_index"]["evidence_density_tier"] == f_padded["loss_aversion_index"]["evidence_density_tier"]

    # Unbacked Simulator target (no features, no mindset, no holdout backtest) reports < 0.50
    empty_dirs = settings.get_target_dirs("UnbackedSimTarget")
    sim_conf, _ = Simulator("UnbackedSimTarget", empty_dirs)._compute_calibrated_confidence(
        evaluator=ProfileEvaluator("UnbackedSimTarget", empty_dirs),
        features_data={},
        stylometric_fidelity=0.40,
        has_mindset=False,
    )
    assert sim_conf < 0.50
