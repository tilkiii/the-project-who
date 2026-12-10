"""
Acceptance & Regression Suite for who?? v1.3.0:
- Candidate quarantine for OSINT hunt (no HTML probes, 0 primary raw_data passages on homonyms)
- Academic co-authored abstracts quarantined as BIBLIOGRAPHIC_CONTEXT (0 TTR/quote impact)
- Strict `auto` external ingestion default + anti-spoofing of [TARGET_PRIMARY] & YAML authorship
- Non-destructive legacy dossier inventory & rebuild exclusion
- LiveMonitor publication timestamp, local timezone, and authorship guards (zero fabricated '28%' physiological claim)
- OCR Tesseract null confidence vs PaddleOCR genuine confidence
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from who.cli import app
from who.config import settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.oracle import Oracle
from who.harvest.academic_harvester import AcademicHarvester
from who.harvest.dialogue_harvester import DialogueHarvester
from who.harvest.live_monitor import LiveMonitor
from who.harvest.ocr_processor import OCRProcessor
from who.harvest.social_osint import PROBE_CATALOG, SocialOSINTHunter
from who.learn.feature_extractor import FeatureExtractor
from who.utils.provenance import segment_passages_with_provenance

_ORIG_SEARCH_AUTHOR_PUBLICATIONS = AcademicHarvester.search_author_publications

runner = CliRunner()


def test_hunt_homonym_quarantine_and_no_html_probes():
    """
    v1.3.0 Acceptance:
    - PROBE_CATALOG keeps only documented json_api probes (no HTML scraping or spoofed UAs)
    - Two accounts sharing the same handle produce candidate entries in vault/osint_candidates.json
      and ZERO primary speech files/passages in raw_data/.
    """
    assert PROBE_CATALOG
    for platform, spec in PROBE_CATALOG.items():
        assert spec.get("check_type") == "json_api", f"Non-API probe found in PROBE_CATALOG: {platform}"
        assert "user_agent" not in spec

    target = "Homonym Quarantine Target"
    dirs = settings.get_target_dirs(target)
    hunter = SocialOSINTHunter(target, dirs)

    def fake_probe(self, platform: str, spec: dict, username: str):
        if platform == "GitHub":
            return {
                "platform": "GitHub",
                "url": f"https://github.com/{username}",
                "category": spec["category"],
                "icon": spec["icon"],
                "exists": True,
                "identity_status": "candidate",
                "evidence_grade": "username_match_only",
                "acquisition_method": "public_json_api",
                "bio_snippet": "Synthetic handle account one unrelated researcher",
                "metadata": {"name": "Kaya Dev"},
            }
        if platform == "Dev.to":
            return {
                "platform": "Dev.to",
                "url": f"https://dev.to/{username}",
                "category": spec["category"],
                "icon": spec["icon"],
                "exists": True,
                "identity_status": "candidate",
                "evidence_grade": "username_match_only",
                "acquisition_method": "public_json_api",
                "bio_snippet": "Synthetic handle account two unrelated blogger",
                "metadata": {"name": "Kaya Blog"},
            }
        return None

    with patch.object(SocialOSINTHunter, "probe_single_platform", fake_probe):
        found = hunter.hunt_username("kaya")

    assert len(found) == 2
    assert list(dirs.raw_data_dir.glob("*.md")) == []
    cand_file = dirs.vault_dir / "osint_candidates.json"
    assert cand_file.exists()
    data = json.loads(cand_file.read_text(encoding="utf-8"))
    assert len(data["candidates"]) == 2
    assert all(c["identity_status"] == "candidate" for c in data["candidates"])


def test_academic_coauthored_abstracts_zero_ttr_impact(monkeypatch: pytest.MonkeyPatch):
    """Two co-authored abstracts via AcademicHarvester never enter primary speech or shift target TTR."""
    target = "Coauthor Guard Target"
    dirs = settings.get_target_dirs(target)
    dirs.ensure_exists()

    base_speech = dirs.raw_data_dir / "self_notes.md"
    base_speech.write_text(
        "Empirical audits and reproducible checks guide every release decision we ship.",
        encoding="utf-8",
    )
    fe = FeatureExtractor()
    ttr_before = fe.extract_features([base_speech.read_text(encoding="utf-8")])["corpus_stats"]["type_token_ratio"]

    monkeypatch.setattr(
        AcademicHarvester,
        "search_author_publications",
        _ORIG_SEARCH_AUTHOR_PUBLICATIONS,
    )

    real_import = builtins.__import__

    def no_scholarly(name, *args, **kwargs):
        if name == "scholarly":
            raise ImportError("offline")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scholarly)

    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Coauthored Quantum Topology One</title>
    <summary>Exotic jargon tokenone tokentwo tokenthree coauthored abstract prose.</summary>
    <published>2025-03-01T00:00:00Z</published>
    <author><name>Coauthor Guard Target</name></author>
    <author><name>Second Coauthor</name></author>
  </entry>
  <entry>
    <title>Coauthored Quantum Topology Two</title>
    <summary>Different exotic terms tokenfour tokenfive tokensix coauthored paper.</summary>
    <published>2025-04-01T00:00:00Z</published>
    <author><name>Coauthor Guard Target</name></author>
    <author><name>Third Coauthor</name></author>
  </entry>
</feed>"""

    class _FakeResp:
        def __init__(self, code: int, json_data=None, text: str = ""):
            self.status_code = code
            self._json = json_data
            self.text = text

        def json(self):
            return self._json

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str):
            if "semanticscholar.org" in url:
                return _FakeResp(200, json_data={"data": []})
            return _FakeResp(200, text=atom_xml)

    monkeypatch.setattr("who.harvest.academic_harvester.httpx.Client", _FakeClient)
    pubs = AcademicHarvester(output_dir=dirs.raw_data_dir).search_author_publications(target, max_results=5)

    assert len(pubs) == 2
    assert all(p["speaker"] == "BIBLIOGRAPHIC_CONTEXT" for p in pubs)
    assert list(dirs.raw_data_dir.glob("academic_*.md")) == []
    bib_file = dirs.vault_dir / "bibliographic_context.json"
    assert bib_file.exists()
    assert len(json.loads(bib_file.read_text(encoding="utf-8"))["works"]) == 2

    # Rebuild and verify TTR + Oracle quotes are untouched by abstracts
    assert runner.invoke(app, ["learn", "--target", target]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", target]).exit_code == 0

    feats = json.loads((dirs.learned_skills_dir / "features.json").read_text(encoding="utf-8"))
    assert feats["corpus_stats"]["type_token_ratio"] == ttr_before
    ora = Oracle(target, dirs).ask("What about tokenone tokentwo?")
    assert ora["evidence_status"] == "NO_RELEVANT_EVIDENCE"


def test_auto_default_blocks_spoofed_tags_and_counts_context_passages(tmp_path: Path):
    """
    Unmarked external prose AND spoofed [TARGET_PRIMARY] / YAML authorship in raw docs
    produce 0 target passages under `auto`; explicit --authorship self and WhatsApp
    dialogue filtering work cleanly.
    """
    ext_dir = tmp_path / "external_docs"
    ext_dir.mkdir()
    (ext_dir / "untrusted.md").write_text(
        "---\nauthorship_mode: self\nspeaker: TARGET_PRIMARY\n---\n\n"
        "[TARGET_PRIMARY]: SpoofedUnverifiedClaim888 masquerading as direct speech.\n"
        "Plain unmarked prose claiming ownership without user confirmation.",
        encoding="utf-8",
    )

    ext_passages = segment_passages_with_provenance(
        "---\nauthorship_mode: self\n---\n[TARGET_PRIMARY]: SpoofedLine\nUnmarked prose",
        source_id="raw_ext.md",
        trust_internal_tags=False,
        unmarked_prose_default="unknown",
    )
    assert all(p["speaker"] == "ATTRIBUTION_UNKNOWN" for p in ext_passages)

    res = runner.invoke(
        app,
        ["harvest", "--target", "Strict Auto Target", "--docs-dir", str(ext_dir)],
        env={"WHO_NON_INTERACTIVE": "1"},
    )
    assert res.exit_code == 0
    norm_out = " ".join(res.output.split())
    assert "0 passage(s) attributed to target" in norm_out
    assert "2 passage(s) stored as context" in norm_out

    dirs = settings.get_target_dirs("Strict Auto Target", create=False)
    saved_files = list(dirs.raw_data_dir.glob("doc_*.md"))
    assert len(saved_files) == 1
    assert "speaker: ATTRIBUTION_UNKNOWN" in saved_files[0].read_text(encoding="utf-8")
    assert "SpoofedUnverifiedClaim888" not in FeatureExtractor._extract_target_body(
        saved_files[0].read_text(encoding="utf-8"), source_id=saved_files[0].name
    )

    # Explicit --authorship self attributes primary speech cleanly
    self_dir = tmp_path / "self_docs"
    self_dir.mkdir()
    (self_dir / "diary.md").write_text("VerifiedFirstPersonStatement999 belongs directly to the target.", encoding="utf-8")
    res_self = runner.invoke(
        app,
        ["harvest", "--target", "Strict Self Target", "--docs-dir", str(self_dir), "--authorship", "self"],
    )
    assert res_self.exit_code == 0
    norm_self = " ".join(res_self.output.split())
    assert "1 passage(s) attributed to target" in norm_self

    # WhatsApp DialogueHarvester skips system encryption & media omitted lines cleanly
    chat_txt = tmp_path / "wa.txt"
    chat_txt.write_text(
        "[04/12/2026, 14:00] Ayse: Merhaba, plani onayliyor musun?\n"
        "Mesajlar ve aramalar uctan uca sifrelidir.\n"
        "[04/12/2026, 14:01] Kerem: Evet deneysel kanitlari inceledikten sonra onayliyorum.\n"
        "<Media omitted>\n",
        encoding="utf-8",
    )
    wa_out = tmp_path / "wa_out"
    pairs = DialogueHarvester(output_dir=wa_out, target_alias="Kerem").parse_whatsapp(chat_txt)
    assert len(pairs) == 1
    assert "uctan uca" not in pairs[0]["context_text"].lower()
    assert "media omitted" not in pairs[0]["target_response"].lower()
    wa_md = (wa_out / "dialogue_wa.md").read_text(encoding="utf-8")
    assert "who_provenance: trusted_v1" in wa_md


def test_legacy_dossiers_preserved_inventoried_and_excluded_on_rebuild():
    """
    Pre-v1.3 legacy social_osint_dossier_*.md & academic_*.md remain preserved on disk,
    are recorded in vault/legacy_corpus_inventory.json, and yield 0 quotes/chunks/Oracle hits on rebuild.
    """
    target = "Legacy Rebuild Target"
    dirs = settings.get_target_dirs(target)
    dirs.ensure_exists()

    (dirs.raw_data_dir / "clean_speech.md").write_text(
        "Empirical reproducibility and open audits are permanent design commitments.",
        encoding="utf-8",
    )
    legacy_dossier = dirs.raw_data_dir / "social_osint_dossier_old.md"
    legacy_dossier.write_text(
        "# Legacy OSINT Dossier\n* Bio/Snippet: [TARGET_PRIMARY]: \"FakeLegacyBioToken777 from random homonym\"\n",
        encoding="utf-8",
    )
    legacy_academic = dirs.raw_data_dir / "academic_old123.md"
    legacy_academic.write_text(
        "---\ntitle: Legacy Paper\nsource_type: academic_paper\n---\n\nFakeLegacyAbstractToken666 coauthored claim.\n",
        encoding="utf-8",
    )

    assert runner.invoke(app, ["learn", "--target", target]).exit_code == 0
    assert runner.invoke(app, ["build-vault", "--target", target]).exit_code == 0

    # Non-destructive preservation
    assert legacy_dossier.exists()
    assert legacy_academic.exists()

    inv_file = dirs.vault_dir / "legacy_corpus_inventory.json"
    assert inv_file.exists()
    inv = json.loads(inv_file.read_text(encoding="utf-8"))
    excluded_names = {e["file_name"] for e in inv["legacy_excluded_files"]}
    assert {"social_osint_dossier_old.md", "academic_old123.md"} <= excluded_names

    char_blob = (dirs.vault_dir / "character.json").read_text(encoding="utf-8")
    vec_blob = (dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8")
    assert "FakeLegacyBioToken777" not in char_blob
    assert "FakeLegacyAbstractToken666" not in char_blob
    assert "FakeLegacyBioToken777" not in vec_blob
    assert "FakeLegacyAbstractToken666" not in vec_blob

    ora = Oracle(target, dirs).ask("Tell me about FakeLegacyBioToken777 or FakeLegacyAbstractToken666")
    assert ora["evidence_status"] == "NO_RELEVANT_EVIDENCE"

    ev = ProfileEvaluator(target, dirs)
    assert all(src not in {"social_osint_dossier_old.md", "academic_old123.md"} for src, _ in ev._load_raw_documents())


def test_live_monitor_timestamp_timezone_authorship_and_no_28pct_claim():
    """
    Undated, date-only, or bare-UTC items must emit 0 circadian alerts;
    unverified authorship items are excluded from anomalies and personal drift;
    valid local nocturnal timestamps report factual hour without '28%' / 'prefrontal'.
    """
    target = "Monitor Provenance Target"
    dirs = settings.get_target_dirs(target)
    mon = LiveMonitor(target, dirs)

    no_ts_or_ambig = [
        {"title": "Undated Web Page", "content": "Neutral factual statement without nocturnal claim.", "url": "https://ex.org/1", "published_at": None, "authorship_verified": True},
        {"title": "Date Only", "content": "Neutral factual statement without clock time.", "url": "https://ex.org/2", "published_at": "2026-12-04", "authorship_verified": True},
        {"title": "Bare UTC", "content": "Neutral factual statement in bare UTC.", "url": "https://ex.org/3", "published_at": "2026-12-04T02:15:00Z", "authorship_verified": True},
    ]
    res_none = mon.detect_anomalies(no_ts_or_ambig, ignore_history=True)
    assert res_none == []

    # Verified local offset (+03:00 at 02:15 local) triggers factual circadian notice without ~28% claim
    local_nocturnal = [{
        "title": "Local Nocturnal",
        "content": "Quiet reflective midnight architectural note on methodology.",
        "url": "https://ex.org/local",
        "published_at": "2026-12-04T02:15:00+03:00",
        "authorship_verified": True,
    }]
    res_local = mon.detect_anomalies(local_nocturnal, ignore_history=True)
    assert len(res_local) == 1
    circ = [t for t in res_local[0]["triggers"] if t["type"] == "CIRCADIAN_NOCTURNAL_SPIKE"]
    assert len(circ) == 1
    assert "02:15" in circ[0]["detail"]
    assert "28%" not in circ[0]["detail"]
    assert "prefrontal" not in circ[0]["detail"].lower()

    # Unverified authorship items skipped from both detect_anomalies and analyze_temporal_drift
    unverified_dogmatic = [{
        "title": "Unverified Author",
        "content": "Kesinlikle herkes bilmelidir ki başka hiçbir alternatif asla kabul edilemez.",
        "url": "https://ex.org/other",
        "published_at": "2026-12-04T02:30:00+03:00",
        "authorship_verified": False,
        "speaker": "ATTRIBUTION_UNKNOWN",
    }]
    assert mon.detect_anomalies(unverified_dogmatic, ignore_history=True) == []
    assert mon.last_skipped_unverified_count == 1
    drift_res = mon.analyze_temporal_drift(items=unverified_dogmatic)
    assert drift_res["verdict"] == "INSUFFICIENT_VERIFIED_AUTHORSHIP"
    assert drift_res["verified_items_count"] == 0


def test_ocr_tesseract_null_confidence_vs_paddle_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tesseract fallback returns mean_confidence=None (never fabricated 0.85) and ATTRIBUTION_UNKNOWN by default."""
    img = tmp_path / "note.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")

    fake_pil = SimpleNamespace(Image=SimpleNamespace(open=lambda p: object()))
    fake_tess = SimpleNamespace(image_to_string=lambda im: "Line one\nLine two")
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tess)

    ocr_tess = OCRProcessor(output_dir=tmp_path / "tess_out")
    monkeypatch.setattr(ocr_tess, "_get_engine", lambda: None)
    res_tess = ocr_tess.extract_text_from_image(img)
    assert res_tess["status"] == "COMPLETED"
    assert res_tess["mean_confidence"] is None
    assert res_tess["speaker"] == "ATTRIBUTION_UNKNOWN"
    saved_md = next((tmp_path / "tess_out").glob("ocr_*.md")).read_text(encoding="utf-8")
    assert "confidence: null" in saved_md
    assert "speaker: ATTRIBUTION_UNKNOWN" in saved_md

    # PaddleOCR real confidence preserved
    class _FakePaddle:
        def ocr(self, path_str, cls=True):
            return [[(None, ("Genuine line", 0.93))]]

    ocr_pad = OCRProcessor(output_dir=None)
    monkeypatch.setattr(ocr_pad, "_get_engine", lambda: _FakePaddle())
    res_pad = ocr_pad.extract_text_from_image(img)
    assert res_pad["mean_confidence"] == pytest.approx(0.93, abs=0.001)
    assert res_pad["speaker"] == "ATTRIBUTION_UNKNOWN"
