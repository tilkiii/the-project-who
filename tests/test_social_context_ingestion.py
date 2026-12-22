"""
who?? v1.1.0 Verification Suite (Fikir 2: Manual Social Context & Spotify Isolation).
Covers:
1. Multimodal Vision provider payloads (Gemini, OpenAI, Anthropic) + offline guard.
2. Spotify Exportify CSV / JSON / TXT / mocked embed URL -> vault/cultural_signals.json (ZERO raw_data leakage).
3. Manual Instagram/X text & JSON ingestion -> PII redaction + visibility: public_persona.
4. Screenshot Vision JSON -> cultural_signals + public_persona caption + honest VISION_UNAVAILABLE when offline.
5. Auto-routing directory ingestor + FeatureExtractor Public vs. Private Persona divergence (interlocutor isolation).
6. VectorEmbedder visibility metadata preservation.
7. TwinChat, Composer, PsychInsights, MindsetProfiler, SDK, MCP who_get_profile, and full CLI E2E pipeline.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from who import CognitiveTwin
from who.cli import app
from who.config import call_llm_vision, settings
from who.engine.composer import Composer
from who.engine.psych_insights import PsychInsights
from who.engine.twin_chat import TwinChat
from who.harvest.social_context_ingestor import SocialContextIngestor, load_cultural_signals
from who.learn.feature_extractor import FeatureExtractor
from who.mcp_server import MCPServer
from who.providers.anthropic_provider import AnthropicProvider
from who.providers.gemini_provider import GeminiProvider
from who.providers.manager import provider_manager
from who.vault.mindset_profiler import MindsetProfiler
from who.vault.vector_embedder import VectorEmbedder

runner = CliRunner()

# Valid 1x1 transparent PNG bytes for screenshot tests
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class _DummyResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, text: str = ""):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self.text = text

    def json(self) -> Any:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockHttpxClient:
    def __init__(self, routes: Dict[str, Any]):
        self.routes = routes
        self.calls: List[Dict[str, Any]] = []

    def __enter__(self) -> "_MockHttpxClient":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def get(self, url: str, **kwargs: Any) -> _DummyResponse:
        self.calls.append({"method": "GET", "url": url, "kwargs": kwargs})
        for prefix, resp in self.routes.items():
            if url.startswith(prefix) or prefix in url:
                return resp(url) if callable(resp) else resp
        return _DummyResponse(status_code=404, text="Not Found")

    def post(self, url: str, **kwargs: Any) -> _DummyResponse:
        self.calls.append({"method": "POST", "url": url, "kwargs": kwargs})
        for prefix, resp in self.routes.items():
            if url.startswith(prefix) or prefix in url:
                return resp(url, kwargs) if callable(resp) else resp
        return _DummyResponse(status_code=404, text="Not Found")


def test_provider_vision_contracts_and_offline_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify Gemini, OpenAI, and Anthropic send properly encoded base64 image blocks, and offline returns None."""
    img_path = tmp_path / "shot.png"
    img_path.write_bytes(_PNG_1X1)
    expected_b64 = base64.b64encode(_PNG_1X1).decode("ascii")

    # 1. Offline guard returns None immediately without fabricating vision text
    assert call_llm_vision("Describe photo", img_path) is None

    # 2. Anthropic Messages API base64 image block
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    ant_calls: List[Dict[str, Any]] = []

    class _FakeAnthropicMessages:
        def create(self, **kwargs: Any) -> Any:
            ant_calls.append(kwargs)
            block = type("Block", (), {"type": "text", "text": '{"observed_themes":["coffee"]}'})()
            return type("Resp", (), {"model": kwargs["model"], "stop_reason": "end_turn", "content": [block]})()

    class _FakeAnthropicClient:
        def __init__(self) -> None:
            self.messages = _FakeAnthropicMessages()
            self.beta = type("Beta", (), {"messages": self.messages})()

    with patch.object(AnthropicProvider, "_make_client", lambda self: _FakeAnthropicClient()):
        ant_out = AnthropicProvider().generate_with_image("Analyze", _PNG_1X1, mime_type="image/png", system_prompt="sys")
    assert "coffee" in ant_out
    ant_payload = ant_calls[0]
    assert ant_payload["messages"][0]["content"][0]["source"]["data"] == expected_b64
    assert ant_payload["messages"][0]["content"][0]["source"]["media_type"] == "image/png"

    # 3. OpenAI-compatible Chat Completions image_url payload
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    oai_client = _MockHttpxClient({
        "/chat/completions": _DummyResponse(
            200, {"choices": [{"message": {"content": '{"observed_themes":["books"]}'}}]}
        )
    })
    with patch("who.providers.openai_provider.httpx.Client", return_value=oai_client):
        oai_out = provider_manager.get_provider("openai").generate_with_image("Analyze", _PNG_1X1, mime_type="image/png")
    assert "books" in oai_out
    oai_payload = oai_client.calls[0]["kwargs"]["json"]
    assert oai_payload["messages"][0]["content"][1]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"

    # 4. Gemini REST inlineData fallback contract
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test-key")
    gem_client = _MockHttpxClient({
        "generativelanguage.googleapis.com": _DummyResponse(
            200, {"candidates": [{"content": {"parts": [{"text": '{"observed_themes":["travel"]}'}]}}]}
        )
    })
    gem = GeminiProvider()
    gem._client = None  # Force REST path for HTTP verification
    monkeypatch.setattr(gem, "_init_sdk", lambda: None)
    with patch("who.providers.gemini_provider.httpx.Client", return_value=gem_client):
        gem_out = gem.generate_with_image("Analyze", _PNG_1X1, mime_type="image/png", system_prompt="sys")
    assert "travel" in gem_out
    gem_payload = gem_client.calls[0]["kwargs"]["json"]
    assert gem_payload["contents"][0]["parts"][1]["inlineData"]["data"] == expected_b64


def test_spotify_export_isolation_csv_json_txt(tmp_path: Path):
    """Spotify playlists must persist ONLY in vault/cultural_signals.json and NEVER write to raw_data/*.md."""
    dirs = settings.get_target_dirs("Spotify Isolated")
    dirs.ensure_exists()
    ingestor = SocialContextIngestor("Spotify Isolated", dirs)

    csv_file = tmp_path / "late_night_ambient.csv"
    csv_file.write_text(
        "Track Name,Artist Name(s),Album Name,Genres\n"
        "Nude,Radiohead,In Rainbows,\"art rock, alternative rock\"\n"
        "Intro,The xx,xx,\"indie pop, ambient\"\n"
        "Everything In Its Right Place,Radiohead,Kid A,electronic\n",
        encoding="utf-8",
    )
    json_file = tmp_path / "spotify_coding.json"
    json_file.write_text(
        json.dumps({
            "name": "Deep Work Focus Mix",
            "tracks": [{"trackName": "Time", "artistName": "Hans Zimmer", "genre": "soundtrack"}],
        }),
        encoding="utf-8",
    )
    txt_file = tmp_path / "chill_weekend.txt"
    txt_file.write_text("Bon Iver - Holocene\nKiasmos - Blurred\n", encoding="utf-8")

    for f in (csv_file, json_file, txt_file):
        res = ingestor.ingest_spotify_file(f)
        assert res["status"] == "OK"

    # Anti-pollution guarantee: zero files written to raw_data/
    assert list(dirs.raw_data_dir.glob("*")) == []

    signals = load_cultural_signals(dirs.vault_dir)
    assert signals["total_tracks_analyzed"] == 6
    assert signals["epistemic_framing"] == "SUPPORTING_CULTURAL_CONTEXT_ONLY"
    top_artists = [a["name"] for a in signals["top_artists"]]
    assert "Radiohead" in top_artists
    assert any(g["name"] == "ambient" for g in signals["top_genres"])
    assert len(signals["playlists"]) == 3


def test_spotify_url_embed_mock_and_failed_honesty():
    """Mock public Spotify embed __NEXT_DATA__ success and verify invalid/404 URLs fail honestly."""
    dirs = settings.get_target_dirs("Spotify URL Target")
    dirs.ensure_exists()
    ingestor = SocialContextIngestor("Spotify URL Target", dirs)

    fake_next_data = {
        "props": {
            "pageProps": {
                "state": {
                    "data": {
                        "entity": {
                            "name": "Midnight Synth Sessions",
                            "trackList": [
                                {"title": "Weird Fishes", "subtitle": "Radiohead"},
                                {"title": "Midnight City", "subtitle": "M83"},
                            ],
                        }
                    }
                }
            }
        }
    }
    html_body = f'<html><script id="__NEXT_DATA__" type="application/json">{json.dumps(fake_next_data)}</script></html>'
    ok_client = _MockHttpxClient({
        "open.spotify.com/embed/playlist/37i9dQZF1DX4dyzvua3G9n": _DummyResponse(200, text=html_body)
    })
    with patch("who.harvest.social_context_ingestor.httpx.Client", return_value=ok_client):
        res = ingestor.ingest_spotify_url("https://open.spotify.com/playlist/37i9dQZF1DX4dyzvua3G9n?si=abc")

    assert res["status"] == "OK"
    assert res["track_count"] == 2
    assert res["title"] == "Midnight Synth Sessions"
    assert list(dirs.raw_data_dir.glob("*.md")) == []

    signals = load_cultural_signals(dirs.vault_dir)
    assert any(a["name"] == "M83" for a in signals["top_artists"])

    # Invalid URL
    bad_url = ingestor.ingest_spotify_url("https://example.com/not-a-playlist")
    assert bad_url["status"] == "FAILED"

    # Unreachable private/deleted URL
    fail_client = _MockHttpxClient({})
    with patch("who.harvest.social_context_ingestor.httpx.Client", return_value=fail_client):
        fail_res = ingestor.ingest_spotify_url("https://open.spotify.com/playlist/9999999999999999999999")
    assert fail_res["status"] == "FAILED"


def test_social_text_and_json_pii_redaction(tmp_path: Path):
    """Manual IG/X text & JSON exports redact PII and stamp visibility: public_persona."""
    dirs = settings.get_target_dirs("Social Text Target")
    dirs.ensure_exists()
    ingestor = SocialContextIngestor("Social Text Target", dirs)

    ig_json = tmp_path / "instagram_posts.json"
    ig_json.write_text(
        json.dumps([
            {"caption": "Grateful to share our open launch today! Reach me at private.user@example.com for press."},
            {"caption": "Sabah kahvesi ve yeni sistem mimarisi tasarımı, harika bir ekip enerjisi! Call +90 532 555 0199"},
        ]),
        encoding="utf-8",
    )
    res = ingestor.ingest_social_text_file(ig_json)
    assert res["status"] == "OK"
    assert res["platform"] == "instagram"

    out_files = list(dirs.raw_data_dir.glob("social_*.md"))
    assert len(out_files) == 1
    content = out_files[0].read_text(encoding="utf-8")
    assert "visibility: public_persona" in content
    assert "source_type: social_public_text" in content
    assert "private.user@example.com" not in content
    assert "+90 532 555 0199" not in content
    assert "[REDACTED_EMAIL]" in content and "[REDACTED_PHONE]" in content


def test_social_screenshot_vision_and_offline_honesty(tmp_path: Path):
    """Screenshot analysis uses Vision LLM when configured, extracts observable JSON + captions, and reports VISION_UNAVAILABLE offline."""
    dirs = settings.get_target_dirs("Vision Screenshot Target")
    dirs.ensure_exists()
    ingestor = SocialContextIngestor("Vision Screenshot Target", dirs)

    shot = tmp_path / "insta_feed.png"
    shot.write_bytes(_PNG_1X1)

    # 1. Offline mode with OCR unavailable -> honest VISION_UNAVAILABLE
    with patch(
        "who.harvest.social_context_ingestor.OCRProcessor.extract_text_from_image",
        return_value={"ocr_available": False, "content": "", "status": "OCR_ENGINE_UNAVAILABLE"},
    ):
        off_res = ingestor.ingest_social_screenshot(shot)
    assert off_res["status"] == "VISION_UNAVAILABLE"

    # 2. Active Vision LLM JSON response -> stored in cultural_signals.json + long caption in raw_data
    vision_json = json.dumps({
        "platform": "instagram",
        "observed_themes": ["specialty coffee", "minimalist design", "running"],
        "presentation_style": "curated warm monochrome showcase",
        "extracted_bio_or_captions": [
            "Sunday morning marathon prep and specialty pour-over notes from Karakoy."
        ],
        "observable_summary": "Profile grid emphasizes endurance running, minimalist interior photography, and coffee culture.",
    })
    with patch("who.harvest.social_context_ingestor.call_llm_vision", return_value=f"```json\n{vision_json}\n```"):
        vis_res = ingestor.ingest_social_screenshot(shot)

    assert vis_res["status"] == "OK"
    assert vis_res["mode"] == "vision"
    assert "specialty coffee" in vis_res["observed_themes"]

    signals = load_cultural_signals(dirs.vault_dir)
    assert len(signals["visual_showcase_observations"]) == 1
    assert "specialty coffee" in signals["cultural_themes"]

    vis_mds = list(dirs.raw_data_dir.glob("social_visual_*.md"))
    assert len(vis_mds) == 1
    vis_text = vis_mds[0].read_text(encoding="utf-8")
    assert "visibility: public_persona" in vis_text
    assert "source_type: social_visual_caption" in vis_text
    assert "Sunday morning marathon prep" in vis_text


def test_ingest_social_directory_auto_routing(tmp_path: Path):
    """Directory router sends Spotify CSV/txt strictly to cultural_signals.json and IG/X to raw_data/*.md."""
    dirs = settings.get_target_dirs("Router Target")
    dirs.ensure_exists()

    drop_dir = tmp_path / "social_drop"
    drop_dir.mkdir()
    (drop_dir / "spotify_favorites.csv").write_text(
        "Track Name,Artist Name(s),Genres\nMidnight Song999,ArtistRouterX,jazz\n",
        encoding="utf-8",
    )
    (drop_dir / "playlist_evening.txt").write_text(
        "Daft Punk - Giorgio by Moroder\nJustice - Genesis\n",
        encoding="utf-8",
    )
    (drop_dir / "twitter_posts.txt").write_text(
        "Excited to collaborate openly on transparent open source engineering workflows today.",
        encoding="utf-8",
    )
    (drop_dir / "ig_profile.png").write_bytes(_PNG_1X1)

    with patch(
        "who.harvest.social_context_ingestor.OCRProcessor.extract_text_from_image",
        return_value={"ocr_available": False, "content": "", "status": "OCR_ENGINE_UNAVAILABLE"},
    ):
        results = SocialContextIngestor("Router Target", dirs).ingest_social_directory(drop_dir)

    assert len(results) == 4
    statuses = {r.get("status") for r in results}
    assert "OK" in statuses
    assert "VISION_UNAVAILABLE" in statuses

    md_contents = "\n".join(p.read_text(encoding="utf-8") for p in dirs.raw_data_dir.glob("*.md"))
    assert "Midnight Song999" not in md_contents
    assert "Giorgio by Moroder" not in md_contents
    assert "transparent open source engineering" in md_contents


def test_feature_extractor_public_vs_private_divergence_and_interlocutor_isolation():
    """Verify Public vs. Private divergence requires both channels and ignores [INTERLOCUTOR_CONTEXT] turns."""
    public_doc = {
        "file_name": "social_ig.md",
        "source_type": "social_public_text",
        "visibility": "public_persona",
        "content": (
            "---\nvisibility: public_persona\n---\n\n"
            "I am truly grateful and excited to share our amazing open collaboration with everyone! "
            "Maybe this inspiring milestone might help us celebrate positive growth, mutual trust, and innovative teamwork together. "
            "Thank you all for such wonderful and brilliant support!"
        ),
    }
    private_doc = {
        "file_name": "dialogue_whatsapp.md",
        "source_type": "whatsapp",
        "visibility": "private_dialogue",
        "content": (
            "---\nvisibility: private_dialogue\n---\n\n# Diarized Dialogue\n"
            "[10:15] [INTERLOCUTOR_CONTEXT]: Amazing awesome wonderful happy love great inspiring celebrate!\n"
            "[10:16] [TARGET_PRIMARY]: This architecture clearly failed. It is definitely terrible, broken, useless, and wrong.\n"
            "[10:17] [TARGET_PRIMARY]: I reject this naive nonsense completely. Always verify flaws, critical failures, and garbage.\n"
            "[10:18] [INTERLOCUTOR_CONTEXT]: Super grateful exciting great positive teamwork!\n"
            "[10:19] [TARGET_PRIMARY]: Never accept weak risk or broken logic. It will definitely collapse immediately.\n"
        ),
    }

    # Single-channel only -> honest INSUFFICIENT_DUAL_CHANNEL_DATA
    single_res = FeatureExtractor().extract_features(
        [public_doc["content"]],
        documents=[public_doc],
    )
    assert single_res["public_vs_private_divergence"]["available"] is False
    assert single_res["public_vs_private_divergence"]["verdict"] == "INSUFFICIENT_DUAL_CHANNEL_DATA"

    # Dual-channel -> quantified divergence, and private metrics ignore interlocutor praise
    dual_res = FeatureExtractor().extract_features(
        [public_doc["content"], private_doc["content"]],
        documents=[public_doc, private_doc],
    )
    div = dual_res["public_vs_private_divergence"]
    assert div["available"] is True
    assert div["divergence_index"] > 0.25
    assert div["public_metrics"]["positive_per_1k"] > div["private_metrics"]["positive_per_1k"]
    assert div["private_metrics"]["positive_per_1k"] == 0.0
    assert div["private_metrics"]["critical_per_1k"] > div["public_metrics"]["critical_per_1k"]


def test_vector_embedder_preserves_visibility_metadata():
    """VectorEmbedder must persist explicit visibility tags instead of overwriting to 'public'."""
    dirs = settings.get_target_dirs("Vector Visibility Target")
    dirs.ensure_exists()

    emb = VectorEmbedder("Vector Visibility Target", chroma_dir=dirs.chroma_dir)
    count = emb.add_documents([
        {
            "file_name": "social_x.md",
            "source_type": "social_public_text",
            "visibility": "public_persona",
            "content": "Public statement valuing empirical clarity and openness in system architecture.",
        },
        {
            "file_name": "dialogue_wa.md",
            "source_type": "whatsapp",
            "visibility": "private_dialogue",
            "content": "Private candid note warning against unverified partner promises.",
        },
    ])
    assert count == 2
    vis_by_source = {c["metadata"]["source_id"]: c["metadata"]["visibility"] for c in emb.local_chunks}
    assert vis_by_source["social_x.md"] == "public_persona"
    assert vis_by_source["dialogue_wa.md"] == "private_dialogue"


def test_engines_sdk_and_mcp_cultural_and_divergence_integration(monkeypatch):
    """Verify TwinChat, Composer, PsychInsights, MindsetProfiler, SDK, and MCP surface v1.1 signals cleanly."""
    target = "Integration Signal Target"
    dirs = settings.get_target_dirs(target)
    dirs.ensure_exists()

    (dirs.raw_data_dir / "social_x.md").write_text(
        "---\nvisibility: public_persona\n---\n\nWe prioritize empirical clarity and transparent milestones.",
        encoding="utf-8",
    )
    (dirs.vault_dir / "cultural_signals.json").write_text(
        json.dumps({
            "total_tracks_analyzed": 4,
            "top_artists": [{"name": "Khruangbin", "mentions": 3}, {"name": "Nils Frahm", "mentions": 2}],
            "top_genres": [{"name": "ambient", "mentions": 3}],
            "cultural_themes": ["instrumental", "minimalism", "architecture"],
            "playlists": [{"title": "Studio Focus", "track_count": 4, "tracks": [{"artist": "Khruangbin", "title": "White Gloves", "genre": "ambient"}]}],
            "visual_showcase_observations": [
                {"file_name": "ig.png", "platform": "instagram", "observed_themes": ["minimalism", "coffee"], "presentation_style": "clean neutral showcase"}
            ],
            "epistemic_framing": "SUPPORTING_CULTURAL_CONTEXT_ONLY",
            "scientific_disclaimer": "Supporting cultural context only; never diagnostic proof.",
        }),
        encoding="utf-8",
    )
    div_payload = {
        "available": True,
        "public_word_count": 42,
        "private_word_count": 38,
        "divergence_index": 0.62,
        "verdict": "HIGH_PERSONA_SEPARATION",
        "summary": "Public vs. Private Persona (HIGH_PERSONA_SEPARATION, Δ=0.62): public polish vs private candor.",
    }
    (dirs.learned_skills_dir / "features.json").write_text(
        json.dumps({
            "top_characteristic_terms": ["empirical", "verification", "clarity"],
            "epistemic_markers": {"epistemic_calibration_ratio": 1.4},
            "corpus_stats": {"type_token_ratio": 0.68},
            "public_vs_private_divergence": div_payload,
        }),
        encoding="utf-8",
    )
    mapping_skill = {
        "behavioral_profile": {
            "cognitive_style": "Analytical Empirical",
            "social_orientation": "Calibrated",
            "calibration_ratio": 1.4,
            "extended_psychometrics": {},
        },
        "generation_rules": ["Demand measurable verification before commitment."],
    }
    (dirs.learned_skills_dir / "generated_mapping_skill.json").write_text(json.dumps(mapping_skill), encoding="utf-8")

    # 1. TwinChat prompt injection
    chat = TwinChat(target, dirs)
    prompt = chat.build_system_prompt("What music fits this workspace?")
    assert "6. Cultural & Interest Background" in prompt
    assert "Khruangbin" in prompt

    # 2. Composer outreach hooks
    import who.engine.composer as composer_mod

    monkeypatch.setattr(composer_mod, "provider_missing", lambda: False)  # 1.7.0: compose needs a provider
    monkeypatch.setattr(composer_mod, "call_llm", lambda *a, **k: "draft")
    outreach = Composer(target, dirs).compose_outreach(goal="Invite target for an architecture workshop")
    assert "cultural_hooks_used" in outreach
    assert any(h in ("minimalism", "instrumental", "Khruangbin") for h in outreach["cultural_hooks_used"])

    # 3. MindsetProfiler summary Sections 1 & 9
    prof_res = MindsetProfiler(target, dirs.vault_dir).build_profile(
        mapping_skill=mapping_skill,
        graph_metrics={"top_influential_concepts": [{"node": "empirical clarity"}]},
        sample_quotes=["We prioritize empirical clarity and transparent milestones."],
    )
    summary_md = prof_res["mindset_summary"]
    # 1.7.0: music stays as labelled context; the persona-separation label is kept in the data, not shown.
    assert "## Music and pictures (context only)" in summary_md
    assert "Khruangbin" in summary_md
    assert "HIGH_PERSONA_SEPARATION" not in summary_md

    # 4. PsychInsights report
    report = PsychInsights(target, dirs).generate_report()
    assert report["public_vs_private_divergence"]["verdict"] == "HIGH_PERSONA_SEPARATION"
    assert "HIGH_PERSONA_SEPARATION" not in report["report_markdown"]
    assert "Khruangbin" in report["report_markdown"]

    # 5. Python SDK + MCP who_get_profile
    twin = CognitiveTwin(target)
    assert twin.get_cultural_signals()["top_artists"][0]["name"] == "Khruangbin"
    profile = twin.get_profile()
    assert profile["cultural_signals"]["top_artists"][0]["name"] == "Khruangbin"
    assert profile["public_vs_private_divergence"]["divergence_index"] == 0.62

    mcp_profile = MCPServer().execute_tool("who_get_profile", {"target": target})
    assert mcp_profile["cultural_signals"]["top_artists"][0]["name"] == "Khruangbin"
    assert mcp_profile["public_vs_private_divergence"]["verdict"] == "HIGH_PERSONA_SEPARATION"


def test_cli_e2e_social_spotify_learn_vault_psych_insights(tmp_path: Path):
    """
    Full CLI E2E flow: harvest (--chat-logs + --social-dir + --spotify-urls) -> learn -> build-vault -> psych-insights.
    Confirms Spotify song titles NEVER contaminate raw_data, postExamples, or concept_network.json.
    """
    target = "E2E Social Target"
    sentinel_track = "ZetaQuantumTrack999"
    sentinel_artist = "SentinelBandX"

    chat_file = tmp_path / "whatsapp_chat.txt"
    chat_file.write_text(
        "12/05/2025, 10:15 - Alex: Hey, are we shipping the beta release this Friday?\n"
        f"12/05/2025, 10:16 - {target}: No. This prototype definitely failed audit tests. Terrible, broken, useless design.\n"
        f"12/05/2025, 10:17 - {target}: Reject premature release plans. Always verify latency, flaws, errors, and garbage code.\n"
        f"12/05/2025, 10:18 - {target}: Never bypass security checks under any condition. Bad metrics mean full halt.\n",
        encoding="utf-8",
    )

    social_dir = tmp_path / "social_assets"
    social_dir.mkdir()
    (social_dir / "instagram_posts.json").write_text(
        json.dumps([
            {
                "caption": (
                    "Amazing and inspiring engineering summit! Maybe collaborative mentorship might spark "
                    "wonderful innovation, grateful community growth, and positive energy across teams!"
                )
            },
            {
                "caption": (
                    "Thankful to build brilliant distributed software with passionate peers. "
                    "Perhaps shared curiosity makes great milestones possible!"
                )
            },
        ]),
        encoding="utf-8",
    )
    (social_dir / "spotify_work.csv").write_text(
        f"Track Name,Artist Name(s),Genres\n{sentinel_track},{sentinel_artist},synthwave\n",
        encoding="utf-8",
    )

    next_payload = {
        "props": {"pageProps": {"state": {"data": {"entity": {
            "name": "Deep Space Synth Mix",
            "trackList": [{"title": "HorizonPulse88", "subtitle": "Tycho"}],
        }}}}}
    }
    mock_client = _MockHttpxClient({
        "open.spotify.com/embed/playlist/37i9dQZF1DXdLK5wjA5c": _DummyResponse(
            200, text=f'<script id="__NEXT_DATA__">{json.dumps(next_payload)}</script>'
        )
    })

    with patch("who.harvest.social_context_ingestor.httpx.Client", return_value=mock_client):
        res_harv = runner.invoke(
            app,
            [
                "harvest",
                "--target", target,
                "--chat-logs", str(chat_file),
                "--social-dir", str(social_dir),
                "--spotify-urls", "https://open.spotify.com/playlist/37i9dQZF1DXdLK5wjA5c",
            ],
        )
    assert res_harv.exit_code == 0, res_harv.output

    res_learn = runner.invoke(app, ["learn", "--target", target])
    assert res_learn.exit_code == 0, res_learn.output

    res_vault = runner.invoke(app, ["build-vault", "--target", target])
    assert res_vault.exit_code == 0, res_vault.output

    res_psy = runner.invoke(app, ["psych-insights", "--target", target])
    assert res_psy.exit_code == 0, res_psy.output
    assert "Text report" in res_psy.output  # 1.7.0 plain titles
    assert "Music and pictures (context only)" in res_psy.output

    dirs = settings.get_target_dirs(target, create=False)
    # 1. Anti-pollution check in raw_data/*.md
    raw_blob = "\n".join(p.read_text(encoding="utf-8") for p in dirs.raw_data_dir.glob("*.md"))
    assert sentinel_track not in raw_blob
    assert "HorizonPulse88" not in raw_blob

    # 2. Anti-pollution check in character.json postExamples & concept_network.json
    char_data = json.loads((dirs.vault_dir / "character.json").read_text(encoding="utf-8"))
    post_ex_blob = " ".join(char_data.get("postExamples", []))
    assert sentinel_track not in post_ex_blob
    assert sentinel_artist not in post_ex_blob

    graph_blob = (dirs.vault_dir / "concept_network.json").read_text(encoding="utf-8")
    assert sentinel_track not in graph_blob
    assert sentinel_artist not in graph_blob

    # 3. Cultural isolation check in vault/cultural_signals.json
    signals = load_cultural_signals(dirs.vault_dir)
    artists = {a["name"] for a in signals.get("top_artists", [])}
    assert sentinel_artist in artists
    assert "Tycho" in artists

    # 4. Public vs Private divergence computed cleanly
    features = json.loads((dirs.learned_skills_dir / "features.json").read_text(encoding="utf-8"))
    assert features["public_vs_private_divergence"]["available"] is True
