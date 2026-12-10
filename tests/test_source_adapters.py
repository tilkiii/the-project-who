"""
Offline synthetic verification suite for who?? v1.4.0 Multi-Platform Source Adapters.

Covers:
1. BlogFeedAdapter: RSS/Atom <link> discovery, Substack/Medium transforms, multi-author Zero-Substitution downgrade, HTML fallback.
2. YouTubeAdapter: VTT/SRT/JSON3 rolling caption deduplication, linked-channel TARGET_PRIMARY vs third-party uploader ATTRIBUTION_UNKNOWN gate, Atom/oEmbed metadata honesty, and skip_download subtitle extraction.
3. SpotifyAdapter: StreamingHistory_music_0.json & endsong (msPlayed < 30000 skip filter), public playlist URL & Exportify CSV source_id/account_id stamping in cultural_signals.json with ZERO raw_data pollution.
4. SocialMediaAdapter: X tweets.js, Instagram posts_1.json, LinkedIn Shares.csv, TikTok user_data.json, and mocked Reddit RSS/JSON feeds with PII redaction.
5. MultiPlatformAdapterHub: ingest_url, sync_linked_account, and directory ingest_export_path routing.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest

from who.config import settings
from who.harvest.social_context_ingestor import load_cultural_signals
from who.harvest.source_adapters import (
    BlogFeedAdapter,
    MultiPlatformAdapterHub,
    SocialMediaAdapter,
    SpotifyAdapter,
    YouTubeAdapter,
)
from who.utils.provenance import extract_target_primary_passages, parse_yaml_frontmatter_and_body

EXPECTED_MANIFEST_KEYS = {
    "source_id",
    "account_id",
    "platform",
    "source_type",
    "artifact_kind",
    "file_name",
    "source_url",
    "title",
    "sha256",
    "target_passages_count",
    "status",
}


class _MockResponse:
    def __init__(self, status_code: int = 200, text: str = "", json_data: Any = None):
        self.status_code = status_code
        self.text = text
        self._json = json_data

    def json(self) -> Any:
        if self._json is not None:
            return self._json
        return json.loads(self.text)


def _install_httpx_router(monkeypatch: pytest.MonkeyPatch, routes: Dict[str, Any]) -> list[str]:
    calls: list[str] = []

    def _fake_get(url: str, **kwargs: Any) -> _MockResponse:
        calls.append(url)
        if url in routes:
            val = routes[url]
            return val(url) if callable(val) else val
        for pattern, val in routes.items():
            if pattern in url:
                return val(url) if callable(val) else val
        return _MockResponse(status_code=404, text="Not Found")

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str, **kwargs: Any) -> _MockResponse:
            return _fake_get(url, **kwargs)

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    return calls


def _assert_manifest_schema(record: Dict[str, Any], *, artifact_kind: str = "raw_document") -> None:
    assert set(record.keys()) == EXPECTED_MANIFEST_KEYS
    assert record["source_id"].startswith("src_")
    assert record["artifact_kind"] == artifact_kind
    assert len(record["sha256"]) == 64
    assert record["status"] == "active"


# ======================================================================
# 1. BlogFeedAdapter Tests
# ======================================================================


def test_blog_feed_discovery_transforms_and_relative_link(monkeypatch: pytest.MonkeyPatch):
    # Direct feed URLs
    assert BlogFeedAdapter.discover_feed_url("https://example.com/blog/rss.xml") == "https://example.com/blog/rss.xml"
    assert BlogFeedAdapter.discover_feed_url("https://example.com/posts.atom") == "https://example.com/posts.atom"
    assert BlogFeedAdapter.discover_feed_url("https://example.com/feed") == "https://example.com/feed"

    # Substack and Medium URL transforms
    assert BlogFeedAdapter.discover_feed_url("https://deniznotes.substack.com") == "https://deniznotes.substack.com/feed"
    assert BlogFeedAdapter.discover_feed_url("https://deniznotes.substack.com/") == "https://deniznotes.substack.com/feed"
    assert BlogFeedAdapter.discover_feed_url("https://medium.com/@deniz_kaya") == "https://medium.com/feed/@deniz_kaya"

    # HTML <link rel="alternate"> relative href resolution (inline html_text)
    sample_html = """
    <html>
      <head>
        <title>Deniz Notes</title>
        <link rel="stylesheet" href="/style.css" />
        <link rel="alternate" type="application/atom+xml; charset=utf-8" href="../feeds/main.xml" />
      </head>
      <body><p>Hello</p></body>
    </html>
    """
    resolved = BlogFeedAdapter.discover_feed_url("https://denizkaya.dev/blog/index.html", html_text=sample_html)
    assert resolved == "https://denizkaya.dev/feeds/main.xml"

    # HTML fetched via httpx.get when html_text is omitted
    _install_httpx_router(
        monkeypatch,
        {
            "https://denizkaya.dev": _MockResponse(
                200,
                text='<html><head><link rel="alternate" type="application/rss+xml" href="/rss/posts.rss"></head></html>',
            )
        },
    )
    assert BlogFeedAdapter.discover_feed_url("https://denizkaya.dev") == "https://denizkaya.dev/rss/posts.rss"


def test_blog_multi_author_zero_substitution_downgrade_and_html_fallback(monkeypatch: pytest.MonkeyPatch):
    dirs = settings.get_target_dirs("Deniz Kaya")
    multi_author_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Systems Collective</title>
        <item>
          <title>Deterministic Fault Tolerance</title>
          <link>https://collective.example.com/posts/fault-tolerance</link>
          <author>Deniz Kaya</author>
          <pubDate>Mon, 04 May 2026 10:00:00 GMT</pubDate>
          <description><![CDATA[<p>Ben dağıtık sistemlerde deterministik durum makinelerini tercih ediyorum. İletişim: deniz@example.com</p>]]></description>
        </item>
        <item>
          <title>Frontend Animation Notes</title>
          <link>https://collective.example.com/posts/animations</link>
          <author>Mehmet Demir</author>
          <pubDate>Tue, 05 May 2026 11:30:00 GMT</pubDate>
          <description><![CDATA[<p>CSS geçişlerinde yay fiziği her zaman daha doğal hissettirir.</p>]]></description>
        </item>
      </channel>
    </rss>
    """
    article_only_html = """
    <html>
      <head><title>Zero Copy Serialization</title></head>
      <body>
        <nav>Menu Home About</nav>
        <article>
          <h1>Zero Copy Serialization</h1>
          <p>Bellek kopyalamasını azaltmak gecikme kuyruğunu doğrudan iyileştirir.</p>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    _install_httpx_router(
        monkeypatch,
        {
            "https://collective.example.com": _MockResponse(
                200,
                text='<html><head><link rel="alternate" type="application/rss+xml" href="/feed.xml"></head></html>',
            ),
            "https://collective.example.com/feed.xml": _MockResponse(200, text=multi_author_rss),
            "https://denizkaya.dev/essays/zero-copy": _MockResponse(200, text=article_only_html),
        },
    )

    records = BlogFeedAdapter.ingest_blog(
        "https://collective.example.com",
        "Deniz Kaya",
        dirs.raw_data_dir,
        account_id=None,
        authorship="self",
    )
    assert len(records) == 2
    by_title = {r["title"]: r for r in records}

    own_rec = by_title["Deterministic Fault Tolerance"]
    _assert_manifest_schema(own_rec)
    assert own_rec["platform"] == "blog"
    assert own_rec["source_type"] == "blog_post"
    assert own_rec["target_passages_count"] >= 1
    own_text = (dirs.raw_data_dir / own_rec["file_name"]).read_text(encoding="utf-8")
    own_fm, _, _ = parse_yaml_frontmatter_and_body(own_text)
    assert own_fm["who_provenance"] == "trusted_v1"
    assert own_fm["authorship_mode"] == "self"
    assert own_fm["speaker"] == "TARGET_PRIMARY"
    assert own_fm["visibility"] == "public_persona"
    assert "[REDACTED_EMAIL]" in own_text
    assert "deniz@example.com" not in own_text

    # Co-author Mehmet Demir MUST be downgraded from self -> unknown (Zero-Substitution gate)
    guest_rec = by_title["Frontend Animation Notes"]
    _assert_manifest_schema(guest_rec)
    assert guest_rec["target_passages_count"] == 0
    guest_text = (dirs.raw_data_dir / guest_rec["file_name"]).read_text(encoding="utf-8")
    guest_fm, _, _ = parse_yaml_frontmatter_and_body(guest_text)
    assert guest_fm["authorship_mode"] == "unknown"
    assert guest_fm["speaker"] == "ATTRIBUTION_UNKNOWN"
    assert extract_target_primary_passages(guest_text, target_name="Deniz Kaya", source_id=guest_rec["file_name"]) == []

    # Single-article HTML fallback when no feed exists
    single_recs = BlogFeedAdapter.ingest_blog(
        "https://denizkaya.dev/essays/zero-copy",
        "Deniz Kaya",
        dirs.raw_data_dir,
        account_id="acc_blog_1122334455",
        authorship="self",
    )
    assert len(single_recs) == 1
    _assert_manifest_schema(single_recs[0])
    assert single_recs[0]["account_id"] == "acc_blog_1122334455"
    assert single_recs[0]["target_passages_count"] >= 1
    single_md = (dirs.raw_data_dir / single_recs[0]["file_name"]).read_text(encoding="utf-8")
    single_fm, _, _ = parse_yaml_frontmatter_and_body(single_md)
    assert single_fm["account_id"] == "acc_blog_1122334455"
    assert "Bellek kopyalamasını azaltmak" in single_md


# ======================================================================
# 2. YouTubeAdapter Tests
# ======================================================================


def test_youtube_id_extraction_and_caption_deduplication_vtt_srt_json3():
    assert YouTubeAdapter.extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=12s") == "dQw4w9WgXcQ"
    assert YouTubeAdapter.extract_video_id("https://youtu.be/dQw4w9WgXcQ?si=xyz") == "dQw4w9WgXcQ"
    assert YouTubeAdapter.extract_video_id("https://www.youtube.com/shorts/shortVid01") == "shortVid01"
    assert YouTubeAdapter.extract_video_id("https://www.youtube.com/embed/embVid99") == "embVid99"
    assert YouTubeAdapter.extract_video_id("https://www.youtube.com/channel/UCabcdef123456") is None

    assert (
        YouTubeAdapter.extract_channel_feed_url("https://www.youtube.com/channel/UCabcdef123456")
        == "https://www.youtube.com/feeds/videos.xml?channel_id=UCabcdef123456"
    )
    handle_html = '<html><head><script>var ytInitialData = {"externalId":"UC9988776655"};</script></head></html>'
    assert (
        YouTubeAdapter.extract_channel_feed_url("https://www.youtube.com/@denizkaya", html_text=handle_html)
        == "https://www.youtube.com/feeds/videos.xml?channel_id=UC9988776655"
    )

    # WebVTT with inline <c> timestamps and rolling repeated lines
    raw_vtt = """WEBVTT
Kind: captions
Language: tr

00:00:01.000 --> 00:00:03.000 align:start position:0%
Sistem <00:00:01.500><c>mimarisinde</c> güvenilirlik

00:00:03.000 --> 00:00:05.500 align:start position:0%
Sistem mimarisinde güvenilirlik
her zaman <c.colorE5E5E5>önceliklidir.</c>

00:00:05.500 --> 00:00:08.000
her zaman önceliklidir.
Bu yüzden kapsamlı testler yazıyoruz.
"""
    cleaned_vtt = YouTubeAdapter.clean_caption_text(raw_vtt)
    assert "WEBVTT" not in cleaned_vtt
    assert "-->" not in cleaned_vtt
    assert "<c>" not in cleaned_vtt
    assert cleaned_vtt.count("Sistem mimarisinde güvenilirlik") == 1
    assert cleaned_vtt.count("her zaman önceliklidir.") == 1
    assert "Bu yüzden kapsamlı testler yazıyoruz." in cleaned_vtt

    # SRT format
    raw_srt = """1
00:00:01,000 --> 00:00:03,200
Dağıtık mutabakat algoritmaları dikkat ister.

2
00:00:03,200 --> 00:00:06,000
Dağıtık mutabakat algoritmaları dikkat ister.
Özellikle ağ bölünmesi yaşandığında.
"""
    cleaned_srt = YouTubeAdapter.clean_caption_text(raw_srt)
    assert cleaned_srt.count("Dağıtık mutabakat algoritmaları dikkat ister.") == 1
    assert "Özellikle ağ bölünmesi yaşandığında." in cleaned_srt

    # YouTube json3 format
    raw_json3 = json.dumps({
        "events": [
            {"tStartMs": 0, "segs": [{"utf8": "Veri bütünlüğü "}, {"utf8": "asla taviz kaldırmaz."}]},
            {"tStartMs": 2000, "segs": [{"utf8": "Veri bütünlüğü asla taviz kaldırmaz."}]},
            {"tStartMs": 4000, "segs": [{"utf8": "[Music]"}]},
            {"tStartMs": 5000, "segs": [{"utf8": "Her katmanda doğrulama şarttır."}]},
        ]
    })
    cleaned_json3 = YouTubeAdapter.clean_caption_text(raw_json3)
    assert cleaned_json3.count("Veri bütünlüğü asla taviz kaldırmaz.") == 1
    assert "[Music]" not in cleaned_json3
    assert "Her katmanda doğrulama şarttır." in cleaned_json3


def test_youtube_uploader_gate_and_atom_oembed_metadata_honesty(monkeypatch: pytest.MonkeyPatch):
    dirs = settings.get_target_dirs("Deniz Kaya")

    # 1. Linked channel (even with handle/brand channel name) -> TARGET_PRIMARY
    linked_rec = YouTubeAdapter.ingest_youtube_transcript(
        "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nBen sistem tasarımında basitliği savunuyorum.",
        video_id="vid_own_01",
        title="Simplicity in Architecture",
        channel_name="Deniz Systems Lab",
        source_url="https://www.youtube.com/watch?v=vid_own_01",
        target_name="Deniz Kaya",
        raw_data_dir=dirs.raw_data_dir,
        account_id="acc_youtube_abcdef1234",
        authorship="self",
        published="2026-04-10T12:00:00Z",
    )
    _assert_manifest_schema(linked_rec)
    assert linked_rec["file_name"] == "youtube_vid_own_01.md"
    assert linked_rec["target_passages_count"] == 1
    linked_md = (dirs.raw_data_dir / "youtube_vid_own_01.md").read_text(encoding="utf-8")
    linked_fm, _, _ = parse_yaml_frontmatter_and_body(linked_md)
    assert linked_fm["authorship_mode"] == "self"
    assert linked_fm["speaker"] == "TARGET_PRIMARY"
    assert linked_fm["account_id"] == "acc_youtube_abcdef1234"
    assert linked_fm["source_type"] == "youtube_transcript"

    # 2. Unlinked third-party commentary channel talking ABOUT Deniz Kaya -> downgraded to ATTRIBUTION_UNKNOWN!
    third_party_rec = YouTubeAdapter.ingest_youtube_transcript(
        "WEBVTT\n\n00:00:01.000 --> 00:00:05.000\nBugün Deniz Kaya'nın son yazılım projesini inceliyoruz.",
        video_id="vid_other_02",
        title="Reviewing Deniz Kaya",
        channel_name="Tech Drama Daily",
        source_url="https://www.youtube.com/watch?v=vid_other_02",
        target_name="Deniz Kaya",
        raw_data_dir=dirs.raw_data_dir,
        account_id=None,
        authorship="self",
    )
    _assert_manifest_schema(third_party_rec)
    assert third_party_rec["target_passages_count"] == 0
    tp_md = (dirs.raw_data_dir / "youtube_vid_other_02.md").read_text(encoding="utf-8")
    tp_fm, _, _ = parse_yaml_frontmatter_and_body(tp_md)
    assert tp_fm["authorship_mode"] == "unknown"
    assert tp_fm["speaker"] == "ATTRIBUTION_UNKNOWN"
    assert extract_target_primary_passages(tp_md, target_name="Deniz Kaya", source_id="youtube_vid_other_02.md") == []

    # 3. Atom channel feed + oEmbed fallback when no subtitles exist -> honest youtube_metadata_context
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns:yt="http://www.youtube.com/xml/schemas/2015"
          xmlns:media="http://search.yahoo.com/mrss/"
          xmlns="http://www.w3.org/2005/Atom">
      <title>Deniz Kaya</title>
      <author><name>Deniz Kaya</name></author>
      <entry>
        <yt:videoId>vid_nocap_03</yt:videoId>
        <title>Rust Memory Layout Deep Dive</title>
        <link rel="alternate" href="https://www.youtube.com/watch?v=vid_nocap_03"/>
        <published>2026-05-01T15:00:00+00:00</published>
        <media:group>
          <media:description>Bu videoda bellek hizalama ve sıfır maliyetli soyutlamalar anlatılmaktadır.</media:description>
        </media:group>
      </entry>
    </feed>
    """
    _install_httpx_router(
        monkeypatch,
        {
            "https://www.youtube.com/feeds/videos.xml?channel_id=UCdeniz123": _MockResponse(200, text=atom_xml),
            "https://www.youtube.com/oembed": _MockResponse(
                200,
                json_data={"title": "Rust Memory Layout Deep Dive", "author_name": "Deniz Kaya"},
            ),
        },
    )
    # Force yt_dlp caption lookup to return None inside an isolated monkeypatch context
    with monkeypatch.context() as mp_nocap:
        mp_nocap.setattr(YouTubeAdapter, "_try_extract_ytdlp_captions", classmethod(lambda cls, u: None))
        meta_recs = YouTubeAdapter.ingest_youtube_url(
            "https://www.youtube.com/channel/UCdeniz123",
            "Deniz Kaya",
            dirs.raw_data_dir,
            account_id="acc_youtube_abcdef1234",
            authorship="self",
        )
    assert len(meta_recs) == 1
    _assert_manifest_schema(meta_recs[0])
    assert meta_recs[0]["source_type"] == "youtube_metadata_context"
    assert meta_recs[0]["target_passages_count"] == 0
    meta_md = (dirs.raw_data_dir / "youtube_vid_nocap_03.md").read_text(encoding="utf-8")
    meta_fm, _, _ = parse_yaml_frontmatter_and_body(meta_md)
    assert meta_fm["source_type"] == "youtube_metadata_context"
    assert meta_fm["authorship_mode"] == "unknown"
    assert meta_fm["speaker"] == "ATTRIBUTION_UNKNOWN"

    # 4. Subtitle extraction via mocked yt_dlp (skip_download=True, download=False)
    captured_opts: Dict[str, Any] = {}

    class _FakeYDL:
        def __init__(self, opts: Dict[str, Any]):
            captured_opts.update(opts)

        def __enter__(self) -> "_FakeYDL":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def extract_info(self, url: str, download: bool = False) -> Dict[str, Any]:
            assert download is False
            return {
                "id": "vid_sub_04",
                "title": "Consensus Protocols Talk",
                "uploader": "Deniz Kaya",
                "upload_date": "20260502",
                "subtitles": {
                    "tr": [{"ext": "vtt", "url": "https://captions.example.test/vid_sub_04.vtt"}]
                },
            }

    fake_ytdlp = types.ModuleType("yt_dlp")
    fake_ytdlp.YoutubeDL = _FakeYDL  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_ytdlp)
    _install_httpx_router(
        monkeypatch,
        {
            "https://captions.example.test/vid_sub_04.vtt": _MockResponse(
                200,
                text="WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nRaft ve Paxos arasındaki temel fark lider seçimidir.",
            )
        },
    )
    sub_recs = YouTubeAdapter.ingest_youtube_url(
        "https://www.youtube.com/watch?v=vid_sub_04",
        "Deniz Kaya",
        dirs.raw_data_dir,
        account_id="acc_youtube_abcdef1234",
    )
    assert captured_opts.get("skip_download") is True
    assert "postprocessors" not in captured_opts
    assert len(sub_recs) == 1
    assert sub_recs[0]["source_type"] == "youtube_transcript"
    assert sub_recs[0]["target_passages_count"] == 1


# ======================================================================
# 3. SpotifyAdapter Tests
# ======================================================================


def test_spotify_streaming_history_30s_filter_and_playlist_stamping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dirs = settings.get_target_dirs("Deniz Kaya")
    adapter = SpotifyAdapter("Deniz Kaya", dirs)

    # 1. StreamingHistory_music_0.json with plays < 30000ms (must be skipped!) and >= 30000ms
    history_file = tmp_path / "StreamingHistory_music_0.json"
    history_file.write_text(
        json.dumps([
            {
                "endTime": "2026-04-01 22:10",
                "artistName": "Radiohead",
                "trackName": "Weird Fishes/Arpeggi",
                "msPlayed": 318000,
            },
            {
                "endTime": "2026-04-01 22:11",
                "artistName": "Accidental Skip Artist",
                "trackName": "Two Second Noise",
                "msPlayed": 2400,
            },
            {
                "endTime": "2026-04-01 22:12",
                "artistName": "Almost Thirty Artist",
                "trackName": "Twenty Nine Point Nine",
                "msPlayed": 29999,
            },
            {
                "endTime": "2026-04-01 22:18",
                "artistName": "Nils Frahm",
                "trackName": "Says",
                "msPlayed": 30000,
            },
        ]),
        encoding="utf-8",
    )

    hist_rec = adapter.ingest_export_file(history_file, account_id="acc_spotify_9988776655")
    assert hist_rec is not None
    _assert_manifest_schema(hist_rec, artifact_kind="cultural_signal")
    assert hist_rec["platform"] == "spotify"
    assert hist_rec["file_name"] == "cultural_signals.json"
    assert hist_rec["account_id"] == "acc_spotify_9988776655"
    assert hist_rec["target_passages_count"] == 0

    # 2. Public Spotify playlist URL mocked via embed __NEXT_DATA__
    embed_payload = {
        "props": {
            "pageProps": {
                "state": {
                    "data": {
                        "entity": {
                            "name": "Late Night Systems Coding",
                            "trackList": [
                                {"title": "Teardrop", "subtitle": "Massive Attack"},
                                {"title": " Avril 14th ", "subtitle": "Aphex Twin"},
                            ],
                        }
                    }
                }
            }
        }
    }
    embed_html = f'<html><body><script id="__NEXT_DATA__" type="application/json">{json.dumps(embed_payload)}</script></body></html>'
    _install_httpx_router(
        monkeypatch,
        {"https://open.spotify.com/embed/playlist/37i9dQZF1DX8Uebhn9wzrS": _MockResponse(200, text=embed_html)},
    )

    pl_url = "https://open.spotify.com/playlist/37i9dQZF1DX8Uebhn9wzrS"
    pl_rec = adapter.ingest_playlist_url(pl_url, account_id="acc_spotify_9988776655")
    assert pl_rec is not None
    _assert_manifest_schema(pl_rec, artifact_kind="cultural_signal")
    assert pl_rec["title"] == "Late Night Systems Coding"

    # Verify vault/cultural_signals.json isolation & provenance stamping
    signals = load_cultural_signals(dirs.vault_dir)
    assert signals["epistemic_framing"] == "SUPPORTING_CULTURAL_CONTEXT_ONLY"
    top_artist_names = {a["name"] for a in signals["top_artists"]}
    assert "Radiohead" in top_artist_names
    assert "Nils Frahm" in top_artist_names
    assert "Massive Attack" in top_artist_names
    assert "Accidental Skip Artist" not in top_artist_names
    assert "Almost Thirty Artist" not in top_artist_names

    playlists_by_src = {p["source"]: p for p in signals["playlists"]}
    assert playlists_by_src["StreamingHistory_music_0.json"]["track_count"] == 2
    assert playlists_by_src["StreamingHistory_music_0.json"]["source_id"] == hist_rec["source_id"]
    assert playlists_by_src["StreamingHistory_music_0.json"]["account_id"] == "acc_spotify_9988776655"
    assert playlists_by_src[pl_url]["source_id"] == pl_rec["source_id"]
    assert playlists_by_src[pl_url]["account_id"] == "acc_spotify_9988776655"

    # STRICT ISOLATION: ZERO files written into raw_data/ speech corpus!
    assert list(dirs.raw_data_dir.glob("*")) == []


# ======================================================================
# 4. SocialMediaAdapter & MultiPlatformAdapterHub Tests
# ======================================================================


def test_social_exports_twitter_instagram_linkedin_tiktok_and_reddit_rss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    dirs = settings.get_target_dirs("Deniz Kaya")
    export_dir = tmp_path / "exports"
    export_dir.mkdir()

    # 1. X / Twitter tweets.js (with JS prefix, retweet skip, and PII redaction)
    (export_dir / "tweets.js").write_text(
        "window.YTD.tweets.part0 = "
        + json.dumps([
            {
                "tweet": {
                    "id_str": "101",
                    "created_at": "2026-04-12T09:30:00Z",
                    "full_text": "Dağıtık sistemlerde idempotency hayat kurtarır. Bana ulaşın: +90 532 123 45 67",
                    "retweeted": False,
                }
            },
            {
                "tweet": {
                    "id_str": "102",
                    "created_at": "2026-04-12T10:00:00Z",
                    "full_text": "RT @someone_else: Bu başkasının yazdığı bir retweet metnidir.",
                    "retweeted": False,
                }
            },
        ])
        + ";",
        encoding="utf-8",
    )

    # 2. Instagram posts_1.json (+ binary .jpg file alongside to ensure safe directory traversal)
    (export_dir / "posts_1.json").write_text(
        json.dumps([
            {
                "media": [
                    {
                        "uri": "media/posts/photo1.jpg",
                        "creation_timestamp": 1713000000,
                        "title": "Gece yarısı laboratuvarda yeni derleyici optimizasyonları üzerinde çalışıyorum.",
                    }
                ]
            }
        ]),
        encoding="utf-8",
    )
    (export_dir / "photo1.jpg").write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF")

    # 3. LinkedIn Shares.csv
    (export_dir / "Shares.csv").write_text(
        "Date,ShareLink,ShareCommentary,SharedUrl,MediaUrl,Visibility\n"
        '2026-04-15 14:00:00,https://linkedin.com/feed/update/1,"Mühendislik ekiplerinde teknik borç yönetimi açık iletişim gerektirir.",,,PUBLIC\n',
        encoding="utf-8",
    )

    # 4. TikTok user_data.json
    (export_dir / "user_data.json").write_text(
        json.dumps({
            "Video": {
                "Videos": {
                    "VideoList": [
                        {
                            "Date": "2026-04-18 19:45:00",
                            "Desc": " 60 saniyede sıfır kopyalı ağ tamponu tasarımı anlatımı. ",
                        }
                    ]
                }
            }
        }),
        encoding="utf-8",
    )

    # 5. Local YouTube .vtt file in same export bundle
    (export_dir / "keynote [ytLocal09].vtt").write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nAçık kaynak araçlarda tekrarlanabilir derleme şarttır.\n",
        encoding="utf-8",
    )

    hub = MultiPlatformAdapterHub("Deniz Kaya", dirs)
    export_records = hub.ingest_export_path(export_dir)
    assert len(export_records) == 5

    by_plat = {r["platform"]: r for r in export_records}
    assert set(by_plat.keys()) == {"twitter", "instagram", "linkedin", "tiktok", "youtube"}

    for plat in ("twitter", "instagram", "linkedin", "tiktok"):
        rec = by_plat[plat]
        _assert_manifest_schema(rec)
        assert rec["file_name"].startswith(f"social_{plat}_")
        assert rec["source_type"] == "social_public_text"
        assert rec["target_passages_count"] >= 1
        md_text = (dirs.raw_data_dir / rec["file_name"]).read_text(encoding="utf-8")
        fm, _, _ = parse_yaml_frontmatter_and_body(md_text)
        assert fm["who_provenance"] == "trusted_v1"
        assert fm["authorship_mode"] == "self"
        assert fm["speaker"] == "TARGET_PRIMARY"
        assert fm["visibility"] == "public_persona"

    tw_md = (dirs.raw_data_dir / by_plat["twitter"]["file_name"]).read_text(encoding="utf-8")
    assert "idempotency hayat kurtarır" in tw_md
    assert "başkasının yazdığı bir retweet" not in tw_md
    assert "[REDACTED_PHONE]" in tw_md
    assert "532 123 45 67" not in tw_md

    # 6. Mocked Reddit public user RSS feed via MultiPlatformAdapterHub.sync_linked_account
    reddit_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>overview for deniz_codes</title>
      <entry>
        <title>Why deterministic simulation testing catches subtle race conditions</title>
        <link href="https://www.reddit.com/r/distributed/comments/abc/why_deterministic/" />
        <updated>2026-05-03T18:20:00+00:00</updated>
        <content type="html"><![CDATA[<div><p>Simülasyon tabanlı testler saat kayması hatalarını üretimden önce yakalar.</p><a href="https://reddit.com">[link]</a> <a href="https://reddit.com">[comments]</a></div>]]></content>
      </entry>
    </feed>
    """
    _install_httpx_router(
        monkeypatch,
        {"https://www.reddit.com/user/deniz_codes/submitted.rss": _MockResponse(200, text=reddit_rss)},
    )

    linked_reddit = {
        "account_id": "acc_reddit_5566778899",
        "platform": "reddit",
        "url": "https://www.reddit.com/user/deniz_codes",
        "handle": "@deniz_codes",
        "authorship": "self",
        "status": "active",
    }
    reddit_recs = hub.sync_linked_account(linked_reddit)
    assert len(reddit_recs) == 1
    _assert_manifest_schema(reddit_recs[0])
    assert reddit_recs[0]["platform"] == "reddit"
    assert reddit_recs[0]["account_id"] == "acc_reddit_5566778899"
    assert reddit_recs[0]["target_passages_count"] >= 1
    reddit_md = (dirs.raw_data_dir / reddit_recs[0]["file_name"]).read_text(encoding="utf-8")
    assert "Simülasyon tabanlı testler" in reddit_md

    # Revoked accounts must not sync
    revoked_acc = dict(linked_reddit, status="revoked")
    assert hub.sync_linked_account(revoked_acc) == []

    # Direct SocialMediaAdapter Reddit JSON endpoint verification
    _install_httpx_router(
        monkeypatch,
        {
            "https://www.reddit.com/user/deniz_codes/submitted.json": _MockResponse(
                200,
                json_data={
                    "data": {
                        "children": [
                            {
                                "data": {
                                    "title": "Lock-free ring buffer notes",
                                    "selftext": "Atomik işaretçi güncellemelerinde bellek bariyeri sırası kritiktir.",
                                    "created_utc": 1715000000,
                                }
                            }
                        ]
                    }
                },
            )
        },
    )
    json_recs = SocialMediaAdapter.ingest_reddit_url(
        "https://www.reddit.com/user/deniz_codes/submitted.json",
        "Deniz Kaya",
        dirs.raw_data_dir,
        account_id="acc_reddit_5566778899",
    )
    assert len(json_recs) == 1
    _assert_manifest_schema(json_recs[0])
    assert json_recs[0]["target_passages_count"] >= 1


def test_spotify_extended_endsong_and_exportify_csv_isolation(tmp_path: Path):
    dirs = settings.get_target_dirs("Deniz Kaya")
    adapter = SpotifyAdapter("Deniz Kaya", dirs)

    endsong = tmp_path / "endsong_0.json"
    endsong.write_text(
        json.dumps([
            {
                "ts": "2026-03-10T20:00:00Z",
                "ms_played": 195000,
                "master_metadata_track_name": "Windowlicker",
                "master_metadata_album_artist_name": "Aphex Twin",
            },
            {
                "ts": "2026-03-10T20:01:00Z",
                "ms_played": 12000,
                "master_metadata_track_name": "Skipped Intro",
                "master_metadata_album_artist_name": "Ignored Skip Band",
            },
        ]),
        encoding="utf-8",
    )
    exportify_csv = tmp_path / "focus_exportify.csv"
    exportify_csv.write_text(
        "Track Name,Artist Name(s),Genres\n"
        "Daydreaming,Radiohead,art rock\n",
        encoding="utf-8",
    )

    rec_end = adapter.ingest_export_file(endsong, account_id="acc_spotify_ext01")
    rec_csv = adapter.ingest_export_file(exportify_csv, account_id="acc_spotify_ext01")
    assert rec_end is not None and rec_csv is not None
    _assert_manifest_schema(rec_end, artifact_kind="cultural_signal")
    _assert_manifest_schema(rec_csv, artifact_kind="cultural_signal")

    signals = load_cultural_signals(dirs.vault_dir)
    artists = {a["name"] for a in signals["top_artists"]}
    assert "Aphex Twin" in artists
    assert "Radiohead" in artists
    assert "Ignored Skip Band" not in artists
    assert list(dirs.raw_data_dir.glob("*")) == []


def test_hub_ingest_url_routing_mojibake_and_login_wall_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dirs = settings.get_target_dirs("Deniz Kaya")
    hub = MultiPlatformAdapterHub("Deniz Kaya", dirs)

    substack_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Deniz Substack</title>
      <item>
        <title>Systems Thinking</title>
        <link>https://deniz.substack.com/p/systems-thinking</link>
        <author>Deniz Kaya</author>
        <description>Gerçek zamanlı sistemlerde geri basınç mekanizması çöküşü önler.</description>
      </item>
    </channel></rss>
    """
    _install_httpx_router(
        monkeypatch,
        {"https://deniz.substack.com/feed": _MockResponse(200, text=substack_rss)},
    )
    sub_recs = hub.ingest_url("https://deniz.substack.com", account_id="acc_substack_01")
    assert len(sub_recs) == 1
    assert sub_recs[0]["platform"] == "blog"
    assert sub_recs[0]["account_id"] == "acc_substack_01"

    # Login-walled social profile URLs must return empty list rather than scraping behind login gates
    assert hub.ingest_url("https://www.instagram.com/deniz_kaya/") == []
    assert hub.ingest_url("https://x.com/deniz_kaya") == []

    # Meta Latin-1 mojibake UTF-8 repair + local Reddit CSV export
    ig_mojibake = tmp_path / "posts_1.json"
    mojibake_str = "Görüntü işleme mimarisi".encode("utf-8").decode("latin-1")
    ig_mojibake.write_text(
        json.dumps([{"title": mojibake_str, "creation_timestamp": 1714000000}]),
        encoding="utf-8",
    )
    ig_recs = SocialMediaAdapter.ingest_instagram_export(ig_mojibake, "Deniz Kaya", dirs.raw_data_dir)
    assert len(ig_recs) == 1
    ig_md = (dirs.raw_data_dir / ig_recs[0]["file_name"]).read_text(encoding="utf-8")
    assert "Görüntü işleme mimarisi" in ig_md

    reddit_csv = tmp_path / "reddit_posts.csv"
    reddit_csv.write_text(
        "id,date,subreddit,title,body\n"
        "p1,2026-05-01T10:00:00Z,rust,Async traits note,Sıfır tahsisli durum makineleri gömülü sistemler için idealdir.\n",
        encoding="utf-8",
    )
    rd_recs = hub.ingest_export_path(reddit_csv)
    assert len(rd_recs) == 1
    assert rd_recs[0]["platform"] == "reddit"


