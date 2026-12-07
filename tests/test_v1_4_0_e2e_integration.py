"""
End-to-end integration tests for who?? v1.4.0:
CLI & Python SDK flow connecting AccountRegistry -> MultiPlatformAdapterHub -> LiveMonitor -> SourceLifecycleManager.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from who import CognitiveTwin
from who.cli import app
from who.config import settings

runner = CliRunner()


class _FakeHttpResp:
    def __init__(self, status_code: int = 200, text: str = "", json_data=None):
        self.status_code = status_code
        self.text = text
        self._json_data = json_data

    def json(self):
        if self._json_data is not None:
            return self._json_data
        return json.loads(self.text)


def test_v1_4_0_cli_and_sdk_account_sync_monitor_and_revocation_e2e(tmp_path: Path):
    """Full lifecycle: link accounts -> sync feeds & exports + rebuild -> monitor -> revoke & verify zero ghost traces."""
    target = "Deniz Kaya"

    # 1. Zero-Substitution gate rejects mismatched person display_name on CLI link-account
    bad_link = runner.invoke(
        app,
        [
            "link-account",
            "--target",
            target,
            "--url",
            "https://denizkaya.substack.com",
            "--display-name",
            "Mehmet Demir",
        ],
    )
    assert bad_link.exit_code != 0

    # 2. Link verified Blog (Substack) + Twitter export account + Spotify account via CLI & SDK
    r_blog = runner.invoke(
        app,
        [
            "link-account",
            "--target",
            target,
            "--url",
            "https://denizkaya.substack.com",
            "--display-name",
            "Deniz Kaya",
        ],
    )
    assert r_blog.exit_code == 0, r_blog.output

    twin = CognitiveTwin(target)
    tw_acc = twin.link_account("https://x.com/denizkaya_dev", platform="twitter")
    sp_acc = twin.link_account("https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO", platform="spotify")
    assert len(twin.list_accounts()) == 3

    r_list = runner.invoke(app, ["accounts", "--target", target])
    assert r_list.exit_code == 0
    assert "substack" in r_list.output.lower()
    assert "twitter" in r_list.output.lower()

    # 3. Prepare mocked Substack RSS feed, Spotify embed payload, and local X tweets.js export
    substack_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Deniz Kaya Notes</title>
      <item>
        <title>Dagitimli Sistemlerde Dogrulama</title>
        <link>https://denizkaya.substack.com/p/dagitimli-sistemler</link>
        <pubDate>Mon, 01 Dec 2026 10:30:00 +0300</pubDate>
        <description>Kriptografik telemetri ve acik protokol denetimi sistem guvenliginin temelidir. Belki olculebilir kanitlar uzlasiyi kolaylastirir.</description>
      </item>
    </channel></rss>"""

    spotify_next = {
        "props": {
            "pageProps": {
                "state": {
                    "data": {
                        "entity": {
                            "name": "Focus Coding Mix",
                            "trackList": [
                                {"title": "OrbitalEcho99", "subtitle": "Nils Frahm"},
                                {"title": "SynthHorizon77", "subtitle": "Olafur Arnalds"},
                            ],
                        }
                    }
                }
            }
        }
    }
    spotify_html = f'<html><body><script id="__NEXT_DATA__">{json.dumps(spotify_next)}</script></body></html>'

    def fake_http_get(url: str, **kwargs):
        if "substack.com" in url:
            return _FakeHttpResp(200, text=substack_rss)
        if "spotify.com" in url:
            return _FakeHttpResp(200, text=spotify_html)
        return _FakeHttpResp(404, text="Not found")

    class FakeHttpxClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url: str, **kw):
            return fake_http_get(url)

    tweets_js = tmp_path / "tweets.js"
    tweets_js.write_text(
        'window.YTD.tweets.part0 = [{"tweet": {"id_str": "101", "created_at": "Tue Dec 02 19:00:00 +0000 2026", '
        '"full_text": "Denizcilik navigasyon radar sistemlerinde otonom rota kalibrasyonu uzerine yeni notlar hazirladim."}}];',
        encoding="utf-8",
    )

    with (
        patch("who.harvest.source_adapters._http_get", side_effect=fake_http_get),
        patch("who.harvest.social_context_ingestor.httpx.Client", FakeHttpxClient),
    ):
        # Sync blog & spotify feeds via CLI
        r_sync = runner.invoke(app, ["sync-accounts", "--target", target])
        assert r_sync.exit_code == 0, r_sync.output

        # Sync twitter export tied specifically to tw_acc and trigger full vault rebuild via SDK
        sync_tw = twin.sync_accounts(account_id=tw_acc["account_id"], export_path=tweets_js, rebuild=True)
        assert sync_tw["ingested_items_count"] == 1
        assert sync_tw["rebuilt"] is True

    r_sources = runner.invoke(app, ["sources", "--target", target])
    assert r_sources.exit_code == 0

    dirs = settings.get_target_dirs(target, create=False)
    vec_before = (dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8").lower()
    assert "kriptografik" in vec_before
    assert "denizcilik" in vec_before
    cult_before = json.loads((dirs.vault_dir / "cultural_signals.json").read_text(encoding="utf-8"))
    assert any("Nils Frahm" in a["name"] for a in cult_before["top_artists"])

    # 4. Monitor command without --sources automatically polls linked Blog feed
    with patch("who.harvest.live_monitor.LiveMonitor.fetch_live_feed", return_value=[]) as mock_live:
        r_mon = runner.invoke(app, ["monitor", "--target", target])
        assert r_mon.exit_code == 0
        assert mock_live.called
        polled_urls = [c.args[0][0] for c in mock_live.call_args_list if c.args and c.args[0]]
        assert any("denizkaya.substack.com/feed" in u for u in polled_urls)

    # 5. Revoke Twitter account via CLI (`who revoke-source --account-id ...`) -> 'denizcilik' purged everywhere!
    r_rev = runner.invoke(
        app,
        ["revoke-source", "--target", target, "--account-id", tw_acc["account_id"]],
    )
    assert r_rev.exit_code == 0, r_rev.output

    vec_after_tw = (dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8").lower()
    char_after_tw = (dirs.vault_dir / "character.json").read_text(encoding="utf-8").lower()
    kg_after_tw = (dirs.vault_dir / "concept_network.json").read_text(encoding="utf-8").lower()
    assert "denizcilik" not in vec_after_tw
    assert "denizcilik" not in char_after_tw
    assert "denizcilik" not in kg_after_tw
    assert "kriptografik" in vec_after_tw

    # 6. Unlink Spotify account via SDK -> cultural_signals.json cleaned completely
    unlink_sp = twin.unlink_account(sp_acc["account_id"], revoke_sources=True, rebuild=True)
    assert unlink_sp["account"]["status"] == "revoked"
    assert not (dirs.vault_dir / "cultural_signals.json").exists()
    assert len(twin.list_accounts(include_revoked=False)) == 1
    assert len(twin.list_accounts(include_revoked=True)) == 3
