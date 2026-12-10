"""
Synthetic unit and regression tests for who?? v1.4.0 AccountRegistry:
- Platform normalization & URL inference across YouTube, Spotify, Substack, Medium,
  Instagram, X/Twitter, Reddit, TikTok, LinkedIn, GitHub, GitLab, Dev.to, HackerNews, RSS, and Blog
- Handle / channel / playlist slug extraction
- Strict Zero-Substitution identity gate on display_name (rejecting homonyms & name expansions)
- Handle-based account linking, deterministic account_id, and case-insensitive get_account lookups
- OSINT candidate promotion from osint_candidates.json with on-disk identity_status update
- Prefix-aware ownership verification (is_verified_target_account) with domain/path boundary guards
- Sync state tracking (mark_synced) and atomic revocation + re-linking lifecycle (unlink_account)
"""

from __future__ import annotations

import json

import pytest

from who.config import settings
from who.harvest.account_registry import SUPPORTED_PLATFORMS, AccountRegistry


def test_normalize_platform_and_supported_platforms_contract():
    """Verify SUPPORTED_PLATFORMS set and alias normalization rules."""
    expected = {
        "youtube",
        "spotify",
        "blog",
        "rss",
        "instagram",
        "twitter",
        "reddit",
        "linkedin",
        "tiktok",
        "github",
        "devto",
        "hackernews",
        "gitlab",
        "medium",
        "substack",
        "other_social",
    }
    assert SUPPORTED_PLATFORMS == expected
    assert AccountRegistry.SUPPORTED_PLATFORMS == expected

    assert AccountRegistry.normalize_platform("x") == "twitter"
    assert AccountRegistry.normalize_platform("X.COM") == "twitter"
    assert AccountRegistry.normalize_platform("x_twitter") == "twitter"
    assert AccountRegistry.normalize_platform("twitter.com") == "twitter"
    assert AccountRegistry.normalize_platform("yt") == "youtube"
    assert AccountRegistry.normalize_platform("youtu.be") == "youtube"
    assert AccountRegistry.normalize_platform("ig") == "instagram"
    assert AccountRegistry.normalize_platform("dev.to") == "devto"
    assert AccountRegistry.normalize_platform("hn") == "hackernews"
    assert AccountRegistry.normalize_platform("feed") == "rss"
    assert AccountRegistry.normalize_platform("atom") == "rss"
    assert AccountRegistry.normalize_platform("Spotify") == "spotify"
    assert AccountRegistry.normalize_platform("mastodon") == "other_social"
    assert AccountRegistry.normalize_platform("bluesky") == "other_social"


@pytest.mark.parametrize(
    ("raw_url", "expected_platform"),
    [
        ("https://www.youtube.com/@DenizKaya", "youtube"),
        ("https://youtu.be/dQw4w9WgXcQ", "youtube"),
        ("https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M", "spotify"),
        ("spotify:playlist:37i9dQZF1DXcBWIGoYBM5M", "spotify"),
        ("https://denizkaya.substack.com", "substack"),
        ("https://denizkaya.substack.com/p/cognitive-notes", "substack"),
        ("https://medium.com/@denizkaya", "medium"),
        ("https://denizkaya.medium.com/my-essay-123", "medium"),
        ("https://www.instagram.com/deniz_codes/", "instagram"),
        ("https://x.com/deniz_codes", "twitter"),
        ("https://twitter.com/deniz_codes/status/123456", "twitter"),
        ("https://www.reddit.com/user/deniz_codes", "reddit"),
        ("https://www.tiktok.com/@deniz_codes", "tiktok"),
        ("https://www.linkedin.com/in/deniz-kaya", "linkedin"),
        ("https://github.com/denizkaya", "github"),
        ("https://gitlab.com/denizkaya", "gitlab"),
        ("https://dev.to/denizkaya", "devto"),
        ("https://news.ycombinator.com/user?id=denizkaya", "hackernews"),
        ("https://denizkaya.dev/feed.xml", "rss"),
        ("https://denizkaya.dev/blog/atom.xml", "rss"),
        ("https://denizkaya.dev/feed", "rss"),
        ("https://denizkaya.dev", "blog"),
        ("http://notes.denizkaya.org/posts/architecture", "blog"),
        # Host boundary guard: domains ending in 'x.com' like netflix.com must NOT match x.com
        ("https://netflix.com/techblog", "blog"),
    ],
)
def test_infer_platform_from_url(raw_url: str, expected_platform: str):
    """Verify domain, scheme, and feed-path platform inference across all major platforms."""
    assert AccountRegistry.infer_platform_from_url(raw_url) == expected_platform


def test_extract_handle_across_platforms():
    """Verify clean @handle, channel ID, and playlist slug extraction."""
    assert AccountRegistry.extract_handle("https://www.youtube.com/@DenizKaya/videos", "youtube") == "@DenizKaya"
    assert (
        AccountRegistry.extract_handle("https://www.youtube.com/channel/UC9876543210abcdef", "youtube")
        == "UC9876543210abcdef"
    )
    assert (
        AccountRegistry.extract_handle("https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M", "spotify")
        == "37i9dQZF1DXcBWIGoYBM5M"
    )
    assert AccountRegistry.extract_handle("spotify:playlist:37i9dQZF1DXcBWIGoYBM5M", "spotify") == "37i9dQZF1DXcBWIGoYBM5M"
    assert AccountRegistry.extract_handle("https://open.spotify.com/user/denizkaya", "spotify") == "@denizkaya"
    assert AccountRegistry.extract_handle("https://denizkaya.substack.com", "substack") == "@denizkaya"
    assert AccountRegistry.extract_handle("https://medium.com/feed/@denizkaya", "medium") == "@denizkaya"
    assert AccountRegistry.extract_handle("https://x.com/deniz_codes", "twitter") == "@deniz_codes"
    assert AccountRegistry.extract_handle("https://www.instagram.com/deniz_codes/", "instagram") == "@deniz_codes"
    assert AccountRegistry.extract_handle("https://www.reddit.com/user/deniz_codes/submitted.rss", "reddit") == "@deniz_codes"
    assert AccountRegistry.extract_handle("https://www.tiktok.com/@deniz_codes", "tiktok") == "@deniz_codes"
    assert AccountRegistry.extract_handle("https://news.ycombinator.com/user?id=deniz_codes", "hackernews") == "@deniz_codes"
    assert AccountRegistry.extract_handle("https://denizkaya.dev", "blog") == ""
    assert AccountRegistry.extract_handle("https://denizkaya.dev/feed.xml", "rss") == ""


def test_zero_substitution_gate_rejects_mismatched_display_name():
    """
    Zero-Substitution protocol:
    - Mismatched display_name (e.g. 'Mehmet Demir' vs 'Deniz Kaya') raises ValueError.
    - Unauthorized middle-name expansion (e.g. 'Deniz Can Kaya' vs 'Deniz Kaya') raises ValueError.
    - Omitted display_name with arbitrary handle (e.g. '@deniz_codes') succeeds.
    - Matching display_name ('Deniz Kaya') succeeds.
    - Explicit 'user_explicit_override' allows pen-name / alias override when requested.
    """
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    reg = AccountRegistry(target, dirs)

    with pytest.raises(ValueError, match="Zero-Substitution identity gate rejected display_name 'Mehmet Demir'"):
        reg.link_account(
            "https://x.com/mehmet_demir",
            platform="x",
            display_name="Mehmet Demir",
        )

    with pytest.raises(ValueError, match="Zero-Substitution identity gate rejected display_name 'Deniz Can Kaya'"):
        reg.link_account(
            "https://github.com/denizcankaya",
            display_name="Deniz Can Kaya",
        )

    # Ensure rejected calls did not persist any accounts
    assert reg.list_accounts(include_revoked=True) == []

    # Handle linking without display_name is allowed
    handle_acc = reg.link_account("@deniz_codes", platform="x")
    assert handle_acc["platform"] == "twitter"
    assert handle_acc["handle"] == "@deniz_codes"
    assert handle_acc["url"] == "https://x.com/deniz_codes"
    assert handle_acc["display_name"] == ""
    assert handle_acc["authorship"] == "self"
    assert handle_acc["status"] == "active"
    assert handle_acc["account_id"].startswith("acc_twitter_")

    # Exact matching display_name succeeds
    gh_acc = reg.link_account(
        "https://github.com/deniz_codes",
        display_name="Deniz Kaya",
        notes="Primary code profile",
    )
    assert gh_acc["display_name"] == "Deniz Kaya"
    assert gh_acc["notes"] == "Primary code profile"

    # Explicit user_explicit_override permits known pen name
    pen_acc = reg.link_account(
        "https://penname.substack.com",
        display_name="Mehmet Demir",
        verified_by="user_explicit_override",
    )
    assert pen_acc["verified_by"] == "user_explicit_override"
    assert pen_acc["status"] == "active"


def test_handle_linking_schema_persistence_and_get_account_lookups():
    """Verify schema_version 1.4.0 persistence and get_account resolution by ID, URL, and @handle."""
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    reg = AccountRegistry(target, dirs)

    acc = reg.link_account("@Deniz_Codes", platform="instagram", authorship="auto")
    assert acc["authorship"] == "self"
    assert acc["revoked_at"] is None
    assert acc["last_synced_at"] is None
    assert acc["ingested_items_count"] == 0

    reg_path = dirs.vault_dir / "linked_accounts.json"
    assert reg_path.exists()
    raw_payload = json.loads(reg_path.read_text(encoding="utf-8"))
    assert raw_payload["schema_version"] == "1.4.0"
    assert raw_payload["target_name"] == "Deniz Kaya"
    assert len(raw_payload["accounts"]) == 1

    # Idempotent upsert produces identical deterministic account_id
    acc_again = reg.link_account("https://www.instagram.com/deniz_codes/")
    assert acc_again["account_id"] == acc["account_id"]
    assert len(reg.list_accounts()) == 1

    # Case-insensitive lookup by account_id, canonical URL, and @handle
    assert reg.get_account(acc["account_id"])["account_id"] == acc["account_id"]
    assert reg.get_account("https://instagram.com/deniz_codes")["account_id"] == acc["account_id"]
    assert reg.get_account("@deniz_codes")["account_id"] == acc["account_id"]
    assert reg.get_account("@DENIZ_CODES")["account_id"] == acc["account_id"]
    assert reg.get_account("nonexistent_account") is None


def test_promote_osint_candidate_updates_disk_and_enforces_zero_substitution():
    """
    Verify promote_osint_candidate reads raw_data/osint_candidates.json, promotes matching
    candidate with verified_by='promoted_candidate', marks identity_status='verified_linked' on disk,
    and blocks homonym candidates whose metadata name mismatches the target.
    """
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    cand_file = dirs.raw_data_dir / "osint_candidates.json"
    cand_file.write_text(
        json.dumps(
            {
                "target": target,
                "candidates": [
                    {
                        "platform": "GitHub",
                        "queried_username": "denizkaya",
                        "url": "https://github.com/denizkaya",
                        "identity_status": "candidate",
                        "metadata": {"name": "Deniz Kaya"},
                    },
                    {
                        "platform": "Dev.to",
                        "queried_username": "denizkaya",
                        "url": "https://dev.to/denizkaya",
                        "identity_status": "candidate",
                        "metadata": {"name": "Mehmet Demir"},
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    reg = AccountRegistry(target, dirs)

    # Promoting matching GitHub candidate (case-insensitive) succeeds and updates disk
    promoted = reg.promote_osint_candidate("github")
    assert promoted["platform"] == "github"
    assert promoted["url"] == "https://github.com/denizkaya"
    assert promoted["verified_by"] == "promoted_candidate"
    assert promoted["status"] == "active"

    persisted = json.loads(cand_file.read_text(encoding="utf-8"))
    gh_cand = next(c for c in persisted["candidates"] if c["platform"] == "GitHub")
    assert gh_cand["identity_status"] == "verified_linked"

    # Homonym candidate with mismatched metadata name 'Mehmet Demir' is blocked by Zero-Substitution
    with pytest.raises(ValueError, match="Zero-Substitution identity gate rejected display_name 'Mehmet Demir'"):
        reg.promote_osint_candidate("dev.to", url="https://dev.to/denizkaya")

    persisted_after = json.loads(cand_file.read_text(encoding="utf-8"))
    dev_cand = next(c for c in persisted_after["candidates"] if c["platform"] == "Dev.to")
    assert dev_cand["identity_status"] == "candidate"

    # Missing candidate raises ValueError
    with pytest.raises(ValueError, match="No matching OSINT candidate"):
        reg.promote_osint_candidate("gitlab")


def test_is_verified_target_account_prefix_matching_and_boundary_guards():
    """
    Verify prefix matching for articles/videos/posts under linked blog, Substack, Medium,
    YouTube channel, and X/Twitter accounts while rejecting spoofed hosts, sibling users,
    and non-self authorship accounts.
    """
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    reg = AccountRegistry(target, dirs)

    blog_acc = reg.link_account("https://denizkaya.dev")
    sub_acc = reg.link_account("https://denizkaya.substack.com")
    med_acc = reg.link_account("https://medium.com/@denizkaya")
    yt_acc = reg.link_account("https://www.youtube.com/channel/UC1234567890abcdef")
    tw_acc = reg.link_account("@deniz_codes", platform="x")
    reg.link_account("https://interviewarchive.org/deniz", authorship="interview")

    # Blog domain prefix + RSS feed under same domain
    ok, matched = reg.is_verified_target_account("https://denizkaya.dev/posts/2026/epistemic-rigor")
    assert ok is True and matched["account_id"] == blog_acc["account_id"]

    ok_rss, matched_rss = reg.is_verified_target_account("https://denizkaya.dev/feed.xml", platform="rss")
    assert ok_rss is True and matched_rss["account_id"] == blog_acc["account_id"]

    # Domain suffix spoof must be rejected
    assert reg.is_verified_target_account("https://denizkaya.dev.attacker.io/posts/1") == (False, None)

    # Substack author subdomain post & feed
    ok_sub, matched_sub = reg.is_verified_target_account("https://denizkaya.substack.com/p/twin-architecture")
    assert ok_sub is True and matched_sub["account_id"] == sub_acc["account_id"]
    assert reg.is_verified_target_account("https://otherauthor.substack.com/p/twin-architecture") == (False, None)

    # Medium user article & Medium /feed/@user transform, rejecting prefix-collision @denizkaya_other
    ok_med, matched_med = reg.is_verified_target_account("https://medium.com/@denizkaya/deep-dive-999")
    assert ok_med is True and matched_med["account_id"] == med_acc["account_id"]
    ok_med_feed, _ = reg.is_verified_target_account("https://medium.com/feed/@denizkaya")
    assert ok_med_feed is True
    assert reg.is_verified_target_account("https://medium.com/@denizkaya_impostor/deep-dive") == (False, None)
    assert reg.is_verified_target_account("https://medium.com/@mehmet/deep-dive") == (False, None)

    # YouTube channel subpaths & Atom channel_id feed
    ok_yt, matched_yt = reg.is_verified_target_account(
        "https://www.youtube.com/feeds/videos.xml?channel_id=UC1234567890abcdef"
    )
    assert ok_yt is True and matched_yt["account_id"] == yt_acc["account_id"]
    assert (
        reg.is_verified_target_account("https://www.youtube.com/feeds/videos.xml?channel_id=UC_SOMEONE_ELSE")
        == (False, None)
    )

    # X / Twitter cross-domain equivalence (x.com <-> twitter.com) and status prefix
    ok_tw, matched_tw = reg.is_verified_target_account("https://twitter.com/deniz_codes/status/1888777666")
    assert ok_tw is True and matched_tw["account_id"] == tw_acc["account_id"]
    assert reg.is_verified_target_account("https://x.com/other_person/status/1888777666") == (False, None)

    # Non-self authorship ('interview') must NOT pass is_verified_target_account
    assert reg.is_verified_target_account("https://interviewarchive.org/deniz/ep1") == (False, None)


def test_mark_synced_unlink_account_and_relink_lifecycle():
    """Verify sync counter accumulation, atomic revocation, verification cutoff, and clean re-linking."""
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    reg = AccountRegistry(target, dirs)

    acc = reg.link_account("https://denizkaya.substack.com", display_name="Deniz Kaya")
    acc_id = acc["account_id"]

    # Sync tracking accumulates ingested_items_count
    s1 = reg.mark_synced(acc_id, synced_at="2026-12-06T12:00:00+00:00", items_ingested=4)
    assert s1 is not None
    assert s1["last_synced_at"] == "2026-12-06T12:00:00+00:00"
    assert s1["ingested_items_count"] == 4

    s2 = reg.mark_synced(acc_id, items_ingested=3)
    assert s2 is not None
    assert s2["ingested_items_count"] == 7
    assert reg.mark_synced("acc_missing_0000000000") is None

    # Unlink / revoke account
    revoked = reg.unlink_account("https://denizkaya.substack.com", reason="mistaken_url")
    assert revoked["account_id"] == acc_id
    assert revoked["status"] == "revoked"
    assert revoked["revoked_at"] is not None
    assert revoked["revocation_reason"] == "mistaken_url"

    # Active list & ownership verification immediately exclude revoked account
    assert reg.list_accounts(include_revoked=False) == []
    all_accs = reg.list_accounts(include_revoked=True)
    assert len(all_accs) == 1 and all_accs[0]["status"] == "revoked"
    assert reg.is_verified_target_account("https://denizkaya.substack.com/p/post-1") == (False, None)

    # Unlinking an already-revoked or unknown account raises ValueError
    with pytest.raises(ValueError, match="No active linked account"):
        reg.unlink_account(acc_id)

    # Re-linking restores active status and resets revoked/sync state cleanly
    relinked = reg.link_account("https://denizkaya.substack.com", display_name="Deniz Kaya")
    assert relinked["account_id"] == acc_id
    assert relinked["status"] == "active"
    assert relinked["revoked_at"] is None
    assert relinked["last_synced_at"] is None
    assert relinked["ingested_items_count"] == 0
    assert len(reg.list_accounts()) == 1
    ok_after, _ = reg.is_verified_target_account("https://denizkaya.substack.com/p/post-1")
    assert ok_after is True


def test_spotify_reddit_uri_equivalence_vault_candidate_fallback_and_invalid_authorship():
    """Verify Spotify URI/URL equivalence, Reddit u/ vs user/, vault candidates fallback, and invalid authorship."""
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    reg = AccountRegistry(target, dirs)

    with pytest.raises(ValueError, match="Unsupported authorship mode"):
        reg.link_account("https://denizkaya.dev", authorship="bogus_mode")

    sp = reg.link_account("spotify:playlist:37i9dQZF1DXcBWIGoYBM5M")
    assert sp["platform"] == "spotify"
    ok_sp, sp_match = reg.is_verified_target_account("https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M")
    assert ok_sp is True and sp_match["account_id"] == sp["account_id"]

    rd = reg.link_account("u/deniz_codes", platform="reddit")
    ok_rd, rd_match = reg.is_verified_target_account("https://www.reddit.com/user/deniz_codes/submitted.rss")
    assert ok_rd is True and rd_match["account_id"] == rd["account_id"]

    # SocialOSINTHunter compatibility: vault/osint_candidates.json fallback when raw_data file absent
    vault_cand = dirs.vault_dir / "osint_candidates.json"
    vault_cand.write_text(
        json.dumps(
            {
                "target": target,
                "candidates": [
                    {
                        "platform": "GitLab",
                        "queried_username": "deniz_codes",
                        "url": "https://gitlab.com/deniz_codes",
                        "identity_status": "candidate",
                        "metadata": {"name": "deniz_codes"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    gl_acc = reg.promote_osint_candidate("GitLab")
    assert gl_acc["platform"] == "gitlab"
    assert json.loads(vault_cand.read_text(encoding="utf-8"))["candidates"][0]["identity_status"] == "verified_linked"

