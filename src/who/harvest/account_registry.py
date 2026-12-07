"""
Verified Multi-Platform Account Registry for who?? v1.4.0.

Persists user-confirmed and promoted OSINT accounts in `vault/linked_accounts.json`
with strict Zero-Substitution identity gating, deterministic account IDs, prefix-aware
ownership verification, and atomic revocation state management.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs, urlparse, urlunparse

from who.config import settings
from who.utils.entity_validator import is_strict_entity_match
from who.utils.logger import get_logger
from who.utils.provenance import normalize_authorship_mode

logger = get_logger("who.harvest.account_registry")

SCHEMA_VERSION = "1.4.0"

SUPPORTED_PLATFORMS: Set[str] = {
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

_PLATFORM_ALIASES: Dict[str, str] = {
    "x": "twitter",
    "x.com": "twitter",
    "www.x.com": "twitter",
    "x_twitter": "twitter",
    "twitter.com": "twitter",
    "www.twitter.com": "twitter",
    "yt": "youtube",
    "youtu.be": "youtube",
    "youtube.com": "youtube",
    "www.youtube.com": "youtube",
    "ig": "instagram",
    "insta": "instagram",
    "instagram.com": "instagram",
    "www.instagram.com": "instagram",
    "dev.to": "devto",
    "www.dev.to": "devto",
    "hn": "hackernews",
    "hacker_news": "hackernews",
    "hacker-news": "hackernews",
    "news.ycombinator.com": "hackernews",
    "feed": "rss",
    "atom": "rss",
    "rss_feed": "rss",
    "open.spotify.com": "spotify",
    "spotify.com": "spotify",
    "reddit.com": "reddit",
    "www.reddit.com": "reddit",
    "old.reddit.com": "reddit",
    "linkedin.com": "linkedin",
    "www.linkedin.com": "linkedin",
    "tiktok.com": "tiktok",
    "www.tiktok.com": "tiktok",
    "github.com": "github",
    "www.github.com": "github",
    "gitlab.com": "gitlab",
    "www.gitlab.com": "gitlab",
    "medium.com": "medium",
    "www.medium.com": "medium",
    "substack.com": "substack",
    "www.substack.com": "substack",
}

# Ordered domain rules for URL platform inference
_DOMAIN_PLATFORM_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("youtube.com", "youtu.be"), "youtube"),
    (("open.spotify.com", "spotify.com"), "spotify"),
    (("instagram.com", "instagr.am"), "instagram"),
    (("twitter.com", "x.com"), "twitter"),
    (("reddit.com", "redd.it"), "reddit"),
    (("linkedin.com",), "linkedin"),
    (("tiktok.com",), "tiktok"),
    (("github.com",), "github"),
    (("substack.com",), "substack"),
    (("medium.com",), "medium"),
    (("dev.to",), "devto"),
    (("news.ycombinator.com",), "hackernews"),
    (("gitlab.com",), "gitlab"),
)

# Multi-tenant root hosts where bare "/" must never prefix-match arbitrary users
_MULTI_TENANT_ROOT_HOSTS: Set[str] = {
    "youtube.com",
    "youtu.be",
    "spotify.com",
    "open.spotify.com",
    "instagram.com",
    "instagr.am",
    "twitter.com",
    "x.com",
    "reddit.com",
    "redd.it",
    "linkedin.com",
    "tiktok.com",
    "github.com",
    "gitlab.com",
    "dev.to",
    "news.ycombinator.com",
    "medium.com",
    "substack.com",
}

_BLOG_COMPATIBLE_PLATFORMS: Set[str] = {"blog", "rss", "substack", "medium"}

_RESERVED_PATH_SEGMENTS: Set[str] = {
    "watch",
    "shorts",
    "embed",
    "feeds",
    "feed",
    "playlist",
    "playlists",
    "explore",
    "search",
    "home",
    "login",
    "signup",
    "settings",
    "about",
    "privacy",
    "terms",
    "share",
    "intent",
    "i",
    "p",
    "reel",
    "reels",
    "stories",
    "r",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _host_matches(host: str, domain: str) -> bool:
    h = host.lower().strip(".")
    d = domain.lower().strip(".")
    return h == d or h.endswith(f".{d}")


def _strip_common_subdomain(host: str) -> str:
    h = host.lower().strip()
    if ":" in h:
        h = h.split(":", 1)[0]
    for prefix in ("www.", "m.", "mobile.", "old."):
        if h.startswith(prefix):
            h = h[len(prefix) :]
            break
    if h == "twitter.com":
        return "x.com"
    return h


def _looks_like_url(value: str) -> bool:
    raw = (value or "").strip()
    if not raw or raw.startswith("@") or " " in raw:
        return False
    low = raw.lower()
    if low.startswith(("http://", "https://", "spotify:")):
        return True
    # Bare domain with TLD and optional path, e.g. "github.com/deniz" or "deniz.substack.com"
    return bool(re.match(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:[/?#].*)?$", low))


def _parse_url_like(value: str):
    raw = (value or "").strip()
    if raw.lower().startswith(("http://", "https://", "spotify:")):
        return urlparse(raw)
    if _looks_like_url(raw):
        return urlparse(f"https://{raw}")
    return None


class AccountRegistry:
    """Manages verified linked external accounts for a target digital twin."""

    SCHEMA_VERSION = SCHEMA_VERSION
    SUPPORTED_PLATFORMS = SUPPORTED_PLATFORMS

    def __init__(self, target_name: str, target_dirs: Any = None):
        self.target_name = target_name
        self.dirs = target_dirs or settings.get_target_dirs(target_name)
        self.registry_file = Path(self.dirs.vault_dir) / "linked_accounts.json"

    # ------------------------------------------------------------------
    # Static / Class Platform & Handle Helpers
    # ------------------------------------------------------------------

    @classmethod
    def normalize_platform(cls, platform: str) -> str:
        """Normalize platform aliases and domains into SUPPORTED_PLATFORMS."""
        clean = str(platform or "").strip().lower()
        if not clean:
            return ""
        if clean in cls.SUPPORTED_PLATFORMS:
            return clean
        if clean in _PLATFORM_ALIASES:
            return _PLATFORM_ALIASES[clean]
        return "other_social"

    @classmethod
    def infer_platform_from_url(cls, url_or_handle: str) -> str:
        """Infer canonical platform from URL scheme, domain, or feed suffix."""
        raw = str(url_or_handle or "").strip()
        if not raw:
            return "other_social"

        low = raw.lower()
        if low.startswith("spotify:"):
            return "spotify"

        parsed = _parse_url_like(raw)
        if parsed is None:
            return "other_social"

        host = (parsed.hostname or "").lower()
        path_low = (parsed.path or "").lower()

        for domains, plat in _DOMAIN_PLATFORM_RULES:
            if any(_host_matches(host, dom) for dom in domains):
                return plat

        trimmed_path = path_low.rstrip("/")
        if (
            trimmed_path.endswith((".rss", ".xml", ".atom"))
            or trimmed_path.endswith(("/feed", "/rss", "/atom"))
            or "/feed/" in path_low
            or "/feeds/" in path_low
        ):
            return "rss"

        if low.startswith(("http://", "https://")) or host:
            return "blog"

        return "other_social"

    @classmethod
    def extract_handle(cls, url_or_handle: str, platform: str = "auto") -> str:
        """Extract clean @handle, username, channel ID, or playlist slug when identifiable."""
        raw = str(url_or_handle or "").strip()
        if not raw:
            return ""

        plat = (
            cls.infer_platform_from_url(raw)
            if not platform or str(platform).strip().lower() == "auto"
            else cls.normalize_platform(platform)
        )

        # Spotify URI form: spotify:playlist:<id> or spotify:user:<username>
        if raw.lower().startswith("spotify:"):
            parts = [p for p in raw.split(":") if p]
            if len(parts) >= 3:
                kind = parts[1].lower()
                ident = parts[2].strip()
                if not ident:
                    return ""
                return f"@{ident.lstrip('@')}" if kind == "user" else ident
            return ""

        # Non-URL handle / username / channel ID input
        if not _looks_like_url(raw):
            token = raw.strip().strip("/")
            if plat == "reddit" and token.lower().startswith("u/"):
                token = token[2:]
            if plat in {"blog", "rss"}:
                return ""
            if plat == "youtube" and re.match(r"^UC[A-Za-z0-9_-]{10,}$", token):
                return token
            clean_tok = token.lstrip("@").strip()
            return f"@{clean_tok}" if clean_tok else ""

        parsed = _parse_url_like(raw)
        if parsed is None:
            return ""

        host = (parsed.hostname or "").lower()
        segments = [seg for seg in (parsed.path or "").split("/") if seg]
        query = parse_qs(parsed.query or "")

        if plat == "youtube":
            if "channel_id" in query and query["channel_id"]:
                return query["channel_id"][0].strip()
            if "list" in query and query["list"] and (not segments or segments[0].lower() == "playlist"):
                return query["list"][0].strip()
            if not segments:
                return ""
            first = segments[0]
            if first.startswith("@") and len(first) > 1:
                return first
            if first.lower() == "channel" and len(segments) >= 2:
                return segments[1]
            if first.lower() in {"c", "user"} and len(segments) >= 2:
                return f"@{segments[1].lstrip('@')}"
            if first.lower() not in _RESERVED_PATH_SEGMENTS and not _host_matches(host, "youtu.be"):
                return f"@{first.lstrip('@')}"
            return ""

        if plat == "spotify":
            # Filter out embed / intl-* prefixes
            sp_segs = [
                s for s in segments if s.lower() != "embed" and not s.lower().startswith("intl-")
            ]
            if len(sp_segs) >= 2:
                kind, ident = sp_segs[0].lower(), sp_segs[1].strip()
                if not ident:
                    return ""
                if kind == "user":
                    return f"@{ident.lstrip('@')}"
                if kind in {"playlist", "artist", "show", "album"}:
                    return ident
            return ""

        if plat == "substack":
            if host.endswith(".substack.com") and host not in {"substack.com", "www.substack.com"}:
                sub = host[: -len(".substack.com")].split(".")[-1].strip()
                if sub and sub != "www":
                    return f"@{sub}"
            if segments and segments[0].startswith("@") and len(segments[0]) > 1:
                return segments[0]
            if len(segments) >= 2 and segments[0].lower() == "profile":
                return f"@{segments[1].lstrip('@')}"
            return ""

        if plat == "medium":
            if host.endswith(".medium.com") and host not in {"medium.com", "www.medium.com"}:
                sub = host[: -len(".medium.com")].split(".")[-1].strip()
                if sub and sub != "www":
                    return f"@{sub}"
            for seg in segments:
                if seg.startswith("@") and len(seg) > 1:
                    return seg
            return ""

        if plat == "reddit":
            if len(segments) >= 2 and segments[0].lower() in {"user", "u"}:
                return f"@{segments[1].lstrip('@')}"
            return ""

        if plat == "linkedin":
            if len(segments) >= 2 and segments[0].lower() in {"in", "company"}:
                return f"@{segments[1].lstrip('@')}"
            return ""

        if plat == "hackernews":
            uid = (query.get("id") or [""])[0].strip()
            return f"@{uid.lstrip('@')}" if uid else ""

        if plat in {"twitter", "instagram", "tiktok", "github", "gitlab", "devto"}:
            if segments:
                first = segments[0]
                if first.lower() not in _RESERVED_PATH_SEGMENTS:
                    clean_user = first.lstrip("@").strip()
                    return f"@{clean_user}" if clean_user else ""
            return ""

        if plat == "other_social":
            if segments and segments[0].startswith("@") and len(segments[0]) > 1:
                return segments[0]
            return ""

        return ""

    @classmethod
    def canonicalize_url(cls, url_or_handle: str, platform: str = "auto") -> str:
        """Canonicalize a URL or handle into a deterministic canonical URL/identifier."""
        raw = str(url_or_handle or "").strip()
        if not raw:
            raise ValueError("url_or_handle must be a non-empty string.")

        plat = (
            cls.infer_platform_from_url(raw)
            if not platform or str(platform).strip().lower() == "auto"
            else cls.normalize_platform(platform)
        )

        if raw.lower().startswith("spotify:"):
            parts = [p.strip() for p in raw.split(":") if p.strip()]
            if len(parts) >= 3:
                return f"spotify:{parts[1].lower()}:{parts[2]}"
            return raw

        if _looks_like_url(raw):
            parsed = _parse_url_like(raw)
            assert parsed is not None
            scheme = (parsed.scheme or "https").lower()
            netloc = (parsed.netloc or "").lower()
            path = re.sub(r"/{2,}", "/", parsed.path or "")
            if path != "/":
                path = path.rstrip("/")
            else:
                path = ""
            # Preserve meaningful query parameters (e.g. HackerNews user?id=..., YouTube watch?v=... / channel_id=...)
            kept_query = ""
            if parsed.query:
                raw_pairs = [
                    kv
                    for kv in parsed.query.split("&")
                    if kv and not kv.lower().startswith(("utm_", "fbclid=", "igshid=", "si="))
                ]
                kept_query = "&".join(raw_pairs)
            return urlunparse((scheme, netloc, path, "", kept_query, ""))

        # Handle-only input -> expand into canonical platform URL where well-defined
        token = raw.strip().strip("/")
        if plat == "reddit" and token.lower().startswith("u/"):
            token = token[2:]
        clean = token.lstrip("@").strip()
        if not clean:
            raise ValueError(f"Invalid handle '{url_or_handle}'.")

        if plat == "twitter":
            return f"https://x.com/{clean}"
        if plat == "instagram":
            return f"https://www.instagram.com/{clean}"
        if plat == "youtube":
            if re.match(r"^UC[A-Za-z0-9_-]{10,}$", token):
                return f"https://www.youtube.com/channel/{token}"
            return f"https://www.youtube.com/@{clean}"
        if plat == "spotify":
            return f"https://open.spotify.com/user/{clean}"
        if plat == "reddit":
            return f"https://www.reddit.com/user/{clean}"
        if plat == "linkedin":
            return f"https://www.linkedin.com/in/{clean}"
        if plat == "tiktok":
            return f"https://www.tiktok.com/@{clean}"
        if plat == "github":
            return f"https://github.com/{clean}"
        if plat == "gitlab":
            return f"https://gitlab.com/{clean}"
        if plat == "devto":
            return f"https://dev.to/{clean}"
        if plat == "hackernews":
            return f"https://news.ycombinator.com/user?id={clean}"
        if plat == "medium":
            return f"https://medium.com/@{clean}"
        if plat == "substack":
            return f"https://substack.com/@{clean}"

        return f"@{clean}"

    # ------------------------------------------------------------------
    # Internal Persistence Helpers (vault/linked_accounts.json)
    # ------------------------------------------------------------------

    def _safe_registry_path(self) -> Path:
        vault_root = Path(self.dirs.vault_dir).resolve()
        vault_root.mkdir(parents=True, exist_ok=True)
        reg_path = (vault_root / "linked_accounts.json").resolve()
        if not reg_path.is_relative_to(vault_root):
            raise ValueError(f"Unsafe registry path blocked for target '{self.target_name}'.")
        return reg_path

    @staticmethod
    def _atomic_write_json(target_path: Path, payload: Any) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(
            f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        serialized = json.dumps(payload, indent=2, ensure_ascii=False)
        try:
            tmp_path.write_text(serialized, encoding="utf-8")
            os.replace(tmp_path, target_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def _load_payload(self) -> Dict[str, Any]:
        reg_path = self._safe_registry_path()
        if reg_path.exists():
            try:
                loaded = json.loads(reg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("accounts"), list):
                    loaded.setdefault("schema_version", SCHEMA_VERSION)
                    loaded.setdefault("target_name", self.target_name)
                    return loaded
                if isinstance(loaded, list):
                    return {
                        "schema_version": SCHEMA_VERSION,
                        "target_name": self.target_name,
                        "accounts": [a for a in loaded if isinstance(a, dict)],
                    }
            except Exception as exc:
                logger.warning(f"Could not read linked_accounts.json, re-initializing: {exc}")

        return {
            "schema_version": SCHEMA_VERSION,
            "target_name": self.target_name,
            "accounts": [],
        }

    def _save_payload(self, payload: Dict[str, Any]) -> None:
        reg_path = self._safe_registry_path()
        payload["schema_version"] = SCHEMA_VERSION
        payload["target_name"] = self.target_name
        payload["updated_at"] = _utc_now_iso()
        self._atomic_write_json(reg_path, payload)

    # ------------------------------------------------------------------
    # URL / Handle Equivalence & Prefix Matching Helpers
    # ------------------------------------------------------------------

    @classmethod
    def _normalized_url_identity(cls, url_or_uri: str) -> Optional[Tuple[str, str, str]]:
        """
        Normalize a URL or Spotify URI into (comparable_host, comparable_path_lower, comparable_query)
        for equivalence checks (e.g. twitter.com <-> x.com, spotify:playlist:<id> <-> open.spotify.com/playlist/<id>).
        """
        raw = str(url_or_uri or "").strip()
        if not raw:
            return None
        if raw.lower().startswith("spotify:"):
            parts = [p.strip() for p in raw.split(":") if p.strip()]
            if len(parts) >= 3:
                return ("spotify.com", f"/{parts[1].lower()}/{parts[2].lower()}", "")
            return None
        if not _looks_like_url(raw):
            return None

        parsed = _parse_url_like(raw)
        if parsed is None or not parsed.hostname:
            return None

        host = _strip_common_subdomain(parsed.hostname)
        if host == "open.spotify.com":
            host = "spotify.com"

        path = re.sub(r"/{2,}", "/", parsed.path or "").rstrip("/").lower()
        # Normalize Spotify /embed/playlist/<id> -> /playlist/<id>
        if host == "spotify.com":
            segs = [s for s in path.split("/") if s and s != "embed" and not s.startswith("intl-")]
            path = "/" + "/".join(segs) if segs else ""
        # Normalize Reddit /u/<name> -> /user/<name>
        elif host == "reddit.com" and path.startswith("/u/"):
            path = "/user/" + path[3:]

        kept_query = ""
        if parsed.query:
            pairs = sorted(
                kv.lower()
                for kv in parsed.query.split("&")
                if kv and not kv.lower().startswith(("utm_", "fbclid=", "igshid=", "si="))
            )
            kept_query = "&".join(pairs)

        return (host, path, kept_query)

    @classmethod
    def _account_matches_identifier(cls, acc: Dict[str, Any], identifier: str) -> bool:
        q = str(identifier or "").strip()
        if not q:
            return False

        if str(acc.get("account_id") or "").lower() == q.lower():
            return True

        acc_url = str(acc.get("url") or "").strip()
        if acc_url and acc_url.lower() == q.lower():
            return True

        acc_plat = str(acc.get("platform") or "auto")
        if _looks_like_url(q) or q.lower().startswith("spotify:"):
            try:
                canon_q = cls.canonicalize_url(q, acc_plat)
                if acc_url.lower() == canon_q.lower():
                    return True
            except ValueError:
                pass

            id_acc = cls._normalized_url_identity(acc_url)
            id_q = cls._normalized_url_identity(q)
            if id_acc is not None and id_q is not None and id_acc == id_q:
                return True

        acc_handle = str(acc.get("handle") or "").strip()
        if acc_handle:
            if acc_handle.lower() == q.lower():
                return True
            if not _looks_like_url(q) and not q.lower().startswith(("acc_", "spotify:")):
                q_clean = q[2:] if q.lower().startswith("u/") else q
                if acc_handle.lstrip("@").lower() == q_clean.lstrip("@").lower():
                    return True

        return False

    @classmethod
    def _url_lives_under_account(cls, candidate_url: str, acc: Dict[str, Any]) -> bool:
        """
        Return True if `candidate_url` is equal to or strictly nested under `acc['url']`
        (e.g. blog article under blog domain, Substack post under author subdomain,
        Medium feed/article under /@user, tweet under /user/status/..., YouTube channel feed).
        """
        acc_url = str(acc.get("url") or "").strip()
        if not acc_url:
            return False

        id_acc = cls._normalized_url_identity(acc_url)
        id_cand = cls._normalized_url_identity(candidate_url)
        if id_acc is None or id_cand is None:
            return False

        if id_acc == id_cand:
            return True

        acc_host, acc_path, acc_query = id_acc
        cand_host, cand_path, cand_query = id_cand

        # Special case: YouTube Atom feed `youtube.com/feeds/videos.xml?channel_id=UC...`
        # matching a linked channel URL `youtube.com/channel/UC...`
        if (
            acc_host == "youtube.com"
            and cand_host == "youtube.com"
            and acc_path.startswith("/channel/")
            and cand_path == "/feeds/videos.xml"
        ):
            chan_id = acc_path.split("/channel/", 1)[1].split("/", 1)[0]
            q_params = parse_qs(cand_query)
            if chan_id and (q_params.get("channel_id") or [""])[0] == chan_id:
                return True

        # Special case: Medium RSS feed `medium.com/feed/@user` matching `medium.com/@user`
        if (
            acc_host == "medium.com"
            and cand_host == "medium.com"
            and acc_path.startswith("/@")
            and cand_path == f"/feed{acc_path}"
        ):
            return True

        if acc_host != cand_host:
            return False

        # If linked account relies on query string identity (e.g. HackerNews user?id=...), require query match
        if acc_query and acc_query != cand_query:
            return False

        # Root domain linked (acc_path == ""): allowed ONLY on personal/single-author domains/subdomains
        if not acc_path:
            if acc_host in _MULTI_TENANT_ROOT_HOSTS:
                return False
            return cand_path == "" or cand_path.startswith("/")

        # Path-scoped account (e.g. /@deniz, /user/deniz, /deniz_codes): require strict segment boundary
        return cand_path == acc_path or cand_path.startswith(f"{acc_path}/")

    # ------------------------------------------------------------------
    # Public Registry API
    # ------------------------------------------------------------------

    def link_account(
        self,
        url_or_handle: str,
        platform: str = "auto",
        *,
        authorship: str = "self",
        display_name: Optional[str] = None,
        verified_by: str = "user_explicit",
        notes: str = "",
    ) -> Dict[str, Any]:
        """
        Verify and upsert a target-linked external account into `vault/linked_accounts.json`.
        Enforces the Zero-Substitution identity gate whenever `display_name` is supplied.
        """
        raw_input = str(url_or_handle or "").strip()
        if not raw_input:
            raise ValueError("url_or_handle must be a non-empty URL or @handle.")

        raw_plat = str(platform or "").strip()
        if not raw_plat or raw_plat.lower() == "auto":
            resolved_platform = self.infer_platform_from_url(raw_input)
        else:
            resolved_platform = self.normalize_platform(raw_plat)

        norm_auth = normalize_authorship_mode(authorship)
        if norm_auth == "auto":
            norm_auth = "self"

        clean_display = str(display_name).strip() if display_name is not None else ""
        if clean_display:
            is_match, reason = is_strict_entity_match(self.target_name, clean_display)
            if not is_match and verified_by != "user_explicit_override":
                raise ValueError(
                    f"Zero-Substitution identity gate rejected display_name '{clean_display}' "
                    f"for target '{self.target_name}': {reason}"
                )

        canonical_url = self.canonicalize_url(raw_input, resolved_platform)
        handle = self.extract_handle(raw_input, resolved_platform)

        # Normalize identity seed so equivalent URLs/handles on the same platform share deterministic ID
        norm_id = self._normalized_url_identity(canonical_url)
        seed_basis = (
            f"{resolved_platform}:{norm_id[0]}{norm_id[1]}?{norm_id[2]}"
            if norm_id is not None
            else f"{resolved_platform}:{canonical_url.lower()}"
        )
        sha256_hex = hashlib.sha256(seed_basis.encode("utf-8")).hexdigest()
        account_id = f"acc_{resolved_platform}_{sha256_hex[:10]}"

        payload = self._load_payload()
        accounts: List[Dict[str, Any]] = payload.get("accounts", [])
        now_iso = _utc_now_iso()

        existing_idx: Optional[int] = None
        for idx, item in enumerate(accounts):
            if item.get("account_id") == account_id:
                existing_idx = idx
                break

        prev = accounts[existing_idx] if existing_idx is not None else None
        was_active = bool(prev and prev.get("status") == "active")

        record: Dict[str, Any] = {
            "account_id": account_id,
            "target_name": self.target_name,
            "platform": resolved_platform,
            "url": canonical_url,
            "handle": handle,
            "display_name": clean_display if display_name is not None else (str(prev.get("display_name") or "") if was_active and prev else ""),
            "authorship": norm_auth,
            "status": "active",
            "verified_by": str(verified_by or "user_explicit"),
            "linked_at": now_iso,
            "revoked_at": None,
            "last_synced_at": prev.get("last_synced_at") if was_active and prev else None,
            "ingested_items_count": int(prev.get("ingested_items_count") or 0) if was_active and prev else 0,
            "notes": str(notes or ""),
        }

        if existing_idx is not None:
            accounts[existing_idx] = record
        else:
            accounts.append(record)

        payload["accounts"] = accounts
        self._save_payload(payload)
        logger.info(f"Linked verified {resolved_platform} account '{canonical_url}' ({account_id}) for '{self.target_name}'")
        return dict(record)

    def promote_osint_candidate(self, platform: str, url: Optional[str] = None) -> Dict[str, Any]:
        """
        Promote a quarantined candidate from `osint_candidates.json` into a verified linked account,
        updating the candidate's `identity_status` to `'verified_linked'` on disk.
        """
        req_plat_raw = str(platform or "").strip()
        if not req_plat_raw:
            raise ValueError("platform is required to promote an OSINT candidate.")
        req_plat_norm = self.normalize_platform(req_plat_raw)
        req_url = str(url).strip() if url else None

        candidate_files: List[Path] = []
        for base in (getattr(self.dirs, "raw_data_dir", None), getattr(self.dirs, "vault_dir", None)):
            if base is not None:
                cand_path = Path(base) / "osint_candidates.json"
                if cand_path not in candidate_files:
                    candidate_files.append(cand_path)

        existing_files = [p for p in candidate_files if p.exists()]
        if not existing_files:
            raise ValueError(
                f"OSINT candidates file not found for target '{self.target_name}' "
                f"(checked: {', '.join(str(p) for p in candidate_files)})."
            )

        for cand_file in existing_files:
            loaded = json.loads(cand_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("candidates"), list):
                candidates = loaded["candidates"]
                is_dict_container = True
            elif isinstance(loaded, list):
                candidates = loaded
                is_dict_container = False
            else:
                continue

            matched_cand: Optional[Dict[str, Any]] = None
            for cand in candidates:
                if not isinstance(cand, dict):
                    continue
                cand_plat_raw = str(cand.get("platform") or "").strip()
                cand_plat_norm = self.normalize_platform(cand_plat_raw)
                plat_matches = (
                    cand_plat_raw.lower() == req_plat_raw.lower()
                    or (cand_plat_norm == req_plat_norm and req_plat_norm != "other_social")
                )
                if not plat_matches:
                    continue

                cand_url = str(cand.get("url") or "").strip()
                if req_url:
                    url_matches = cand_url.lower() == req_url.lower()
                    if not url_matches:
                        id_a = self._normalized_url_identity(cand_url)
                        id_b = self._normalized_url_identity(req_url)
                        url_matches = id_a is not None and id_b is not None and id_a == id_b
                    if not url_matches:
                        continue

                matched_cand = cand
                break

            if matched_cand is None:
                continue

            cand_url = str(matched_cand.get("url") or "").strip()
            cand_plat_raw = str(matched_cand.get("platform") or req_plat_raw).strip()
            queried_user = str(matched_cand.get("queried_username") or "").strip()
            url_or_handle = cand_url or (f"@{queried_user.lstrip('@')}" if queried_user else "")
            if not url_or_handle:
                raise ValueError(f"Matched OSINT candidate for '{platform}' has no URL or username.")

            explicit_display = str(matched_cand.get("display_name") or "").strip()
            meta = matched_cand.get("metadata") if isinstance(matched_cand.get("metadata"), dict) else {}
            meta_name = str(meta.get("name") or "").strip() if meta else ""

            effective_display: Optional[str] = None
            if explicit_display:
                effective_display = explicit_display
            elif meta_name and not meta_name.startswith("@"):
                if not queried_user or meta_name.lower() != queried_user.lstrip("@").lower():
                    effective_display = meta_name

            linked = self.link_account(
                url_or_handle,
                platform=cand_plat_raw,
                authorship="self",
                display_name=effective_display,
                verified_by="promoted_candidate",
            )

            matched_cand["identity_status"] = "verified_linked"
            matched_cand["linked_account_id"] = linked["account_id"]
            if is_dict_container:
                loaded["candidates"] = candidates
                self._atomic_write_json(cand_file, loaded)
            else:
                self._atomic_write_json(cand_file, candidates)

            return linked

        selector_desc = f"platform='{platform}'" + (f", url='{req_url}'" if req_url else "")
        raise ValueError(f"No matching OSINT candidate found for {selector_desc}.")

    def list_accounts(self, include_revoked: bool = False) -> List[Dict[str, Any]]:
        """List active (or all, when `include_revoked=True`) linked accounts."""
        if not self.registry_file.exists():
            return []
        accounts = self._load_payload().get("accounts", [])
        if include_revoked:
            return [dict(a) for a in accounts if isinstance(a, dict)]
        return [dict(a) for a in accounts if isinstance(a, dict) and a.get("status") == "active"]

    def get_account(self, account_id_or_url: str) -> Optional[Dict[str, Any]]:
        """Look up a linked account by `account_id`, canonical URL, or `@handle` (case-insensitive)."""
        if not self.registry_file.exists():
            return None
        accounts = [a for a in self._load_payload().get("accounts", []) if isinstance(a, dict)]
        # Prefer active accounts over revoked ones when matching by handle/URL
        ordered = [a for a in accounts if a.get("status") == "active"] + [
            a for a in accounts if a.get("status") != "active"
        ]
        for acc in ordered:
            if self._account_matches_identifier(acc, account_id_or_url):
                return dict(acc)
        return None

    def is_verified_target_account(
        self,
        url_or_handle: str,
        platform: Optional[str] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Return `(True, account)` iff an active linked account with `authorship == 'self'`
        matches `url_or_handle` (including nested blog post / channel / profile URLs).
        """
        raw = str(url_or_handle or "").strip()
        if not raw or not self.registry_file.exists():
            return False, None

        req_plat: Optional[str] = None
        if platform and str(platform).strip() and str(platform).strip().lower() != "auto":
            req_plat = self.normalize_platform(platform)

        is_url_query = _looks_like_url(raw) or raw.lower().startswith("spotify:")
        active_self_accounts = [
            a
            for a in self._load_payload().get("accounts", [])
            if isinstance(a, dict) and a.get("status") == "active" and a.get("authorship") == "self"
        ]

        for acc in active_self_accounts:
            acc_plat = str(acc.get("platform") or "")
            if req_plat is not None and acc_plat != req_plat:
                # Allow blog/rss/substack/medium cross-check strictly on URL prefix ownership
                if not (
                    is_url_query
                    and acc_plat in _BLOG_COMPATIBLE_PLATFORMS
                    and req_plat in _BLOG_COMPATIBLE_PLATFORMS
                ):
                    continue

            if self._account_matches_identifier(acc, raw):
                return True, dict(acc)

            if is_url_query and self._url_lives_under_account(raw, acc):
                return True, dict(acc)

        return False, None

    def mark_synced(
        self,
        account_id: str,
        synced_at: Optional[str] = None,
        items_ingested: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Record sync timestamp and increment `ingested_items_count` on a linked account."""
        if not self.registry_file.exists():
            return None
        payload = self._load_payload()
        accounts: List[Dict[str, Any]] = payload.get("accounts", [])
        target_ts = str(synced_at).strip() if synced_at else _utc_now_iso()
        delta = max(0, int(items_ingested or 0))

        for acc in accounts:
            if isinstance(acc, dict) and self._account_matches_identifier(acc, account_id):
                acc["last_synced_at"] = target_ts
                acc["ingested_items_count"] = int(acc.get("ingested_items_count") or 0) + delta
                payload["accounts"] = accounts
                self._save_payload(payload)
                return dict(acc)

        return None

    def unlink_account(self, account_id_or_url: str, reason: str = "user_revoked") -> Dict[str, Any]:
        """
        Mark a matching active account as `'revoked'`, record `revoked_at` and `revocation_reason`,
        persist atomically, and return the updated record.
        """
        if not str(account_id_or_url or "").strip():
            raise ValueError("account_id_or_url must be non-empty.")

        payload = self._load_payload()
        accounts: List[Dict[str, Any]] = payload.get("accounts", [])

        for acc in accounts:
            if (
                isinstance(acc, dict)
                and acc.get("status") == "active"
                and self._account_matches_identifier(acc, account_id_or_url)
            ):
                acc["status"] = "revoked"
                acc["revoked_at"] = _utc_now_iso()
                acc["revocation_reason"] = str(reason or "user_revoked")
                payload["accounts"] = accounts
                self._save_payload(payload)
                logger.info(
                    f"Revoked linked account '{acc.get('account_id')}' ({acc.get('url')}) "
                    f"for '{self.target_name}' (reason={acc['revocation_reason']})"
                )
                return dict(acc)

        raise ValueError(f"No active linked account found matching '{account_id_or_url}'.")
