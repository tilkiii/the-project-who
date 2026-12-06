"""
Cross-platform username search and profile reconnaissance.
Extracts public biographies and account references across online services.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from who import __version__
from who.config import settings
from who.utils.logger import get_logger
from who.utils.text_cleaner import sanitize_slug

logger = get_logger("who.harvest.social")

# Documented public JSON API endpoints only (v1.3.0: HTML profile scraping & spoofed UAs removed)
PROBE_CATALOG: Dict[str, Dict[str, Any]] = {
    "GitHub": {
        "url": "https://api.github.com/users/{username}",
        "web_url": "https://github.com/{username}",
        "check_type": "json_api",
        "category": "Code & Development",
        "icon": "🐙",
    },
    "HackerNews": {
        "url": "https://hacker-news.firebaseio.com/v0/user/{username}.json",
        "web_url": "https://news.ycombinator.com/user?id={username}",
        "check_type": "json_api",
        "category": "Tech Community",
        "icon": "🔶",
    },
    "Dev.to": {
        "url": "https://dev.to/api/users/by_username?url={username}",
        "web_url": "https://dev.to/{username}",
        "check_type": "json_api",
        "category": "Developer Blog",
        "icon": "👩‍💻",
    },
    "GitLab": {
        "url": "https://gitlab.com/api/v4/users?username={username}",
        "web_url": "https://gitlab.com/{username}",
        "check_type": "json_api",
        "category": "Code & Development",
        "icon": "🦊",
    },
    "Gravatar": {
        "url": "https://en.gravatar.com/{username}.json",
        "web_url": "https://en.gravatar.com/{username}",
        "check_type": "json_api",
        "category": "Identity Profile",
        "icon": "👤",
    },
}


class SocialOSINTHunter:
    """Discovers and parses multi-platform digital footprints by username across public endpoints."""

    def __init__(self, target_name: str, target_dirs: Optional[Any] = None):
        self.target_name = target_name
        self.dirs = target_dirs or settings.get_target_dirs(target_name)
        self.discovered_profiles: List[Dict[str, Any]] = []

    def probe_single_platform(self, platform: str, spec: Dict[str, Any], username: str) -> Optional[Dict[str, Any]]:
        """Probe a documented public JSON API endpoint for username candidate discovery (never scrapes HTML)."""
        if spec.get("check_type") != "json_api":
            logger.debug(f"Skipping non-API probe for {platform}: policy restricts hunt to documented json_api endpoints.")
            return None

        url = spec["url"].format(username=username)
        category = spec["category"]
        icon = spec.get("icon", "🌐")
        headers = {
            "User-Agent": f"who-OSINT-Engine/{__version__} (+https://github.com/tilkiii/the-project-who)",
            "Accept": "application/json",
        }

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=6) as response:
                status = response.getcode()
                if status != 200:
                    return None
                raw_data = response.read().decode("utf-8", errors="replace")
                parsed_json = json.loads(raw_data)
                if parsed_json is None:
                    return None

                meta: Dict[str, Any] = {}
                bio_snippet = ""

                if isinstance(parsed_json, list):
                    if len(parsed_json) == 0:
                        return None
                    if platform == "GitLab" and isinstance(parsed_json[0], dict):
                        gl = parsed_json[0]
                        meta = {
                            "id": gl.get("id"),
                            "name": gl.get("name"),
                            "username": gl.get("username"),
                        }
                        bio_snippet = str(gl.get("name") or "")
                elif isinstance(parsed_json, dict):
                    if parsed_json.get("message") == "Not Found":
                        return None
                    if platform == "GitHub":
                        bio_snippet = parsed_json.get("bio") or ""
                        meta = {
                            "id": parsed_json.get("id"),
                            "name": parsed_json.get("name"),
                            "location": parsed_json.get("location"),
                            "company": parsed_json.get("company"),
                            "public_repos": parsed_json.get("public_repos"),
                            "followers": parsed_json.get("followers"),
                            "created_at": parsed_json.get("created_at"),
                        }
                    elif platform == "HackerNews":
                        bio_snippet = parsed_json.get("about") or ""
                        meta = {
                            "id": parsed_json.get("id"),
                            "karma": parsed_json.get("karma"),
                            "created": parsed_json.get("created"),
                        }
                    elif platform == "Dev.to":
                        if not parsed_json.get("id") and not parsed_json.get("username"):
                            return None
                        bio_snippet = parsed_json.get("summary") or ""
                        meta = {
                            "id": parsed_json.get("id"),
                            "name": parsed_json.get("name"),
                            "website": parsed_json.get("website_url"),
                        }
                    elif platform == "Gravatar":
                        entries = parsed_json.get("entry") or []
                        if not entries:
                            return None
                        first = entries[0] if isinstance(entries[0], dict) else {}
                        bio_snippet = str(first.get("aboutMe") or first.get("displayName") or "")
                        meta = {
                            "id": first.get("id"),
                            "preferred_username": first.get("preferredUsername"),
                        }

                display_url = spec.get("web_url", url).format(username=username)
                return {
                    "platform": platform,
                    "url": display_url,
                    "category": category,
                    "icon": icon,
                    "exists": True,
                    "identity_status": "candidate",
                    "evidence_grade": "username_match_only",
                    "acquisition_method": "public_json_api",
                    "metadata": meta,
                    "bio_snippet": bio_snippet,
                }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            logger.debug(f"Platform {platform} probe failed for {username}: {e}")
        except Exception as e:
            logger.debug(f"Unexpected error probing {platform}: {e}")

        return None

    def hunt_username(self, username: str, max_workers: int = 8) -> List[Dict[str, Any]]:
        """Hunt a username across documented public APIs and store candidates outside primary speech corpus."""
        clean_user = username.strip().lstrip("@")
        logger.info(f"Initiating multi-platform OSINT candidate discovery for: '{clean_user}'")

        results: List[Dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_platform = {
                executor.submit(self.probe_single_platform, p, spec, clean_user): p
                for p, spec in PROBE_CATALOG.items()
            }

            for future in as_completed(future_to_platform):
                res = future.result()
                if res and res.get("exists"):
                    results.append(res)

        self.discovered_profiles = sorted(results, key=lambda x: x["platform"])
        logger.info(f"Discovered {len(self.discovered_profiles)} candidate profile(s) for '{clean_user}'.")

        if self.discovered_profiles:
            self._save_candidates(clean_user, self.discovered_profiles)

        return self.discovered_profiles

    def _save_candidates(self, username: str, profiles: List[Dict[str, Any]]) -> Path:
        """
        Persist unverified username-match candidates strictly inside vault/osint_candidates.json.
        Never writes to raw_data/ and never marks unverified candidates as TARGET_PRIMARY.
        """
        vault_root = Path(self.dirs.vault_dir).resolve()
        vault_root.mkdir(parents=True, exist_ok=True)
        cand_file = (vault_root / "osint_candidates.json").resolve()
        if not cand_file.is_relative_to(vault_root):
            raise ValueError(f"Unsafe candidates output path blocked for target '{self.target_name}'")

        payload: Dict[str, Any] = {
            "target": self.target_name,
            "candidates": [],
        }
        if cand_file.exists():
            try:
                loaded = json.loads(cand_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("candidates"), list):
                    payload = loaded
            except Exception:
                pass

        by_key = {
            (str(c.get("platform", "")), str(c.get("queried_username", ""))): c
            for c in payload.get("candidates", [])
            if isinstance(c, dict)
        }
        now_iso = datetime.now(timezone.utc).isoformat()
        for p in profiles:
            key = (str(p.get("platform", "")), str(username))
            by_key[key] = {
                "platform": p.get("platform"),
                "queried_username": username,
                "url": p.get("url"),
                "category": p.get("category"),
                "icon": p.get("icon"),
                "identity_status": p.get("identity_status", "candidate"),
                "evidence_grade": p.get("evidence_grade", "username_match_only"),
                "acquisition_method": p.get("acquisition_method", "public_json_api"),
                "bio_snippet": p.get("bio_snippet", ""),
                "metadata": p.get("metadata") or {},
                "discovered_at": now_iso,
            }

        payload["target"] = self.target_name
        payload["candidates"] = sorted(
            by_key.values(),
            key=lambda item: (str(item.get("queried_username", "")), str(item.get("platform", ""))),
        )
        cand_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Saved quarantined OSINT candidate(s) to: {cand_file}")
        return cand_file

    def _ingest_discovered_dossier(self, username: str, profiles: List[Dict[str, Any]]) -> Path:
        """Legacy compatibility alias that redirects candidates to vault/osint_candidates.json (zero raw_data write)."""
        safe_user = sanitize_slug(username) or "unknown"
        _ = safe_user
        return self._save_candidates(username, profiles)
