"""
Manual social context & cultural signal ingestor for who?? v1.1.0.
Handles user-supplied social exports (Instagram/X text, JSON, screenshots) and
Spotify playlists (Exportify CSV, text tracklists, public playlist embed URLs)
without brittle scraping and without polluting the speech corpus with song titles.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import httpx

from who.config import call_llm_vision
from who.harvest.ocr_processor import OCRProcessor
from who.utils.local_files import raw_file_for, read_local_text, source_origin
from who.utils.logger import get_logger
from who.utils.text_cleaner import clean_text, redact_pii, sanitize_slug

logger = get_logger("who.harvest.social_context")

CULTURAL_EPISTEMIC_DISCLAIMER = (
    "Cultural preferences (music playlists, genres, and visual showcase themes) show only small reported "
    "correlations with personality dimensions (e.g., Rentfrow & Gosling, 2003, for music preferences). "
    "Use strictly as supporting cultural context and Public Persona framing — never as diagnostic proof."
)

_THEME_STOPWORDS = {
    "the", "and", "for", "with", "playlist", "mix", "songs", "music", "vibes",
    "best", "top", "hits", "favorites", "spotify", "bir", "icin", "ile", "veya",
}

_VISION_SHOWCASE_PROMPT = (
    "You are analyzing a user-supplied screenshot of a person's social media profile or post.\n"
    "STRICT SCIENTIFIC RULES:\n"
    "- Report ONLY directly observable visual themes, settings, hobbies, presentation style, and visible text.\n"
    "- NEVER make clinical claims, psychological diagnoses, or invent hidden motives or numeric trait scores.\n"
    "- Return ONLY valid JSON matching this exact schema:\n"
    "{\n"
    '  "platform": "instagram|twitter|spotify|linkedin|other",\n'
    '  "observed_themes": ["string (2-6 concrete observable topics/settings, e.g. travel, coffee, books, architecture)"],\n'
    '  "presentation_style": "concise factual description of public presentation style",\n'
    '  "extracted_bio_or_captions": ["exact visible bio or post caption text lines, empty list if none readable"],\n'
    '  "observable_summary": "1-2 factual sentences summarizing strictly what is visible on screen"\n'
    "}"
)


def load_cultural_signals(vault_dir: Optional[Path]) -> Dict[str, Any]:
    """Load vault/cultural_signals.json safely if it exists."""
    if not vault_dir:
        return {}
    sig_file = Path(vault_dir) / "cultural_signals.json"
    if not sig_file.exists():
        return {}
    try:
        data = json.loads(sig_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.debug(f"Could not read cultural_signals.json: {exc}")
        return {}


class SocialContextIngestor:
    """
    Ingests manual social artifacts into two isolated destinations:
    - Spotify playlists & Vision showcase themes -> vault/cultural_signals.json
    - Public posts, bios, captions -> raw_data/social_*.md (visibility: public_persona)
    """

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.cultural_file = Path(target_dirs.vault_dir) / "cultural_signals.json"

    # ------------------------------------------------------------------
    # Platform & File Classification Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_platform(path_or_name: Path | str, explicit: Optional[str] = None) -> str:
        if explicit and explicit.strip():
            return explicit.strip().lower()
        name_low = str(path_or_name).lower()
        if any(k in name_low for k in ("instagram", "insta", "ig_", "_ig", "/ig/", "\\ig\\")):
            return "instagram"
        if any(k in name_low for k in ("twitter", "tweet", "x_posts", "x_bio", "/x/", "\\x\\")):
            return "twitter"
        if "linkedin" in name_low:
            return "linkedin"
        if "threads" in name_low:
            return "threads"
        if "spotify" in name_low:
            return "spotify"
        return "social_public"

    @staticmethod
    def _extract_spotify_playlist_id(url: str) -> Optional[str]:
        raw = (url or "").strip()
        m_uri = re.match(r"^spotify:playlist:([A-Za-z0-9]+)$", raw)
        if m_uri:
            return m_uri.group(1)
        m_url = re.search(r"open\.spotify\.com/(?:embed/|intl-[^/]+/)?playlist/([A-Za-z0-9]+)", raw)
        return m_url.group(1) if m_url else None

    @staticmethod
    def _parse_artist_track_line(line: str) -> Optional[Dict[str, str]]:
        cleaned = re.sub(r"^\s*\d+[.)]\s*", "", line.strip())
        if not cleaned or cleaned.startswith("#"):
            return None
        for sep in (" - ", " — ", " – "):
            if sep in cleaned:
                artist_part, title_part = cleaned.split(sep, 1)
                artist = artist_part.strip()
                title = title_part.strip()
                if artist and title:
                    return {"artist": artist, "title": title, "genre": ""}
        return None

    @staticmethod
    def _looks_like_spotify_json(data: Any) -> bool:
        if isinstance(data, dict):
            if any(k in data for k in ("trackList", "playlist_name")):
                return True
            cand = data.get("tracks") or data.get("items")
            if isinstance(cand, list) and cand:
                data = cand
            elif isinstance(cand, dict) and isinstance(cand.get("items"), list):
                data = cand["items"]
            else:
                return False
        if isinstance(data, list) and data and isinstance(data[0], dict):
            first = data[0]
            if isinstance(first.get("track"), dict):
                return True
            has_artist = any(k in first for k in ("artist", "artists", "artistName", "artist_name", "Artist Name(s)", "subtitle"))
            has_track = any(k in first for k in ("title", "track", "trackName", "track_name", "Track Name", "name"))
            return has_artist and has_track
        return False

    # ------------------------------------------------------------------
    # Cultural Signals Persistence (vault/cultural_signals.json)
    # ------------------------------------------------------------------

    def _load_or_init_signals(self) -> Dict[str, Any]:
        existing = load_cultural_signals(self.dirs.vault_dir)
        if existing:
            existing.setdefault("playlists", [])
            existing.setdefault("visual_showcase_observations", [])
            return existing
        return {
            "target_name": self.target_name,
            "epistemic_framing": "SUPPORTING_CULTURAL_CONTEXT_ONLY",
            "scientific_disclaimer": CULTURAL_EPISTEMIC_DISCLAIMER,
            "total_tracks_analyzed": 0,
            "top_artists": [],
            "top_genres": [],
            "cultural_themes": [],
            "playlists": [],
            "visual_showcase_observations": [],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _recompute_aggregates_and_save(self, payload: Dict[str, Any]) -> None:
        artist_counts: Counter[str] = Counter()
        genre_counts: Counter[str] = Counter()
        theme_counts: Counter[str] = Counter()
        total_tracks = 0

        for pl in payload.get("playlists", []):
            tracks = pl.get("tracks", [])
            total_tracks += int(pl.get("track_count", len(tracks)))
            pl_art_counts = pl.get("artist_counts")
            pl_gen_counts = pl.get("genre_counts")
            if isinstance(pl_art_counts, dict) or isinstance(pl_gen_counts, dict):
                if isinstance(pl_art_counts, dict):
                    for art_name, cnt in pl_art_counts.items():
                        art_clean = str(art_name).strip()
                        if art_clean:
                            artist_counts[art_clean] += int(cnt)
                if isinstance(pl_gen_counts, dict):
                    for gen_name, cnt in pl_gen_counts.items():
                        gen_clean = str(gen_name).strip().lower()
                        if gen_clean:
                            genre_counts[gen_clean] += int(cnt)
            else:
                for tr in tracks:
                    for art in re.split(r"\s*[,;&]\s*", str(tr.get("artist", ""))):
                        art_clean = art.strip()
                        if art_clean:
                            artist_counts[art_clean] += 1
                    for gen in re.split(r"\s*[,;]\s*", str(tr.get("genre", ""))):
                        gen_clean = gen.strip().lower()
                        if gen_clean:
                            genre_counts[gen_clean] += 1
            for kw in pl.get("theme_keywords", []):
                kw_clean = str(kw).strip().lower()
                if kw_clean:
                    theme_counts[kw_clean] += 1

        for obs in payload.get("visual_showcase_observations", []):
            for th in obs.get("observed_themes", []):
                th_clean = str(th).strip().lower()
                if th_clean:
                    theme_counts[th_clean] += 2

        payload["total_tracks_analyzed"] = total_tracks
        payload["top_artists"] = [
            {"name": name, "mentions": cnt} for name, cnt in artist_counts.most_common(12)
        ]
        payload["top_genres"] = [
            {"name": name, "mentions": cnt} for name, cnt in genre_counts.most_common(10)
        ]
        payload["cultural_themes"] = [theme for theme, _ in theme_counts.most_common(12)]
        payload["epistemic_framing"] = "SUPPORTING_CULTURAL_CONTEXT_ONLY"
        payload["scientific_disclaimer"] = CULTURAL_EPISTEMIC_DISCLAIMER
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()

        self.cultural_file.parent.mkdir(parents=True, exist_ok=True)
        self.cultural_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _upsert_playlist_record(
        self,
        title: str,
        source: str,
        source_type: str,
        tracks: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        clean_title = clean_text(title) or Path(source).stem
        theme_kws = [
            w for w in re.findall(r"\b[^\W\d_]{3,}\b", clean_title.replace("İ", "i").lower(), re.UNICODE)
            if w not in _THEME_STOPWORDS
        ][:8]

        full_artist_counts: Counter[str] = Counter()
        full_genre_counts: Counter[str] = Counter()
        for tr in tracks:
            for art in re.split(r"\s*[,;&]\s*", str(tr.get("artist", ""))):
                art_clean = art.strip()
                if art_clean:
                    full_artist_counts[art_clean] += 1
            for gen in re.split(r"\s*[,;]\s*", str(tr.get("genre", ""))):
                gen_clean = gen.strip().lower()
                if gen_clean:
                    full_genre_counts[gen_clean] += 1

        stored_tracks = tracks[:100]
        record = {
            "title": clean_title,
            "source": str(source),
            "source_type": source_type,
            "track_count": len(tracks),
            "stored_tracks_count": len(stored_tracks),
            "theme_keywords": theme_kws,
            "artist_counts": dict(full_artist_counts),
            "genre_counts": dict(full_genre_counts),
            "tracks": stored_tracks,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }

        payload = self._load_or_init_signals()
        playlists = [p for p in payload.get("playlists", []) if p.get("source") != record["source"]]
        playlists.append(record)
        payload["playlists"] = playlists
        self._recompute_aggregates_and_save(payload)

        logger.info(f"Stored Spotify cultural signal '{clean_title}' ({len(tracks)} tracks) into {self.cultural_file}")
        return {
            "status": "OK",
            "title": clean_title,
            "source": str(source),
            "source_type": source_type,
            "track_count": len(tracks),
        }

    # ------------------------------------------------------------------
    # 1. Spotify Playlist URL & Manual File Ingestion
    # ------------------------------------------------------------------

    @staticmethod
    def _find_spotify_embed_entity(obj: Any) -> Dict[str, Any]:
        """Recursively search Next.js __NEXT_DATA__ payload for Spotify playlist entity + trackList."""
        if isinstance(obj, dict):
            if isinstance(obj.get("trackList"), list) and ("name" in obj or "title" in obj):
                return obj
            for val in obj.values():
                found = SocialContextIngestor._find_spotify_embed_entity(val)
                if found:
                    return found
        elif isinstance(obj, list):
            for item in obj:
                found = SocialContextIngestor._find_spotify_embed_entity(item)
                if found:
                    return found
        return {}

    def ingest_spotify_url(self, url: str) -> Dict[str, Any]:
        """Fetch public Spotify playlist metadata/tracklist via Spotify embed/oEmbed JSON without login scraping."""
        playlist_id = self._extract_spotify_playlist_id(url)
        if not playlist_id:
            return {
                "status": "FAILED",
                "source": url,
                "source_type": "spotify_playlist_url",
                "reason": "Invalid Spotify playlist URL (expected open.spotify.com/playlist/<id>).",
            }

        embed_url = f"https://open.spotify.com/embed/playlist/{playlist_id}"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        playlist_title = ""
        tracks: List[Dict[str, str]] = []

        try:
            with httpx.Client(timeout=10.0, follow_redirects=True, headers=headers) as client:
                resp = client.get(embed_url)
                if resp.status_code == 200:
                    m_next = re.search(
                        r'<script[^>]*id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>',
                        resp.text,
                        re.DOTALL | re.IGNORECASE,
                    )
                    if m_next:
                        next_data = json.loads(m_next.group(1))
                        entity = self._find_spotify_embed_entity(next_data)
                        playlist_title = str(entity.get("name") or entity.get("title") or "").strip()
                        for tr in entity.get("trackList", []):
                            if not isinstance(tr, dict):
                                continue
                            track_name = str(tr.get("title") or "").strip()
                            artist_name = str(tr.get("subtitle") or "").replace("\xa0", " ").strip()
                            if track_name or artist_name:
                                tracks.append({"artist": artist_name, "title": track_name, "genre": ""})

                if not playlist_title:
                    oembed_url = f"https://open.spotify.com/oembed?url={quote_plus(f'https://open.spotify.com/playlist/{playlist_id}')}"
                    oe_resp = client.get(oembed_url)
                    if oe_resp.status_code == 200:
                        playlist_title = str(oe_resp.json().get("title") or "").strip()
        except Exception as exc:
            logger.warning(f"Spotify public embed lookup failed for {url}: {exc}")
            return {
                "status": "FAILED",
                "source": url,
                "source_type": "spotify_playlist_url",
                "reason": str(exc),
            }

        if not playlist_title and not tracks:
            return {
                "status": "FAILED",
                "source": url,
                "source_type": "spotify_playlist_url",
                "reason": "Playlist is private, removed, or yielded no public track metadata.",
            }

        return self._upsert_playlist_record(
            title=playlist_title or f"Spotify Playlist {playlist_id}",
            source=url,
            source_type="spotify_playlist_url",
            tracks=tracks,
        )

    def ingest_spotify_file(
        self,
        file_path: Path | str,
        source_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest Exportify CSV, Spotify JSON tracklist, or 'Artist - Track' text file into cultural_signals.json."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Spotify file not found: {path}")

        effective_source = str(source_key or path.name)
        suffix = path.suffix.lower()
        tracks: List[Dict[str, str]] = []
        playlist_title = path.stem.replace("_", " ").strip()

        if suffix == ".csv":
            raw_csv = read_local_text(path)[0]
            reader = csv.DictReader(io.StringIO(raw_csv))
            for row in reader:
                norm = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k is not None and v is not None}
                title = (
                    norm.get("track name")
                    or norm.get("track")
                    or norm.get("title")
                    or norm.get("name")
                    or norm.get("song")
                    or ""
                )
                artist = (
                    norm.get("artist name(s)")
                    or norm.get("artist name")
                    or norm.get("artists")
                    or norm.get("artist")
                    or ""
                )
                genre = (
                    norm.get("genres")
                    or norm.get("artist genres")
                    or norm.get("genre")
                    or ""
                )
                if title or artist:
                    tracks.append({"artist": artist, "title": title, "genre": genre})
        elif suffix == ".json":
            data = json.loads(read_local_text(path)[0])
            raw_items: List[Any] = []
            if isinstance(data, dict):
                playlist_title = str(data.get("name") or data.get("playlist_name") or playlist_title)
                cand = data.get("trackList") or data.get("tracks") or data.get("items") or []
                if isinstance(cand, dict):
                    cand = cand.get("items", [])
                if isinstance(cand, list):
                    raw_items = cand
            elif isinstance(data, list):
                raw_items = data

            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                inner = item.get("track") if isinstance(item.get("track"), dict) else item
                raw_track_field = inner.get("track") if isinstance(inner.get("track"), str) else ""
                title = str(
                    inner.get("title")
                    or inner.get("trackName")
                    or inner.get("track_name")
                    or inner.get("Track Name")
                    or raw_track_field
                    or inner.get("name")
                    or ""
                ).strip()
                art_val = (
                    inner.get("artist")
                    or inner.get("artistName")
                    or inner.get("artist_name")
                    or inner.get("Artist Name(s)")
                    or inner.get("subtitle")
                    or inner.get("artists")
                )
                if isinstance(art_val, list):
                    artist = ", ".join(
                        str(a.get("name", a) if isinstance(a, dict) else a).strip()
                        for a in art_val
                        if a
                    )
                else:
                    artist = str(art_val or "").strip()
                gen_val = inner.get("genres") or inner.get("genre") or ""
                if isinstance(gen_val, list):
                    genre = ", ".join(str(g).strip() for g in gen_val if g)
                else:
                    genre = str(gen_val).strip()
                if title or artist:
                    tracks.append({"artist": artist, "title": title, "genre": genre})
        else:
            raw_txt = read_local_text(path)[0]
            for raw_line in raw_txt.splitlines():
                stripped = raw_line.strip()
                if stripped.lower().startswith(("# playlist:", "playlist:")):
                    playlist_title = stripped.split(":", 1)[1].strip() or playlist_title
                    continue
                parsed = self._parse_artist_track_line(stripped)
                if parsed:
                    tracks.append(parsed)

        if not tracks:
            return {
                "status": "EXTRACTION_FAILED",
                "source": effective_source,
                "source_type": "spotify_playlist_file",
                "reason": "No tracks detected in Spotify export file.",
            }

        return self._upsert_playlist_record(
            title=playlist_title,
            source=effective_source,
            source_type="spotify_playlist_file",
            tracks=tracks,
        )

    # ------------------------------------------------------------------
    # 2. Manual Public Social Text Ingestion (visibility: public_persona)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_item_author(obj: Dict[str, Any]) -> str:
        for key in ("author", "username", "user", "sender", "from", "handle", "screen_name"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                for sub_key in ("name", "username", "handle", "screen_name"):
                    sub_val = val.get(sub_key)
                    if isinstance(sub_val, str) and sub_val.strip():
                        return sub_val.strip()
        return ""

    @staticmethod
    def _author_matches_target(author: str, target_name: Optional[str]) -> bool:
        if not target_name or not target_name.strip():
            return True
        norm_a = unicodedata.normalize("NFC", author.lstrip("@")).replace("İ", "i").lower().strip()
        norm_a = re.sub(r"\s+", " ", norm_a)
        norm_t = unicodedata.normalize("NFC", target_name.lstrip("@")).replace("İ", "i").lower().strip()
        norm_t = re.sub(r"\s+", " ", norm_t)
        if not norm_a:
            return True
        allowed = {norm_t, norm_t.replace(" ", "_"), norm_t.replace(" ", "")}
        if norm_t.isascii():
            allowed.add(sanitize_slug(target_name))
        return norm_a in allowed

    @staticmethod
    def _extract_json_social_posts(data: Any, target_name: Optional[str] = None) -> List[str]:
        posts: List[str] = []
        if isinstance(data, dict):
            if data.get("is_retweet") is True or "retweeted_status" in data or "reblog" in data:
                return posts
            author = SocialContextIngestor._extract_item_author(data)
            if author and target_name and not SocialContextIngestor._author_matches_target(author, target_name):
                return posts
            bio = data.get("bio") or data.get("description")
            if isinstance(bio, str) and bio.strip():
                posts.append(f"Bio: {bio.strip()}")
            for key in ("posts", "tweets", "captions", "items", "entries", "data"):
                val = data.get(key)
                if isinstance(val, list):
                    posts.extend(SocialContextIngestor._extract_json_social_posts(val, target_name=target_name))
            for key in ("full_text", "text", "caption", "content", "body"):
                val = data.get(key)
                if isinstance(val, str) and val.strip() and not val.strip().startswith("RT @"):
                    posts.append(val.strip())
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, str) and item.strip() and not item.strip().startswith("RT @"):
                    posts.append(item.strip())
                elif isinstance(item, dict):
                    posts.extend(SocialContextIngestor._extract_json_social_posts(item, target_name=target_name))
        return posts

    def ingest_social_text_file(
        self,
        file_path: Path | str,
        platform: Optional[str] = None,
        source_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest user-supplied Twitter/X or Instagram posts/bio text into raw_data with public_persona visibility."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Social text file not found: {path}")

        effective_key = str(source_key or path.name)
        plat = self._infer_platform(effective_key, platform)
        if path.suffix.lower() == ".json":
            try:
                parsed = json.loads(read_local_text(path)[0])
                extracted = self._extract_json_social_posts(parsed, target_name=self.target_name)
                raw_content = "\n\n".join(extracted)
            except Exception as exc:
                logger.warning(f"Failed parsing JSON social export {path.name}: {exc}")
                raw_content = ""
        else:
            raw_content = read_local_text(path)[0]

        cleaned = redact_pii(clean_text(raw_content))
        if not cleaned:
            return {
                "status": "EXTRACTION_FAILED",
                "file_name": effective_key,
                "platform": plat,
                "source_type": "social_public_text",
                "visibility": "public_persona",
                "content": "",
            }

        self.dirs.raw_data_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.md5(effective_key.encode("utf-8")).hexdigest()[:10]
        safe_stem = sanitize_slug(path.stem)[:40] or "post"
        out_path = raw_file_for(
            Path(self.dirs.raw_data_dir), f"social_{h}_{safe_stem}.md", source_origin(path), cleaned
        )
        out_path.write_text(
            (
                f"---\n"
                f"file_name: {effective_key}\n"
                f"source_origin: {source_origin(path)}\n"
                f"platform: {plat}\n"
                f"source_type: social_public_text\n"
                f"visibility: public_persona\n"
                f"---\n\n"
                f"{cleaned}\n"
            ),
            encoding="utf-8",
        )
        logger.info(f"Ingested public_persona social text from '{effective_key}' -> {out_path.name}")
        return {
            "status": "OK",
            "file_name": effective_key,
            "platform": plat,
            "source_type": "social_public_text",
            "visibility": "public_persona",
            "output_file": out_path.name,
            "content": cleaned,
        }

    # ------------------------------------------------------------------
    # 3. Visual Social Screenshots (Vision LLM + Honest Offline Fallback)
    # ------------------------------------------------------------------

    def ingest_social_screenshot(
        self,
        image_path: Path | str,
        platform: Optional[str] = None,
        source_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze social screenshot via Vision LLM (observable themes/captions only) with OCR-only fallback."""
        path = Path(image_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Social screenshot not found: {path}")

        effective_key = str(source_key or path.name)
        inferred_platform = self._infer_platform(effective_key, platform)
        raw_vision = call_llm_vision(
            prompt=f"Analyze this social media screenshot (hint: {inferred_platform}) and return the strict JSON summary.",
            image_path=path,
            system_prompt=_VISION_SHOWCASE_PROMPT,
            temperature=0.1,
        )

        if raw_vision:
            json_match = re.search(r"\{.*\}", raw_vision, re.DOTALL)
            if json_match:
                try:
                    parsed = json.loads(json_match.group(0))
                    obs_themes = [
                        redact_pii(clean_text(str(t)))
                        for t in parsed.get("observed_themes", [])
                        if str(t).strip()
                    ]
                    obs_themes = [t for t in obs_themes if t][:8]
                    style = redact_pii(clean_text(str(parsed.get("presentation_style") or "")))
                    captions = [
                        redact_pii(clean_text(str(c)))
                        for c in parsed.get("extracted_bio_or_captions", [])
                        if str(c).strip()
                    ]
                    captions = [c for c in captions if c]
                    summary = redact_pii(clean_text(str(parsed.get("observable_summary") or "")))
                    if not any((obs_themes, style, captions, summary)):
                        raise ValueError("Vision LLM returned empty observation JSON.")

                    detected_plat = str(parsed.get("platform") or inferred_platform).strip().lower()

                    obs_record = {
                        "file_name": effective_key,
                        "platform": detected_plat,
                        "observed_themes": obs_themes,
                        "presentation_style": style,
                        "extracted_bio_or_captions": captions,
                        "observable_summary": summary,
                        "analyzed_at": datetime.now(timezone.utc).isoformat(),
                    }
                    payload = self._load_or_init_signals()
                    existing_obs = [
                        o for o in payload.get("visual_showcase_observations", [])
                        if o.get("file_name") != effective_key
                    ]
                    existing_obs.append(obs_record)
                    payload["visual_showcase_observations"] = existing_obs
                    self._recompute_aggregates_and_save(payload)

                    captions_joined = "\n\n".join(captions).strip()
                    if len(captions_joined) >= 20:
                        self.dirs.raw_data_dir.mkdir(parents=True, exist_ok=True)
                        h = hashlib.md5(effective_key.encode("utf-8")).hexdigest()[:10]
                        safe_stem = sanitize_slug(path.stem)[:35] or "visual"
                        vis_md = Path(self.dirs.raw_data_dir) / f"social_visual_{h}_{safe_stem}.md"
                        vis_md.write_text(
                            (
                                f"---\n"
                                f"who_provenance: trusted_v1\n"
                                f"file_name: {effective_key}\n"
                                f"platform: {detected_plat}\n"
                                f"source_type: social_visual_caption\n"
                                f"authorship_mode: unknown\n"
                                f"speaker: ATTRIBUTION_UNKNOWN\n"
                                f"visibility: public_persona\n"
                                f"---\n\n"
                                f"{captions_joined}\n"
                            ),
                            encoding="utf-8",
                        )

                    return {
                        "status": "OK",
                        "mode": "vision",
                        "file_name": effective_key,
                        "platform": detected_plat,
                        "observed_themes": obs_themes,
                        "captions_count": len(captions),
                    }
                except Exception as exc:
                    logger.warning(f"Failed parsing Vision JSON for {effective_key}: {exc}")

        # Fallback: local OCR only if OCR backend exists (zero placeholder fabrication)
        try:
            ocr_res = OCRProcessor(output_dir=None).extract_text_from_image(path)
            ocr_text = redact_pii(clean_text(ocr_res.get("content", "")))
            if ocr_res.get("ocr_available") and ocr_text:
                self.dirs.raw_data_dir.mkdir(parents=True, exist_ok=True)
                h = hashlib.md5(effective_key.encode("utf-8")).hexdigest()[:10]
                safe_stem = sanitize_slug(path.stem)[:35] or "visual"
                vis_md = Path(self.dirs.raw_data_dir) / f"social_visual_{h}_{safe_stem}.md"
                vis_md.write_text(
                    (
                        f"---\n"
                        f"who_provenance: trusted_v1\n"
                        f"file_name: {effective_key}\n"
                        f"platform: {inferred_platform}\n"
                        f"source_type: social_visual_caption\n"
                        f"authorship_mode: unknown\n"
                        f"speaker: ATTRIBUTION_UNKNOWN\n"
                        f"visibility: public_persona\n"
                        f"---\n\n"
                        f"{ocr_text}\n"
                    ),
                    encoding="utf-8",
                )
                return {
                    "status": "OK",
                    "mode": "ocr_only",
                    "file_name": effective_key,
                    "platform": inferred_platform,
                }
        except Exception as exc:
            logger.debug(f"OCR fallback note for {effective_key}: {exc}")

        return {
            "status": "VISION_UNAVAILABLE",
            "file_name": effective_key,
            "platform": inferred_platform,
            "reason": "Configure GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY (or local OCR) to analyze social screenshots.",
        }

    # ------------------------------------------------------------------
    # 4. Drop-Folder Auto-Router
    # ------------------------------------------------------------------

    def ingest_social_directory(self, social_dir: Path | str) -> List[Dict[str, Any]]:
        """Auto-route user-supplied social files (Spotify CSV/txt/JSON, IG/X text/JSON, screenshots) from a directory."""
        directory = Path(social_dir)
        if not directory.exists() or not directory.is_dir():
            logger.warning(f"Social directory does not exist: {social_dir}")
            return []

        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        text_exts = {".txt", ".md"}
        results: List[Dict[str, Any]] = []

        for fpath in sorted(directory.rglob("*")):
            if not fpath.is_file():
                continue
            ext = fpath.suffix.lower()
            rel_key = fpath.relative_to(directory).as_posix()
            try:
                if ext == ".csv":
                    results.append(self.ingest_spotify_file(fpath, source_key=rel_key))
                elif ext in image_exts:
                    results.append(self.ingest_social_screenshot(fpath, source_key=rel_key))
                elif ext == ".json":
                    try:
                        parsed = json.loads(read_local_text(fpath, quiet=True)[0])
                    except Exception:
                        parsed = None
                    if self._looks_like_spotify_json(parsed) or any(k in rel_key.lower() for k in ("spotify", "playlist")):
                        results.append(self.ingest_spotify_file(fpath, source_key=rel_key))
                    else:
                        results.append(self.ingest_social_text_file(fpath, source_key=rel_key))
                elif ext in text_exts:
                    raw = read_local_text(fpath, quiet=True)[0]
                    has_playlist_header = any(
                        re.match(r"^(?:#\s*)?playlist\s*:", ln.strip(), re.IGNORECASE)
                        for ln in raw.splitlines()
                    )
                    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
                    track_hits = sum(1 for ln in lines if self._parse_artist_track_line(ln) is not None)
                    name_hint = any(k in rel_key.lower() for k in ("spotify", "playlist", "music"))
                    is_single_track_line = (
                        len(lines) == 1
                        and track_hits == 1
                        and not re.search(r"[.!?]", lines[0])
                        and len(lines[0].split()) <= 12
                    )
                    if (
                        name_hint
                        or (has_playlist_header and track_hits >= 1)
                        or is_single_track_line
                        or (len(lines) >= 2 and (track_hits / len(lines)) >= 0.5)
                    ):
                        results.append(self.ingest_spotify_file(fpath, source_key=rel_key))
                    else:
                        results.append(self.ingest_social_text_file(fpath, source_key=rel_key))
            except Exception as exc:
                logger.error(f"Failed ingesting social asset '{rel_key}': {exc}")
                results.append({"status": "FAILED", "file_name": rel_key, "reason": str(exc)})

        return results
