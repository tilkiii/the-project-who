"""
Multi-platform provenance-safe source adapters for who?? v1.4.0.

Ingests verified public feeds, captions, cultural signals, and official user data exports
into uniform manifest records with strict Zero-Substitution attribution gating:
  - BlogFeedAdapter: RSS/Atom discovery, Substack/Medium transforms, multi-author gate
  - YouTubeAdapter: caption cleaning (VTT/SRT/JSON3), uploader gate, Atom/oEmbed metadata honesty
  - SpotifyAdapter: public playlist URLs, StreamingHistory JSON (msPlayed >= 30s), Exportify files
  - SocialMediaAdapter: X tweets.js, Instagram posts_1.json, LinkedIn Shares.csv, TikTok user_data.json, Reddit RSS/JSON
  - MultiPlatformAdapterHub: unified URL, linked-account sync, and local export file/folder router
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from who.harvest.social_context_ingestor import SocialContextIngestor
from who.utils.entity_validator import is_strict_entity_match
from who.utils.logger import get_logger
from who.utils.provenance import (
    extract_target_primary_passages,
    format_provenance_markdown,
    normalize_authorship_mode,
    segment_passages_with_provenance,
)
from who.utils.text_cleaner import clean_text, redact_pii, sanitize_slug

logger = get_logger("who.harvest.source_adapters")

_DEFAULT_HEADERS: Dict[str, str] = {
    "User-Agent": "who-OSINT-Adapters/1.4.0 (+https://github.com/tilkiii/the-project-who)"
}
_FEED_MIME_TYPES = {
    "application/rss+xml",
    "application/atom+xml",
    "application/rdf+xml",
    "text/rss+xml",
    "text/atom+xml",
}


def _http_get(url: str, *, timeout: float = 12.0, headers: Optional[Dict[str, str]] = None) -> httpx.Response:
    req_headers = dict(_DEFAULT_HEADERS)
    if headers:
        req_headers.update(headers)
    return httpx.get(url, headers=req_headers, timeout=timeout, follow_redirects=True)


def _sanitize_fm_val(value: Any) -> str:
    txt = re.sub(r"[\r\n\t]+", " ", str(value or "")).strip()
    return "" if txt == "---" else txt


def _make_source_id(platform: str, identifier: str) -> str:
    digest = hashlib.sha256(f"{platform}:{identifier}".encode("utf-8")).hexdigest()[:10]
    return f"src_{digest}"


def _make_manifest_record(
    *,
    source_id: str,
    account_id: Optional[str],
    platform: str,
    source_type: str,
    artifact_kind: str,
    file_name: str,
    source_url: str,
    title: str,
    sha256: str,
    target_passages_count: int,
    status: str = "active",
) -> Dict[str, Any]:
    return {
        "source_id": source_id,
        "account_id": account_id or None,
        "platform": platform,
        "source_type": source_type,
        "artifact_kind": artifact_kind,
        "file_name": file_name,
        "source_url": source_url or "",
        "title": title or "",
        "sha256": sha256,
        "target_passages_count": int(target_passages_count),
        "status": status,
    }


def _resolve_effective_authorship(authorship: str, account_id: Optional[str]) -> str:
    mode = normalize_authorship_mode(authorship)
    if mode == "auto":
        return "self" if account_id else "unknown"
    return mode


def _write_provenance_markdown(
    *,
    raw_data_dir: Path,
    file_name: str,
    source_id: str,
    account_id: Optional[str],
    platform: str,
    source_type: str,
    title: str,
    body_text: str,
    target_name: str,
    eff_authorship: str,
    source_url: str = "",
    published: Optional[str] = None,
    extra_frontmatter: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    raw_dir = Path(raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    passages = segment_passages_with_provenance(
        body_text,
        target_name=target_name,
        authorship=eff_authorship,
        source_id=file_name,
        trust_internal_tags=False,
        unmarked_prose_default="target_primary" if eff_authorship == "self" else "unknown",
    )
    if eff_authorship == "third_party":
        doc_speaker = "THIRD_PARTY_CONTEXT"
    elif eff_authorship == "unknown":
        doc_speaker = "ATTRIBUTION_UNKNOWN"
    elif eff_authorship == "self":
        doc_speaker = "TARGET_PRIMARY"
    else:
        has_target = any(p.get("speaker") == "TARGET_PRIMARY" for p in passages)
        has_other = any(p.get("speaker") not in ("TARGET_PRIMARY", "STRUCTURAL_HEADING") for p in passages)
        doc_speaker = "MIXED_DIARIZED" if (has_target and has_other) else ("TARGET_PRIMARY" if has_target else "ATTRIBUTION_UNKNOWN")

    if doc_speaker != "TARGET_PRIMARY" and passages:
        serialized_body = format_provenance_markdown(passages)
    else:
        serialized_body = body_text.strip()

    heading_block = f"# {title.strip()}\n\n" if title.strip() and not serialized_body.lstrip().startswith("#") else ""
    fm_lines = [
        "---",
        "who_provenance: trusted_v1",
        f"source_id: {_sanitize_fm_val(source_id)}",
    ]
    if account_id:
        fm_lines.append(f"account_id: {_sanitize_fm_val(account_id)}")
    fm_lines.extend([
        f"platform: {_sanitize_fm_val(platform)}",
        f"source_type: {_sanitize_fm_val(source_type)}",
    ])
    if title:
        fm_lines.append(f"title: {_sanitize_fm_val(title)}")
    if extra_frontmatter:
        for k, v in extra_frontmatter:
            fm_lines.append(f"{k}: {_sanitize_fm_val(v)}")
    fm_lines.append(f"source_url: {_sanitize_fm_val(source_url)}")
    if published is not None:
        fm_lines.append(f"published: {_sanitize_fm_val(published)}")
    fm_lines.extend([
        f"authorship_mode: {eff_authorship}",
        f"speaker: {doc_speaker}",
        "visibility: public_persona",
        "---",
        "",
    ])

    full_doc = "\n".join(fm_lines) + heading_block + serialized_body.strip() + "\n"
    out_path = raw_dir / file_name
    out_path.write_text(full_doc, encoding="utf-8")

    sha256_hex = hashlib.sha256(full_doc.encode("utf-8")).hexdigest()
    primary_count = len(
        extract_target_primary_passages(full_doc, target_name=target_name, source_id=file_name)
    )
    return _make_manifest_record(
        source_id=source_id,
        account_id=account_id,
        platform=platform,
        source_type=source_type,
        artifact_kind="raw_document",
        file_name=file_name,
        source_url=source_url,
        title=title,
        sha256=sha256_hex,
        target_passages_count=primary_count,
    )


def _looks_like_xml_feed(text: str) -> bool:
    head = (text or "").lstrip()[:1500].lower()
    return "<rss" in head or "<feed" in head or "<rdf:rdf" in head


def _local_xml_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower() if tag else ""


def _parse_xml_feed(xml_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse RSS 2.0 / Atom 1.0 XML via feedparser when installed, with stdlib ElementTree fallback."""
    try:
        import feedparser  # type: ignore[import-not-found]

        parsed = feedparser.parse(xml_text)
        feed_author = str(
            getattr(parsed.feed, "author", "") or getattr(parsed.feed, "title", "") or ""
        ).strip()
        return feed_author, list(getattr(parsed, "entries", []) or [])
    except ImportError:
        pass

    cleaned_xml = (xml_text or "").lstrip("\ufeff \t\r\n")
    if not cleaned_xml:
        return "", []

    try:
        root = ET.fromstring(cleaned_xml)
    except ET.ParseError:
        return "", []

    feed_author = ""
    feed_title = ""
    entries: List[Dict[str, Any]] = []

    container = root
    if _local_xml_tag(root.tag) == "rss":
        for ch in root:
            if _local_xml_tag(ch.tag) == "channel":
                container = ch
                break

    for child in container:
        ctag = _local_xml_tag(child.tag)
        if ctag == "title" and not feed_title:
            feed_title = (child.text or "").strip()
        elif ctag == "author" and not feed_author:
            name_sub = next((s for s in child if _local_xml_tag(s.tag) == "name"), None)
            feed_author = ((name_sub.text if name_sub is not None else child.text) or "").strip()
        elif ctag in ("item", "entry"):
            title = ""
            link = ""
            author = ""
            published = ""
            updated = ""
            summary = ""
            description = ""
            content_val = ""
            yt_videoid = ""
            media_desc = ""

            for sub in child:
                stag = _local_xml_tag(sub.tag)
                raw_txt = (sub.text or "").strip()
                if stag == "title" and not title:
                    title = raw_txt
                elif stag == "link":
                    href = str(sub.attrib.get("href") or "").strip()
                    rel = str(sub.attrib.get("rel") or "alternate").strip().lower()
                    if href and (not link or rel == "alternate"):
                        link = href
                    elif raw_txt and not link:
                        link = raw_txt
                elif stag in ("author", "creator") and not author:
                    name_el = next((s for s in sub if _local_xml_tag(s.tag) == "name"), None)
                    author = ((name_el.text if name_el is not None else sub.text) or "").strip()
                elif stag in ("pubdate", "published") and not published:
                    published = raw_txt
                elif stag == "updated" and not updated:
                    updated = raw_txt
                elif stag == "summary" and not summary:
                    summary = raw_txt
                elif stag == "description" and not description:
                    description = raw_txt
                elif stag in ("content", "encoded") and not content_val:
                    content_val = raw_txt
                elif stag == "videoid" and not yt_videoid:
                    yt_videoid = raw_txt
                elif stag == "group":
                    for m_sub in sub:
                        if _local_xml_tag(m_sub.tag) == "description" and not media_desc:
                            media_desc = (m_sub.text or "").strip()

            entries.append({
                "title": title,
                "link": link,
                "author": author,
                "published": published,
                "updated": updated,
                "summary": summary or description,
                "description": description,
                "content": [{"value": content_val}] if content_val else [],
                "yt_videoid": yt_videoid,
                "media_description": media_desc,
            })

    return (feed_author or feed_title), entries


# ======================================================================
# 1. Blog & RSS/Atom Feed Adapter
# ======================================================================


class BlogFeedAdapter:
    """Discovers and ingests RSS/Atom feeds (Substack, Medium, blogs) and single article pages."""

    @staticmethod
    def _static_feed_transform(page_url: str) -> Optional[str]:
        raw = (page_url or "").strip()
        if not raw:
            return None
        parsed = urlparse(raw)
        scheme = parsed.scheme or "https"
        host = (parsed.netloc or "").lower()
        path = parsed.path or ""
        path_low = path.lower()

        if path_low.endswith((".rss", ".xml", ".atom")):
            return raw
        segments = [seg for seg in path_low.split("/") if seg]
        if any(seg in ("feed", "feeds", "rss", "atom") for seg in segments):
            return raw
        query_low = (parsed.query or "").lower()
        if "format=rss" in query_low or "format=atom" in query_low:
            return raw

        # Known platform transforms: Substack & Medium
        if host.endswith(".substack.com") and host not in ("www.substack.com", "open.substack.com"):
            if path.rstrip("/") in ("", "/archive"):
                return f"{scheme}://{parsed.netloc}/feed"

        if host in ("medium.com", "www.medium.com"):
            m_med = re.match(r"^/@([^/]+)/?$", path)
            if m_med:
                return f"{scheme}://{parsed.netloc}/feed/@{m_med.group(1)}"
        elif host.endswith(".medium.com") and path.rstrip("/") == "":
            return f"{scheme}://{parsed.netloc}/feed"

        return None

    @classmethod
    def discover_feed_url(cls, page_url: str, html_text: Optional[str] = None) -> Optional[str]:
        """Discover RSS/Atom feed URL via URL conventions, Substack/Medium transforms, or HTML <link> tags."""
        raw = (page_url or "").strip()
        if not raw:
            return None

        direct = cls._static_feed_transform(raw)
        if direct:
            return direct

        fetched_html = html_text
        if fetched_html is None:
            try:
                resp = _http_get(raw)
                if resp.status_code != 200:
                    return None
                if _looks_like_xml_feed(resp.text):
                    return raw
                fetched_html = resp.text
            except Exception as exc:
                logger.debug(f"Feed discovery HTTP fetch failed for {raw}: {exc}")
                return None

        if _looks_like_xml_feed(fetched_html):
            return raw

        soup = BeautifulSoup(fetched_html, "html.parser")
        for link in soup.find_all("link"):
            rel_attr = link.get("rel")
            rels = [str(r).lower() for r in rel_attr] if isinstance(rel_attr, list) else str(rel_attr or "").lower().split()
            if "alternate" not in rels:
                continue
            mime = str(link.get("type") or "").split(";")[0].strip().lower()
            href = str(link.get("href") or "").strip()
            if not href:
                continue
            if mime in _FEED_MIME_TYPES or (
                mime in ("application/xml", "text/xml")
                and any(k in href.lower() for k in ("rss", "atom", "feed", ".xml"))
            ):
                return urljoin(raw, href)
        return None

    @classmethod
    def ingest_blog(
        cls,
        url: str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
        max_entries: int = 10,
    ) -> List[Dict[str, Any]]:
        """Ingest RSS/Atom feed entries or fallback single-article HTML with Zero-Substitution author gating."""
        base_auth = _resolve_effective_authorship(authorship, account_id)
        raw_url = (url or "").strip()
        if not raw_url:
            return []

        feed_url = cls._static_feed_transform(raw_url)
        page_html: Optional[str] = None
        xml_text: Optional[str] = None

        if feed_url:
            try:
                resp = _http_get(feed_url)
                if resp.status_code == 200:
                    if _looks_like_xml_feed(resp.text):
                        xml_text = resp.text
                    else:
                        page_html = resp.text
            except Exception as exc:
                logger.warning(f"Failed fetching blog feed {feed_url}: {exc}")
                return []
        else:
            try:
                resp = _http_get(raw_url)
                if resp.status_code != 200:
                    logger.warning(f"Blog URL {raw_url} returned HTTP {resp.status_code}")
                    return []
                if _looks_like_xml_feed(resp.text):
                    feed_url = raw_url
                    xml_text = resp.text
                else:
                    page_html = resp.text
                    discovered = cls.discover_feed_url(raw_url, html_text=page_html)
                    if discovered:
                        feed_url = discovered
                        f_resp = _http_get(discovered)
                        if f_resp.status_code == 200 and _looks_like_xml_feed(f_resp.text):
                            xml_text = f_resp.text
            except Exception as exc:
                logger.warning(f"Failed fetching blog URL {raw_url}: {exc}")
                return []

        if xml_text:
            _, feed_entries = _parse_xml_feed(xml_text)
            if feed_entries:
                records: List[Dict[str, Any]] = []
                for entry in feed_entries[: max(1, int(max_entries))]:
                    rec = cls._ingest_feed_entry(
                        entry=entry,
                        fallback_url=feed_url or raw_url,
                        target_name=target_name,
                        raw_data_dir=raw_data_dir,
                        account_id=account_id,
                        base_auth=base_auth,
                    )
                    if rec:
                        records.append(rec)
                if records:
                    return records

        if page_html:
            single = cls._ingest_html_article(
                html_text=page_html,
                page_url=raw_url,
                target_name=target_name,
                raw_data_dir=raw_data_dir,
                account_id=account_id,
                base_auth=base_auth,
            )
            return [single] if single else []
        return []

    @classmethod
    def _ingest_feed_entry(
        cls,
        *,
        entry: Any,
        fallback_url: str,
        target_name: str,
        raw_data_dir: Path,
        account_id: Optional[str],
        base_auth: str,
    ) -> Optional[Dict[str, Any]]:
        title = clean_text(str(entry.get("title") or "Untitled Post")) or "Untitled Post"
        entry_url = str(entry.get("link") or fallback_url).strip()
        published = str(entry.get("published") or entry.get("updated") or "").strip()

        raw_html = ""
        contents = entry.get("content")
        if isinstance(contents, list) and contents:
            first_c = contents[0]
            if isinstance(first_c, dict):
                raw_html = str(first_c.get("value") or "")
        if not raw_html:
            raw_html = str(entry.get("summary") or entry.get("description") or "")

        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        body = redact_pii(clean_text(soup.get_text(separator="\n\n")))
        if not body:
            return None

        entry_author = str(entry.get("author") or "").strip()
        if not entry_author and isinstance(entry.get("author_detail"), dict):
            entry_author = str(entry["author_detail"].get("name") or "").strip()

        eff_auth = base_auth
        if (
            eff_auth == "self"
            and entry_author
            and account_id is None
            and not is_strict_entity_match(target_name, entry_author)[0]
        ):
            eff_auth = "unknown"

        hash10 = hashlib.sha256((entry_url or title).encode("utf-8")).hexdigest()[:10]
        slug = sanitize_slug(title)[:40] or "post"
        file_name = f"blog_{hash10}_{slug}.md"
        source_id = _make_source_id("blog", entry_url or file_name)

        return _write_provenance_markdown(
            raw_data_dir=raw_data_dir,
            file_name=file_name,
            source_id=source_id,
            account_id=account_id,
            platform="blog",
            source_type="blog_post",
            title=title,
            body_text=body,
            target_name=target_name,
            eff_authorship=eff_auth,
            source_url=entry_url,
            published=published,
        )

    @classmethod
    def _ingest_html_article(
        cls,
        *,
        html_text: str,
        page_url: str,
        target_name: str,
        raw_data_dir: Path,
        account_id: Optional[str],
        base_auth: str,
    ) -> Optional[Dict[str, Any]]:
        soup = BeautifulSoup(html_text, "html.parser")
        og_title = soup.find("meta", attrs={"property": "og:title"})
        pub_meta = soup.find("meta", attrs={"property": "article:published_time"})
        auth_meta = soup.find("meta", attrs={"name": "author"})
        time_el = soup.find("time")

        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
            tag.decompose()

        h1 = soup.find("h1")
        raw_title = (
            (og_title.get("content") if og_title else None)
            or (h1.get_text(" ", strip=True) if h1 else None)
            or (soup.title.get_text(" ", strip=True) if soup.title else None)
            or page_url
        )
        title = clean_text(str(raw_title)) or page_url
        published = str(
            (pub_meta.get("content") if pub_meta else None)
            or (time_el.get("datetime") if time_el else "")
            or ""
        ).strip()

        page_author = str(auth_meta.get("content") or "").strip() if auth_meta else ""
        eff_auth = base_auth
        if (
            eff_auth == "self"
            and page_author
            and not page_author.lower().startswith(("http://", "https://"))
            and account_id is None
            and not is_strict_entity_match(target_name, page_author)[0]
        ):
            eff_auth = "unknown"

        container = soup.find("article") or soup.find("main") or soup.body or soup
        blocks: List[str] = []
        for el in container.find_all(["h1", "h2", "h3", "p", "blockquote", "li"]):
            txt = clean_text(el.get_text(" ", strip=True))
            if txt and txt != title and (not blocks or blocks[-1] != txt):
                blocks.append(txt)
        if not blocks:
            fallback_txt = clean_text(container.get_text(separator="\n\n"))
            if fallback_txt:
                blocks.append(fallback_txt)

        body = redact_pii(clean_text("\n\n".join(blocks)))
        if not body:
            return None

        hash10 = hashlib.sha256(page_url.encode("utf-8")).hexdigest()[:10]
        slug = sanitize_slug(title)[:40] or "article"
        file_name = f"blog_{hash10}_{slug}.md"
        source_id = _make_source_id("blog", page_url)

        return _write_provenance_markdown(
            raw_data_dir=raw_data_dir,
            file_name=file_name,
            source_id=source_id,
            account_id=account_id,
            platform="blog",
            source_type="blog_post",
            title=title,
            body_text=body,
            target_name=target_name,
            eff_authorship=eff_auth,
            source_url=page_url,
            published=published,
        )


# ======================================================================
# 2. YouTube Transcript & Metadata Adapter
# ======================================================================

_CAPTION_TIMESTAMP_RE = re.compile(
    r"^\s*\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}.*$"
)
_INLINE_TAG_RE = re.compile(r"<(?:\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}|/?c(?:\.[^>]*)?|/?[biu]|/?font[^>]*)>", re.I)
_VOICE_TAG_RE = re.compile(r"<v\s+([^>]+)>", re.I)


class YouTubeAdapter:
    """Ingests YouTube captions/transcripts (VTT/SRT/JSON3) and Atom/oEmbed metadata without downloading audio."""

    @staticmethod
    def extract_video_id(url: str) -> Optional[str]:
        raw = (url or "").strip()
        if not raw:
            return None
        parsed = urlparse(raw)
        host = (parsed.netloc or "").lower()
        path = parsed.path or ""

        if "youtu.be" in host:
            seg = path.strip("/").split("/")[0]
            return seg if re.match(r"^[A-Za-z0-9_-]{4,32}$", seg) else None

        if "youtube.com" in host or "youtube-nocookie.com" in host:
            if path.rstrip("/") == "/watch":
                vid = (parse_qs(parsed.query).get("v") or [""])[0].strip()
                return vid if re.match(r"^[A-Za-z0-9_-]{4,32}$", vid) else None
            m_path = re.match(r"^/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{4,32})(?:/|$)", path)
            if m_path:
                return m_path.group(1)
        return None

    @staticmethod
    def extract_channel_feed_url(url: str, html_text: Optional[str] = None) -> Optional[str]:
        raw = (url or "").strip()
        if not raw and not html_text:
            return None

        if raw:
            parsed = urlparse(raw)
            qs = parse_qs(parsed.query)
            if "channel_id" in qs and qs["channel_id"]:
                cid = qs["channel_id"][0].strip()
                if cid.startswith("UC"):
                    return f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}"
            m_chan = re.search(r"/channel/(UC[A-Za-z0-9_-]+)", parsed.path or "")
            if m_chan:
                return f"https://www.youtube.com/feeds/videos.xml?channel_id={m_chan.group(1)}"

        page_html = html_text
        if page_html is None and raw and YouTubeAdapter.extract_video_id(raw) is None:
            parsed = urlparse(raw)
            if "youtube.com" in (parsed.netloc or "").lower():
                try:
                    resp = _http_get(raw)
                    if resp.status_code == 200:
                        if _looks_like_xml_feed(resp.text):
                            return raw
                        page_html = resp.text
                except Exception as exc:
                    logger.debug(f"Channel feed HTML discovery failed for {raw}: {exc}")

        if not page_html:
            return None

        soup = BeautifulSoup(page_html, "html.parser")
        for link in soup.find_all("link"):
            href = str(link.get("href") or "").strip()
            if "feeds/videos.xml?channel_id=UC" in href:
                return urljoin(raw or "https://www.youtube.com", href)

        for pat in (
            r'"(?:externalId|channelId)"\s*:\s*"(UC[A-Za-z0-9_-]+)"',
            r'itemprop=["\']channelId["\'][^>]*content=["\'](UC[A-Za-z0-9_-]+)["\']',
            r"youtube\.com/channel/(UC[A-Za-z0-9_-]+)",
        ):
            m = re.search(pat, page_html)
            if m:
                return f"https://www.youtube.com/feeds/videos.xml?channel_id={m.group(1)}"
        return None

    @staticmethod
    def clean_caption_text(raw_caption: str) -> str:
        """Clean WebVTT, SRT, or YouTube json3 into deduplicated natural paragraphs."""
        raw = (raw_caption or "").strip()
        if not raw:
            return ""

        raw_lines: List[str] = []
        parsed_json3 = False
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict) and isinstance(payload.get("events"), list):
                    parsed_json3 = True
                    for ev in payload["events"]:
                        if not isinstance(ev, dict):
                            continue
                        segs = ev.get("segs")
                        if not isinstance(segs, list):
                            continue
                        joined = "".join(str(s.get("utf8") or "") for s in segs if isinstance(s, dict))
                        for sub_ln in joined.splitlines():
                            cleaned_ln = sub_ln.strip()
                            if cleaned_ln:
                                raw_lines.append(cleaned_ln)
            except Exception:
                parsed_json3 = False

        if not parsed_json3:
            in_note_or_style = False
            for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
                stripped = line.strip()
                if not stripped:
                    in_note_or_style = False
                    continue
                if stripped.upper().startswith(("WEBVTT", "KIND:", "LANGUAGE:")):
                    continue
                if stripped.upper().startswith(("NOTE", "STYLE")):
                    in_note_or_style = True
                    continue
                if in_note_or_style:
                    continue
                if re.match(r"^\d+$", stripped) or _CAPTION_TIMESTAMP_RE.match(stripped):
                    continue
                raw_lines.append(stripped)

        # Strip inline VTT/HTML tags and collapse rolling duplicate caption lines
        deduped: List[str] = []
        for ln in raw_lines:
            ln = _VOICE_TAG_RE.sub(r"\1: ", ln)
            ln = _INLINE_TAG_RE.sub("", ln)
            ln = re.sub(r"</?v>", "", ln, flags=re.I)
            ln = html.unescape(ln)
            ln = re.sub(r"\s+", " ", ln).strip()
            if not ln or re.match(r"^\[(?:music|applause|laughter|müzik|alkış)\]$", ln, re.I):
                continue

            if deduped:
                prev = deduped[-1]
                prev_low = prev.lower()
                ln_low = ln.lower()
                if ln_low == prev_low:
                    continue
                if ln_low.startswith(prev_low):
                    deduped[-1] = ln
                    continue
                if len(ln_low) >= 8 and prev_low.endswith(ln_low):
                    continue
                # Collapse boundary word overlap (e.g. rolling caption windows)
                prev_words = prev.split()
                curr_words = ln.split()
                max_k = min(len(prev_words), len(curr_words))
                overlap = 0
                for k in range(max_k, 1, -1):
                    if [w.lower() for w in prev_words[-k:]] == [w.lower() for w in curr_words[:k]]:
                        overlap = k
                        break
                if overlap >= 2:
                    rem = " ".join(curr_words[overlap:]).strip()
                    if rem:
                        deduped[-1] = f"{prev} {rem}"
                    continue

            deduped.append(ln)

        if not deduped:
            return ""

        # Group into readable natural paragraphs while preserving speaker-prefixed turns
        paragraphs: List[str] = []
        buf: List[str] = []
        buf_chars = 0
        speaker_turn_re = re.compile(r"^[A-ZÇĞİÖŞÜa-zçğıöşü][A-ZÇĞİÖŞÜa-zçğıöşü0-9 ._-]{0,30}:\s+")

        for fragment in deduped:
            if speaker_turn_re.match(fragment) and buf:
                paragraphs.append(" ".join(buf).strip())
                buf = [fragment]
                buf_chars = len(fragment)
                continue
            buf.append(fragment)
            buf_chars += len(fragment)
            if buf_chars >= 320 and fragment.endswith((".", "!", "?")):
                paragraphs.append(" ".join(buf).strip())
                buf = []
                buf_chars = 0

        if buf:
            paragraphs.append(" ".join(buf).strip())

        return clean_text("\n\n".join(paragraphs))

    @classmethod
    def ingest_youtube_transcript(
        cls,
        transcript_text: str,
        *,
        video_id: str,
        title: str,
        channel_name: str,
        source_url: str,
        target_name: str,
        raw_data_dir: Path,
        account_id: Optional[str] = None,
        authorship: str = "self",
        published: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest cleaned YouTube transcript with strict Speaker/Uploader Zero-Substitution gating."""
        cleaned_body = redact_pii(cls.clean_caption_text(transcript_text))
        eff_auth = _resolve_effective_authorship(authorship, account_id)
        clean_channel = (channel_name or "").strip()

        if (
            eff_auth == "self"
            and clean_channel
            and account_id is None
            and not is_strict_entity_match(target_name, clean_channel)[0]
        ):
            eff_auth = "unknown"

        safe_vid = re.sub(r"[^A-Za-z0-9_-]", "_", (video_id or "").strip()) or "video"
        file_name = f"youtube_{safe_vid}.md"
        source_id = _make_source_id("youtube", source_url or safe_vid)

        return _write_provenance_markdown(
            raw_data_dir=raw_data_dir,
            file_name=file_name,
            source_id=source_id,
            account_id=account_id,
            platform="youtube",
            source_type="youtube_transcript",
            title=clean_text(title) or f"YouTube Video {safe_vid}",
            body_text=cleaned_body,
            target_name=target_name,
            eff_authorship=eff_auth,
            source_url=source_url,
            published=published or "",
            extra_frontmatter=[("channel", clean_channel)],
        )

    @classmethod
    def _try_extract_ytdlp_captions(cls, video_url: str) -> Optional[Dict[str, Any]]:
        """Attempt subtitle-only extraction via yt_dlp (skip_download=True; never downloads audio or calls FFmpeg)."""
        try:
            import yt_dlp  # type: ignore[import-not-found]
        except ImportError:
            return None

        ydl_opts = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(video_url, download=False)
            if not isinstance(info, dict):
                return None

            for sub_bucket in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
                if not isinstance(sub_bucket, dict) or not sub_bucket:
                    continue
                ordered_langs = sorted(
                    sub_bucket.keys(),
                    key=lambda lg: (0 if lg.startswith("tr") else (1 if lg.startswith("en") else 2), lg),
                )
                for lang in ordered_langs:
                    formats = sub_bucket.get(lang)
                    if not isinstance(formats, list):
                        continue
                    ranked_fmts = sorted(
                        (f for f in formats if isinstance(f, dict)),
                        key=lambda f: {"vtt": 0, "srt": 1, "json3": 2}.get(str(f.get("ext") or "").lower(), 5),
                    )
                    for fmt in ranked_fmts:
                        if isinstance(fmt.get("data"), str) and fmt["data"].strip():
                            return {
                                "caption": fmt["data"],
                                "title": str(info.get("title") or ""),
                                "channel": str(info.get("uploader") or info.get("channel") or ""),
                                "published": str(info.get("upload_date") or ""),
                                "video_id": str(info.get("id") or ""),
                            }
                        sub_url = str(fmt.get("url") or "").strip()
                        if sub_url:
                            resp = _http_get(sub_url)
                            if resp.status_code == 200 and resp.text.strip():
                                return {
                                    "caption": resp.text,
                                    "title": str(info.get("title") or ""),
                                    "channel": str(info.get("uploader") or info.get("channel") or ""),
                                    "published": str(info.get("upload_date") or ""),
                                    "video_id": str(info.get("id") or ""),
                                }
        except Exception as exc:
            logger.debug(f"yt_dlp subtitle lookup skipped for {video_url}: {exc}")
        return None

    @classmethod
    def ingest_youtube_url(
        cls,
        url: str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
        max_videos: int = 5,
    ) -> List[Dict[str, Any]]:
        """Ingest YouTube video or channel Atom feed using captions when available or honest metadata context."""
        raw_url = (url or "").strip()
        if not raw_url:
            return []

        vid = cls.extract_video_id(raw_url)
        candidates: List[Dict[str, str]] = []

        if vid:
            candidates.append({
                "video_id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "title": "",
                "channel": "",
                "published": "",
                "description": "",
            })
        else:
            feed_url = cls.extract_channel_feed_url(raw_url)
            if not feed_url:
                return []
            try:
                f_resp = _http_get(feed_url)
                if f_resp.status_code != 200:
                    return []
                xml_text = f_resp.text
            except Exception as exc:
                logger.warning(f"YouTube channel Atom fetch failed for {feed_url}: {exc}")
                return []

            feed_author, feed_entries = _parse_xml_feed(xml_text)

            # Map <yt:videoId> -> <media:description> directly via stdlib ElementTree (zero HTML-parser XML warning)
            desc_by_vid: Dict[str, str] = {}
            try:
                root_el = ET.fromstring(xml_text.lstrip("\ufeff \t\r\n"))
                for entry_el in root_el:
                    if _local_xml_tag(entry_el.tag) != "entry":
                        continue
                    v_txt = ""
                    d_txt = ""
                    for sub_el in entry_el:
                        stag = _local_xml_tag(sub_el.tag)
                        if stag == "videoid":
                            v_txt = (sub_el.text or "").strip()
                        elif stag == "group":
                            for m_el in sub_el:
                                if _local_xml_tag(m_el.tag) == "description":
                                    d_txt = (m_el.text or "").strip()
                    if v_txt and d_txt:
                        desc_by_vid[v_txt] = d_txt
            except ET.ParseError:
                pass

            for entry in feed_entries[: max(1, int(max_videos))]:
                e_link = str(entry.get("link") or "").strip()
                e_vid = str(entry.get("yt_videoid") or cls.extract_video_id(e_link) or "").strip()
                if not e_vid:
                    continue
                e_desc = (
                    desc_by_vid.get(e_vid)
                    or str(entry.get("media_description") or entry.get("summary") or "").strip()
                )
                candidates.append({
                    "video_id": e_vid,
                    "url": e_link or f"https://www.youtube.com/watch?v={e_vid}",
                    "title": str(entry.get("title") or "").strip(),
                    "channel": str(entry.get("author") or feed_author).strip(),
                    "published": str(entry.get("published") or entry.get("updated") or "").strip(),
                    "description": e_desc,
                })

        records: List[Dict[str, Any]] = []
        for item in candidates:
            v_id = item["video_id"]
            v_url = item["url"]
            sub_res = cls._try_extract_ytdlp_captions(v_url)
            if sub_res and sub_res.get("caption"):
                rec = cls.ingest_youtube_transcript(
                    sub_res["caption"],
                    video_id=sub_res.get("video_id") or v_id,
                    title=sub_res.get("title") or item["title"] or f"YouTube Video {v_id}",
                    channel_name=sub_res.get("channel") or item["channel"],
                    source_url=v_url,
                    target_name=target_name,
                    raw_data_dir=raw_data_dir,
                    account_id=account_id,
                    authorship=authorship,
                    published=item["published"] or sub_res.get("published") or "",
                )
                records.append(rec)
                continue

            # Honest fallback: fetch YouTube oEmbed if title/channel missing, never mislabel description as speech
            title = item["title"]
            channel = item["channel"]
            if not title or not channel:
                oembed_url = f"https://www.youtube.com/oembed?url={quote_plus(v_url)}&format=json"
                try:
                    oe_resp = _http_get(oembed_url)
                    if oe_resp.status_code == 200:
                        oe_data = oe_resp.json()
                        title = title or str(oe_data.get("title") or "").strip()
                        channel = channel or str(oe_data.get("author_name") or "").strip()
                except Exception as exc:
                    logger.debug(f"YouTube oEmbed lookup failed for {v_url}: {exc}")

            desc = clean_text(item["description"])
            if not title and not desc:
                continue

            meta_lines = [p for p in (f"Video Title: {title}" if title else "", desc) if p]
            meta_body = redact_pii("\n\n".join(meta_lines))
            safe_vid = re.sub(r"[^A-Za-z0-9_-]", "_", v_id) or "video"
            file_name = f"youtube_{safe_vid}.md"
            source_id = _make_source_id("youtube", v_url)

            rec = _write_provenance_markdown(
                raw_data_dir=raw_data_dir,
                file_name=file_name,
                source_id=source_id,
                account_id=account_id,
                platform="youtube",
                source_type="youtube_metadata_context",
                title=title or f"YouTube Video {safe_vid}",
                body_text=meta_body,
                target_name=target_name,
                eff_authorship="unknown",
                source_url=v_url,
                published=item["published"],
                extra_frontmatter=[("channel", channel)],
            )
            records.append(rec)

        return records


# ======================================================================
# 3. Spotify Cultural Signals Adapter (Isolated in vault/cultural_signals.json)
# ======================================================================


class SpotifyAdapter:
    """Ingests public Spotify playlists, StreamingHistory JSON, and Exportify files strictly into cultural_signals.json."""

    def __init__(self, target_name: Optional[str] = None, target_dirs: Any = None):
        self.target_name = target_name
        self.dirs = target_dirs

    def _resolve_context(self, target_name: Optional[str], target_dirs: Any) -> Tuple[str, Any]:
        t_name = target_name or self.target_name
        t_dirs = target_dirs or self.dirs
        if not t_name or t_dirs is None:
            raise ValueError("SpotifyAdapter requires target_name and target_dirs.")
        return t_name, t_dirs

    @staticmethod
    def _stamp_playlist_provenance(
        ingestor: SocialContextIngestor,
        *,
        source_key: str,
        source_id: str,
        account_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        payload = ingestor._load_or_init_signals()
        matched: Optional[Dict[str, Any]] = None
        for pl in payload.get("playlists", []):
            if isinstance(pl, dict) and pl.get("source") == source_key:
                pl["source_id"] = source_id
                pl["account_id"] = account_id
                matched = pl
        if matched is not None:
            ingestor._recompute_aggregates_and_save(payload)
        return matched

    @staticmethod
    def is_streaming_history_data(data: Any, file_name: str = "") -> bool:
        fname_low = (file_name or "").lower()
        if any(k in fname_low for k in ("streaminghistory", "streaming_history", "endsong")):
            return True
        if isinstance(data, list) and data and isinstance(data[0], dict):
            first = data[0]
            return any(
                k in first
                for k in (
                    "msPlayed",
                    "ms_played",
                    "master_metadata_track_name",
                    "master_metadata_album_artist_name",
                )
            )
        return False

    def ingest_playlist_url(
        self,
        url: str,
        *,
        target_name: Optional[str] = None,
        target_dirs: Any = None,
        account_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Delegate public Spotify playlist URL to SocialContextIngestor and stamp source_id & account_id."""
        t_name, t_dirs = self._resolve_context(target_name, target_dirs)
        ingestor = SocialContextIngestor(t_name, t_dirs)
        raw_url = (url or "").strip()
        res = ingestor.ingest_spotify_url(raw_url)

        # Fallback to _http_get if SocialContextIngestor's httpx.Client was bypassed by an httpx.get mock
        if res.get("status") != "OK":
            playlist_id = ingestor._extract_spotify_playlist_id(raw_url)
            if playlist_id:
                embed_url = f"https://open.spotify.com/embed/playlist/{playlist_id}"
                title = ""
                tracks: List[Dict[str, str]] = []
                try:
                    resp = _http_get(embed_url)
                    if resp.status_code == 200:
                        m_next = re.search(
                            r'<script[^>]*id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>',
                            resp.text,
                            re.DOTALL | re.IGNORECASE,
                        )
                        if m_next:
                            entity = ingestor._find_spotify_embed_entity(json.loads(m_next.group(1)))
                            title = str(entity.get("name") or entity.get("title") or "").strip()
                            for tr in entity.get("trackList", []):
                                if isinstance(tr, dict):
                                    tr_title = str(tr.get("title") or "").strip()
                                    tr_artist = str(tr.get("subtitle") or "").replace("\xa0", " ").strip()
                                    if tr_title or tr_artist:
                                        tracks.append({"artist": tr_artist, "title": tr_title, "genre": ""})
                    if not title:
                        oe_url = f"https://open.spotify.com/oembed?url={quote_plus(f'https://open.spotify.com/playlist/{playlist_id}')}"
                        oe_resp = _http_get(oe_url)
                        if oe_resp.status_code == 200:
                            title = str(oe_resp.json().get("title") or "").strip()
                except Exception:
                    pass
                if title or tracks:
                    res = ingestor._upsert_playlist_record(
                        title=title or f"Spotify Playlist {playlist_id}",
                        source=raw_url,
                        source_type="spotify_playlist_url",
                        tracks=tracks,
                    )

        if res.get("status") != "OK":
            return None

        source_id = _make_source_id("spotify", raw_url)
        pl_entry = self._stamp_playlist_provenance(
            ingestor,
            source_key=raw_url,
            source_id=source_id,
            account_id=account_id,
        )
        serialized = json.dumps(pl_entry or res, sort_keys=True, ensure_ascii=False)
        return _make_manifest_record(
            source_id=source_id,
            account_id=account_id,
            platform="spotify",
            source_type="spotify_playlist_url",
            artifact_kind="cultural_signal",
            file_name="cultural_signals.json",
            source_url=raw_url,
            title=str(res.get("title") or "Spotify Playlist"),
            sha256=hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            target_passages_count=0,
        )

    ingest_spotify_url = ingest_playlist_url

    def ingest_streaming_history(
        self,
        file_path: Path | str,
        *,
        target_name: Optional[str] = None,
        target_dirs: Any = None,
        account_id: Optional[str] = None,
        source_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Ingest Spotify StreamingHistory / endsong JSON, skipping plays < 30,000 ms when msPlayed is present."""
        t_name, t_dirs = self._resolve_context(target_name, target_dirs)
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Spotify streaming history file not found: {path}")

        data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
        if not isinstance(data, list):
            return None

        tracks: List[Dict[str, str]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            ms_raw = item.get("msPlayed") if "msPlayed" in item else item.get("ms_played")
            if ms_raw is not None:
                try:
                    if int(ms_raw) < 30000:
                        continue
                except (TypeError, ValueError):
                    pass
            artist = str(
                item.get("artistName")
                or item.get("master_metadata_album_artist_name")
                or ""
            ).strip()
            track = str(
                item.get("trackName")
                or item.get("master_metadata_track_name")
                or ""
            ).strip()
            if artist or track:
                tracks.append({"artist": artist, "title": track, "genre": ""})

        if not tracks:
            return None

        eff_source = str(source_key or path.name)
        ingestor = SocialContextIngestor(t_name, t_dirs)
        title = f"Spotify Streaming History ({path.stem})"
        res = ingestor._upsert_playlist_record(
            title=title,
            source=eff_source,
            source_type="spotify_streaming_history",
            tracks=tracks,
        )
        source_id = _make_source_id("spotify", eff_source)
        pl_entry = self._stamp_playlist_provenance(
            ingestor,
            source_key=eff_source,
            source_id=source_id,
            account_id=account_id,
        )
        serialized = json.dumps(pl_entry or res, sort_keys=True, ensure_ascii=False)
        return _make_manifest_record(
            source_id=source_id,
            account_id=account_id,
            platform="spotify",
            source_type="spotify_streaming_history",
            artifact_kind="cultural_signal",
            file_name="cultural_signals.json",
            source_url=eff_source,
            title=str(res.get("title") or title),
            sha256=hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            target_passages_count=0,
        )

    def ingest_export_file(
        self,
        file_path: Path | str,
        *,
        target_name: Optional[str] = None,
        target_dirs: Any = None,
        account_id: Optional[str] = None,
        source_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Ingest either Spotify StreamingHistory/endsong JSON or Exportify CSV/JSON/TXT playlist files."""
        t_name, t_dirs = self._resolve_context(target_name, target_dirs)
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Spotify export file not found: {path}")

        if path.suffix.lower() == ".json":
            try:
                parsed = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
            except Exception:
                parsed = None
            if self.is_streaming_history_data(parsed, path.name):
                return self.ingest_streaming_history(
                    path,
                    target_name=t_name,
                    target_dirs=t_dirs,
                    account_id=account_id,
                    source_key=source_key,
                )

        eff_source = str(source_key or path.name)
        ingestor = SocialContextIngestor(t_name, t_dirs)
        res = ingestor.ingest_spotify_file(path, source_key=eff_source)
        if res.get("status") != "OK":
            return None

        source_id = _make_source_id("spotify", eff_source)
        pl_entry = self._stamp_playlist_provenance(
            ingestor,
            source_key=eff_source,
            source_id=source_id,
            account_id=account_id,
        )
        serialized = json.dumps(pl_entry or res, sort_keys=True, ensure_ascii=False)
        return _make_manifest_record(
            source_id=source_id,
            account_id=account_id,
            platform="spotify",
            source_type="spotify_playlist_file",
            artifact_kind="cultural_signal",
            file_name="cultural_signals.json",
            source_url=eff_source,
            title=str(res.get("title") or path.stem),
            sha256=hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            target_passages_count=0,
        )


# ======================================================================
# 4. Social Media Official Exports & Public Reddit Adapter
# ======================================================================


class SocialMediaAdapter:
    """Ingests official user exports (X, Instagram, LinkedIn, TikTok, Reddit) and public Reddit RSS/JSON feeds."""

    @staticmethod
    def _fix_meta_mojibake(text: str) -> str:
        """Repair classic Meta/Instagram Latin-1-escaped UTF-8 strings when detected."""
        if not text or not any(ch in text for ch in ("\u00c3", "\u00c4", "\u00c5", "\u00e2")):
            return text
        try:
            return text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text

    @classmethod
    def _save_social_posts(
        cls,
        *,
        posts: List[str],
        platform: str,
        source_identifier: str,
        title: str,
        target_name: str,
        raw_data_dir: Path,
        account_id: Optional[str],
        authorship: str,
        source_url: str = "",
    ) -> List[Dict[str, Any]]:
        cleaned_posts = [redact_pii(clean_text(p)) for p in posts if p and clean_text(p)]
        cleaned_posts = [p for p in cleaned_posts if p]
        if not cleaned_posts:
            return []

        body = "\n\n".join(cleaned_posts)
        eff_auth = _resolve_effective_authorship(authorship, account_id or "export_self")
        if authorship == "auto" and account_id is None:
            eff_auth = "self"

        hash10 = hashlib.sha256(f"{platform}:{source_identifier}".encode("utf-8")).hexdigest()[:10]
        file_name = f"social_{platform}_{hash10}.md"
        source_id = _make_source_id(platform, source_identifier)

        rec = _write_provenance_markdown(
            raw_data_dir=raw_data_dir,
            file_name=file_name,
            source_id=source_id,
            account_id=account_id,
            platform=platform,
            source_type="social_public_text",
            title=title,
            body_text=body,
            target_name=target_name,
            eff_authorship=eff_auth,
            source_url=source_url or source_identifier,
        )
        return [rec]

    @classmethod
    def ingest_twitter_export(
        cls,
        file_path: Path | str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
    ) -> List[Dict[str, Any]]:
        """Parse X / Twitter official archive `tweets.js` (`window.YTD.tweets.part0 = [...]`) or JSON."""
        path = Path(file_path)
        raw = path.read_text(encoding="utf-8-sig", errors="replace").strip()
        stripped = re.sub(r"^\s*window\.YTD\.[A-Za-z0-9_.]+\s*=\s*", "", raw, count=1).strip().rstrip(";")
        data = json.loads(stripped)
        if not isinstance(data, list):
            return []

        posts: List[str] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            tw = item.get("tweet") if isinstance(item.get("tweet"), dict) else item
            txt = str(tw.get("full_text") or tw.get("text") or "").strip()
            if not txt or txt.startswith("RT @"):
                continue
            if tw.get("retweeted") is True or "retweeted_status" in tw:
                continue
            created = str(tw.get("created_at") or "").strip()
            posts.append(f"[{created}] {txt}" if created else txt)

        return cls._save_social_posts(
            posts=posts,
            platform="twitter",
            source_identifier=path.name,
            title=f"X / Twitter Export ({path.name})",
            target_name=target_name,
            raw_data_dir=raw_data_dir,
            account_id=account_id,
            authorship=authorship,
        )

    @classmethod
    def ingest_instagram_export(
        cls,
        file_path: Path | str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
    ) -> List[Dict[str, Any]]:
        """Parse Meta/Instagram export JSON (`posts_1.json` / `content/posts_1.json`)."""
        path = Path(file_path)
        data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
        items: List[Any] = []
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            for val in data.values():
                if isinstance(val, list):
                    items.extend(val)

        posts: List[str] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            captions: List[str] = []
            ts_val = entry.get("creation_timestamp")
            top_title = cls._fix_meta_mojibake(str(entry.get("title") or "").strip())
            if top_title:
                captions.append(top_title)

            for media in entry.get("media") or []:
                if not isinstance(media, dict):
                    continue
                if ts_val is None:
                    ts_val = media.get("creation_timestamp")
                m_title = cls._fix_meta_mojibake(str(media.get("title") or media.get("caption") or "").strip())
                if m_title and m_title not in captions:
                    captions.append(m_title)

            for s_data in entry.get("string_list_data") or []:
                if isinstance(s_data, dict):
                    if ts_val is None:
                        ts_val = s_data.get("timestamp")
                    val = cls._fix_meta_mojibake(str(s_data.get("value") or "").strip())
                    if val and val not in captions:
                        captions.append(val)

            if not captions:
                continue
            joined = " — ".join(captions)
            if isinstance(ts_val, (int, float)) and ts_val > 0:
                iso_ts = datetime.fromtimestamp(float(ts_val), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                posts.append(f"[{iso_ts}] {joined}")
            else:
                posts.append(joined)

        return cls._save_social_posts(
            posts=posts,
            platform="instagram",
            source_identifier=path.name,
            title=f"Instagram Export ({path.name})",
            target_name=target_name,
            raw_data_dir=raw_data_dir,
            account_id=account_id,
            authorship=authorship,
        )

    @classmethod
    def ingest_linkedin_export(
        cls,
        file_path: Path | str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
    ) -> List[Dict[str, Any]]:
        """Parse LinkedIn official `Shares.csv` (`Date`, `ShareCommentary`)."""
        path = Path(file_path)
        raw_csv = path.read_text(encoding="utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(raw_csv))
        posts: List[str] = []
        for row in reader:
            norm = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k is not None and v is not None}
            commentary = (
                norm.get("sharecommentary")
                or norm.get("commentary")
                or norm.get("content")
                or norm.get("text")
                or ""
            )
            commentary = re.sub(r'^"+|"+$', "", commentary).replace('""', '"').strip()
            if not commentary:
                continue
            dt_str = norm.get("date") or norm.get("created") or ""
            posts.append(f"[{dt_str}] {commentary}" if dt_str else commentary)

        return cls._save_social_posts(
            posts=posts,
            platform="linkedin",
            source_identifier=path.name,
            title=f"LinkedIn Shares ({path.name})",
            target_name=target_name,
            raw_data_dir=raw_data_dir,
            account_id=account_id,
            authorship=authorship,
        )

    @classmethod
    def _extract_tiktok_video_list(cls, node: Any) -> List[Dict[str, Any]]:
        found: List[Dict[str, Any]] = []
        if isinstance(node, dict):
            for k, val in node.items():
                if k in ("VideoList", "PostList", "Videos", "Posts") and isinstance(val, list):
                    found.extend(x for x in val if isinstance(x, dict))
                elif isinstance(val, dict):
                    found.extend(cls._extract_tiktok_video_list(val))
        return found

    @classmethod
    def ingest_tiktok_export(
        cls,
        file_path: Path | str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
    ) -> List[Dict[str, Any]]:
        """Parse TikTok official `user_data.json` (`Video` / `Post` -> `Videos` / `VideoList` `Desc` + `Date`)."""
        path = Path(file_path)
        data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
        video_items: List[Dict[str, Any]] = []
        if isinstance(data, dict):
            for top_key in ("Video", "Post", "Activity"):
                if top_key in data:
                    video_items.extend(cls._extract_tiktok_video_list(data[top_key]))
            if not video_items:
                video_items.extend(cls._extract_tiktok_video_list(data))
        elif isinstance(data, list):
            video_items = [x for x in data if isinstance(x, dict)]

        posts: List[str] = []
        for v in video_items:
            desc = str(v.get("Desc") or v.get("Description") or v.get("title") or "").strip()
            if not desc:
                continue
            dt_str = str(v.get("Date") or v.get("CreateTime") or "").strip()
            posts.append(f"[{dt_str}] {desc}" if dt_str else desc)

        return cls._save_social_posts(
            posts=posts,
            platform="tiktok",
            source_identifier=path.name,
            title=f"TikTok Export ({path.name})",
            target_name=target_name,
            raw_data_dir=raw_data_dir,
            account_id=account_id,
            authorship=authorship,
        )

    @classmethod
    def _parse_reddit_json_payload(cls, payload: Any, max_items: int = 25) -> List[str]:
        children: List[Any] = []
        if isinstance(payload, dict):
            data_block = payload.get("data")
            if isinstance(data_block, dict) and isinstance(data_block.get("children"), list):
                children = data_block["children"]
            elif isinstance(payload.get("posts"), list):
                children = payload["posts"]
        elif isinstance(payload, list):
            children = payload

        posts: List[str] = []
        for ch in children[: max(1, int(max_items))]:
            if not isinstance(ch, dict):
                continue
            item = ch.get("data") if isinstance(ch.get("data"), dict) else ch
            title = str(item.get("title") or "").strip()
            body = str(item.get("selftext") or item.get("body") or item.get("text") or "").strip()
            if body in ("[removed]", "[deleted]"):
                body = ""
            combined = "\n".join(p for p in (title, body) if p).strip()
            if not combined:
                continue
            created = item.get("created_utc") or item.get("date")
            if isinstance(created, (int, float)) and created > 0:
                iso_ts = datetime.fromtimestamp(float(created), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                posts.append(f"[{iso_ts}] {combined}")
            elif isinstance(created, str) and created.strip():
                posts.append(f"[{created.strip()}] {combined}")
            else:
                posts.append(combined)
        return posts

    @classmethod
    def ingest_reddit_url(
        cls,
        url: str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
        max_items: int = 25,
    ) -> List[Dict[str, Any]]:
        """Ingest public Reddit user feed (`submitted.rss` or `.json`)."""
        raw_url = (url or "").strip()
        if not raw_url:
            return []

        parsed = urlparse(raw_url)
        path = (parsed.path or "").rstrip("/")
        feed_url = raw_url
        if not path.endswith((".rss", ".json", ".xml")):
            m_user = re.match(r"^/(?:user|u)/([^/]+)(?:/submitted)?$", path, re.I)
            if m_user:
                scheme = parsed.scheme or "https"
                netloc = parsed.netloc or "www.reddit.com"
                feed_url = f"{scheme}://{netloc}/user/{m_user.group(1)}/submitted.rss"

        try:
            resp = _http_get(feed_url)
            if resp.status_code != 200:
                return []
        except Exception as exc:
            logger.warning(f"Reddit feed fetch failed for {feed_url}: {exc}")
            return []

        text_payload = (resp.text or "").strip()
        posts: List[str] = []
        if feed_url.lower().endswith(".json") or text_payload.startswith(("{", "[")):
            try:
                json_obj = resp.json() if not text_payload else json.loads(text_payload)
                posts = cls._parse_reddit_json_payload(json_obj, max_items=max_items)
            except Exception as exc:
                logger.warning(f"Failed parsing Reddit JSON from {feed_url}: {exc}")
                return []
        else:
            _, feed_entries = _parse_xml_feed(text_payload)
            for entry in feed_entries[: max(1, int(max_items))]:
                title = clean_text(str(entry.get("title") or ""))
                raw_html = ""
                contents = entry.get("content")
                if isinstance(contents, list) and contents and isinstance(contents[0], dict):
                    raw_html = str(contents[0].get("value") or "")
                if not raw_html:
                    raw_html = str(entry.get("summary") or "")
                soup = BeautifulSoup(raw_html, "html.parser")
                for a_tag in soup.find_all("a"):
                    if a_tag.get_text(strip=True).lower() in ("[link]", "[comments]"):
                        a_tag.decompose()
                body_txt = clean_text(soup.get_text(separator="\n"))
                body_txt = re.sub(r"\bsubmitted by\s+/u/\S+.*$", "", body_txt, flags=re.I | re.M).strip()
                combined = "\n".join(p for p in (title, body_txt) if p and p != title).strip()
                if title and not combined.startswith(title):
                    combined = f"{title}\n{combined}".strip()
                elif not combined:
                    combined = title
                if not combined:
                    continue
                pub = str(entry.get("published") or entry.get("updated") or "").strip()
                posts.append(f"[{pub}] {combined}" if pub else combined)

        return cls._save_social_posts(
            posts=posts,
            platform="reddit",
            source_identifier=feed_url,
            title=f"Reddit Public Feed ({feed_url})",
            target_name=target_name,
            raw_data_dir=raw_data_dir,
            account_id=account_id,
            authorship=authorship,
            source_url=feed_url,
        )

    @classmethod
    def ingest_reddit_export(
        cls,
        file_path: Path | str,
        target_name: str,
        raw_data_dir: Path,
        *,
        account_id: Optional[str] = None,
        authorship: str = "self",
    ) -> List[Dict[str, Any]]:
        """Parse local Reddit JSON or GDPR CSV (`posts.csv` / `comments.csv`) export."""
        path = Path(file_path)
        posts: List[str] = []
        if path.suffix.lower() == ".csv":
            raw_csv = path.read_text(encoding="utf-8-sig", errors="replace")
            for row in csv.DictReader(io.StringIO(raw_csv)):
                norm = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k is not None and v is not None}
                title = norm.get("title") or ""
                body = norm.get("body") or norm.get("selftext") or norm.get("text") or ""
                if body in ("[removed]", "[deleted]"):
                    body = ""
                combined = "\n".join(p for p in (title, body) if p).strip()
                if not combined:
                    continue
                dt_str = norm.get("date") or norm.get("created_utc") or ""
                posts.append(f"[{dt_str}] {combined}" if dt_str else combined)
        else:
            payload = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
            posts = cls._parse_reddit_json_payload(payload, max_items=500)

        return cls._save_social_posts(
            posts=posts,
            platform="reddit",
            source_identifier=path.name,
            title=f"Reddit Export ({path.name})",
            target_name=target_name,
            raw_data_dir=raw_data_dir,
            account_id=account_id,
            authorship=authorship,
        )

    @classmethod
    def ingest_export_file(
        cls,
        file_path: Path | str,
        target_name: str,
        raw_data_dir: Path,
        *,
        platform: str = "auto",
        account_id: Optional[str] = None,
        authorship: str = "self",
    ) -> List[Dict[str, Any]]:
        """Auto-detect and ingest official social media export files."""
        path = Path(file_path)
        name_low = path.name.lower()
        plat_low = (platform or "auto").strip().lower()
        if plat_low in ("x", "x.com", "twitter.com"):
            plat_low = "twitter"
        elif plat_low == "ig":
            plat_low = "instagram"

        if plat_low == "twitter" or name_low in ("tweets.js", "tweet.js") or name_low.endswith("_tweets.js"):
            return cls.ingest_twitter_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
        if plat_low == "instagram" or re.match(r"^posts_\d+\.json$", name_low):
            return cls.ingest_instagram_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
        if plat_low == "linkedin" or name_low == "shares.csv":
            return cls.ingest_linkedin_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
        if plat_low == "tiktok" or name_low == "user_data.json":
            return cls.ingest_tiktok_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
        if plat_low == "reddit" or "reddit" in name_low:
            return cls.ingest_reddit_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)

        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
            if isinstance(data, dict) and any(k in data for k in ("Video", "Post")):
                return cls.ingest_tiktok_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
            if isinstance(data, dict) and isinstance(data.get("data"), dict) and "children" in data["data"]:
                return cls.ingest_reddit_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
            if isinstance(data, list) and data and isinstance(data[0], dict):
                first = data[0]
                if "tweet" in first or "full_text" in first:
                    return cls.ingest_twitter_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
                if "media" in first or "creation_timestamp" in first:
                    return cls.ingest_instagram_export(path, target_name, raw_data_dir, account_id=account_id, authorship=authorship)
            extracted = SocialContextIngestor._extract_json_social_posts(data, target_name=target_name)
            return cls._save_social_posts(
                posts=extracted,
                platform="other_social",
                source_identifier=path.name,
                title=f"Social Export ({path.name})",
                target_name=target_name,
                raw_data_dir=raw_data_dir,
                account_id=account_id,
                authorship=authorship,
            )

        raw_txt = path.read_text(encoding="utf-8-sig", errors="replace")
        return cls._save_social_posts(
            posts=[raw_txt],
            platform=plat_low if plat_low != "auto" else "other_social",
            source_identifier=path.name,
            title=f"Social Text ({path.name})",
            target_name=target_name,
            raw_data_dir=raw_data_dir,
            account_id=account_id,
            authorship=authorship,
        )


# ======================================================================
# 5. Unified Multi-Platform Adapter Hub
# ======================================================================


class MultiPlatformAdapterHub:
    """Unified ingestion router for URLs, verified linked accounts, and local official data exports."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.blog_adapter = BlogFeedAdapter()
        self.youtube_adapter = YouTubeAdapter()
        self.spotify_adapter = SpotifyAdapter(target_name, target_dirs)
        self.social_adapter = SocialMediaAdapter()

    @staticmethod
    def _infer_url_platform(url: str, explicit_platform: str = "auto") -> str:
        plat = (explicit_platform or "auto").strip().lower()
        aliases = {
            "x": "twitter",
            "x.com": "twitter",
            "twitter.com": "twitter",
            "yt": "youtube",
            "youtu.be": "youtube",
            "ig": "instagram",
            "feed": "rss",
            "atom": "rss",
            "dev.to": "devto",
        }
        if plat and plat != "auto":
            return aliases.get(plat, plat)

        low = (url or "").strip().lower()
        if low.startswith("spotify:") or "spotify.com" in low:
            return "spotify"
        parsed = urlparse(low)
        host = parsed.netloc
        if "youtube.com" in host or "youtu.be" in host:
            return "youtube"
        if "reddit.com" in host or "redd.it" in host:
            return "reddit"
        if "substack.com" in host:
            return "substack"
        if "medium.com" in host:
            return "medium"
        if "instagram.com" in host:
            return "instagram"
        if "twitter.com" in host or "x.com" in host:
            return "twitter"
        if "linkedin.com" in host:
            return "linkedin"
        if "tiktok.com" in host:
            return "tiktok"
        return "blog"

    def _resolve_linked_account_id(self, url: str, platform: str, account_id: Optional[str]) -> Optional[str]:
        if account_id:
            return account_id
        vault_dir = getattr(self.dirs, "vault_dir", None)
        if not vault_dir or not (Path(vault_dir) / "linked_accounts.json").exists():
            return None
        try:
            from who.harvest.account_registry import AccountRegistry

            matched, acc = AccountRegistry(self.target_name, self.dirs).is_verified_target_account(url, platform=platform)
            if matched and isinstance(acc, dict):
                return str(acc.get("account_id") or "") or None
        except Exception as exc:
            logger.debug(f"Linked account auto-lookup skipped: {exc}")
        return None

    def ingest_url(
        self,
        url: str,
        *,
        platform: str = "auto",
        account_id: Optional[str] = None,
        authorship: str = "self",
        max_items: int = 10,
    ) -> List[Dict[str, Any]]:
        """Route a public URL to the appropriate provenance-safe adapter."""
        raw_url = (url or "").strip()
        if not raw_url:
            return []

        resolved_plat = self._infer_url_platform(raw_url, platform)
        eff_account_id = self._resolve_linked_account_id(raw_url, resolved_plat, account_id)

        if resolved_plat == "youtube":
            return self.youtube_adapter.ingest_youtube_url(
                raw_url,
                self.target_name,
                self.dirs.raw_data_dir,
                account_id=eff_account_id,
                authorship=authorship,
                max_videos=max_items,
            )
        if resolved_plat == "spotify":
            rec = self.spotify_adapter.ingest_playlist_url(raw_url, account_id=eff_account_id)
            return [rec] if rec else []
        if resolved_plat == "reddit":
            return self.social_adapter.ingest_reddit_url(
                raw_url,
                self.target_name,
                self.dirs.raw_data_dir,
                account_id=eff_account_id,
                authorship=authorship,
                max_items=max_items,
            )
        if resolved_plat in ("blog", "rss", "substack", "medium", "devto", "github", "gitlab"):
            return self.blog_adapter.ingest_blog(
                raw_url,
                self.target_name,
                self.dirs.raw_data_dir,
                account_id=eff_account_id,
                authorship=authorship,
                max_entries=max_items,
            )

        logger.warning(
            f"Platform '{resolved_plat}' requires an official user data export rather than login-walled URL scraping: {raw_url}"
        )
        return []

    def sync_linked_account(self, account: Dict[str, Any], *, max_items: int = 10) -> List[Dict[str, Any]]:
        """Sync public feeds/playlists for a verified linked account record."""
        if not isinstance(account, dict) or account.get("status") == "revoked":
            return []

        platform = str(account.get("platform") or "auto").strip().lower()
        raw_url = str(account.get("url") or "").strip()
        handle = str(account.get("handle") or "").strip().lstrip("@")
        account_id = str(account.get("account_id") or "").strip() or None
        authorship = str(account.get("authorship") or "self").strip()

        if not raw_url.lower().startswith(("http://", "https://", "spotify:")):
            if platform == "reddit" and (handle or raw_url):
                slug = (handle or raw_url).lstrip("@").split("/")[-1]
                raw_url = f"https://www.reddit.com/user/{slug}/submitted.rss"
            else:
                return []

        records = self.ingest_url(
            raw_url,
            platform=platform,
            account_id=account_id,
            authorship=authorship,
            max_items=max_items,
        )
        if account_id and getattr(self.dirs, "vault_dir", None):
            reg_path = Path(self.dirs.vault_dir) / "linked_accounts.json"
            if reg_path.exists():
                try:
                    from who.harvest.account_registry import AccountRegistry

                    AccountRegistry(self.target_name, self.dirs).mark_synced(account_id, items_ingested=len(records))
                except Exception as exc:
                    logger.debug(f"Could not update sync counter for {account_id}: {exc}")
        return records

    def ingest_export_path(
        self,
        path: Path | str,
        *,
        platform: str = "auto",
        account_id: Optional[str] = None,
        authorship: str = "self",
    ) -> List[Dict[str, Any]]:
        """Ingest a single official export file or recursively scan an export directory."""
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"Export path not found: {root}")

        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        records: List[Dict[str, Any]] = []
        for fpath in files:
            records.extend(
                self._ingest_single_export_file(
                    fpath,
                    platform=platform,
                    account_id=account_id,
                    authorship=authorship,
                )
            )
        return records

    def _ingest_single_export_file(
        self,
        fpath: Path,
        *,
        platform: str,
        account_id: Optional[str],
        authorship: str,
    ) -> List[Dict[str, Any]]:
        ext = fpath.suffix.lower()
        name_low = fpath.name.lower()
        plat_low = (platform or "auto").strip().lower()

        # 1. YouTube caption files (.vtt, .srt, .json3)
        if ext in (".vtt", ".srt", ".json3") or (
            plat_low in ("youtube", "yt") and ext in (".vtt", ".srt", ".json3", ".txt")
        ):
            raw_cap = fpath.read_text(encoding="utf-8-sig", errors="replace")
            m_bracket = re.search(r"\[([A-Za-z0-9_-]{6,20})\]", fpath.stem)
            vid = m_bracket.group(1) if m_bracket else sanitize_slug(fpath.stem.split(".")[0])[:24]
            rec = self.youtube_adapter.ingest_youtube_transcript(
                raw_cap,
                video_id=vid,
                title=fpath.stem,
                channel_name="",
                source_url=fpath.name,
                target_name=self.target_name,
                raw_data_dir=self.dirs.raw_data_dir,
                account_id=account_id,
                authorship=authorship,
            )
            return [rec]

        # 2. Explicit social export filenames
        if (
            name_low in ("tweets.js", "tweet.js")
            or name_low.endswith("_tweets.js")
            or (plat_low in ("twitter", "x") and ext in (".js", ".json", ".txt"))
        ):
            return self.social_adapter.ingest_twitter_export(
                fpath, self.target_name, self.dirs.raw_data_dir, account_id=account_id, authorship=authorship
            ) if ext in (".js", ".json") else self.social_adapter.ingest_export_file(
                fpath, self.target_name, self.dirs.raw_data_dir, platform="twitter", account_id=account_id, authorship=authorship
            )
        if re.match(r"^posts_\d+\.json$", name_low) or (plat_low in ("instagram", "ig") and ext == ".json"):
            return self.social_adapter.ingest_instagram_export(
                fpath, self.target_name, self.dirs.raw_data_dir, account_id=account_id, authorship=authorship
            )
        if name_low == "shares.csv" or (plat_low == "linkedin" and ext == ".csv"):
            return self.social_adapter.ingest_linkedin_export(
                fpath, self.target_name, self.dirs.raw_data_dir, account_id=account_id, authorship=authorship
            )
        if name_low == "user_data.json" or (plat_low == "tiktok" and ext == ".json"):
            return self.social_adapter.ingest_tiktok_export(
                fpath, self.target_name, self.dirs.raw_data_dir, account_id=account_id, authorship=authorship
            )

        # 3. Spotify StreamingHistory / Exportify CSV / JSON / playlist TXT
        if ext in (".json", ".csv", ".txt") and (
            plat_low == "spotify"
            or any(k in name_low for k in ("streaminghistory", "streaming_history", "endsong", "spotify", "exportify"))
        ):
            sp_rec = self.spotify_adapter.ingest_export_file(fpath, account_id=account_id)
            return [sp_rec] if sp_rec else []

        if ext == ".csv":
            header_line = fpath.read_text(encoding="utf-8-sig", errors="replace").splitlines()[:1]
            hdr_low = (header_line[0] if header_line else "").lower()
            if "sharecommentary" in hdr_low:
                return self.social_adapter.ingest_linkedin_export(
                    fpath, self.target_name, self.dirs.raw_data_dir, account_id=account_id, authorship=authorship
                )
            if "selftext" in hdr_low or ("body" in hdr_low and "subreddit" in hdr_low):
                return self.social_adapter.ingest_reddit_export(
                    fpath, self.target_name, self.dirs.raw_data_dir, account_id=account_id, authorship=authorship
                )
            sp_rec = self.spotify_adapter.ingest_export_file(fpath, account_id=account_id)
            return [sp_rec] if sp_rec else []

        if ext == ".json":
            try:
                parsed = json.loads(fpath.read_text(encoding="utf-8-sig", errors="replace"))
            except Exception:
                return []
            if self.spotify_adapter.is_streaming_history_data(parsed, fpath.name) or SocialContextIngestor._looks_like_spotify_json(parsed):
                sp_rec = self.spotify_adapter.ingest_export_file(fpath, account_id=account_id)
                return [sp_rec] if sp_rec else []
            return self.social_adapter.ingest_export_file(
                fpath, self.target_name, self.dirs.raw_data_dir, platform=platform, account_id=account_id, authorship=authorship
            )

        if ext in (".txt", ".md"):
            return self.social_adapter.ingest_export_file(
                fpath, self.target_name, self.dirs.raw_data_dir, platform=platform, account_id=account_id, authorship=authorship
            )
        return []
