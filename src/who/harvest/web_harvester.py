"""
Web and RSS scraper for who??.
Leverages crawl4ai and feedparser to extract LLM-ready markdown from web articles and feeds.
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from who.utils.logger import get_logger
from who.utils.provenance import (
    format_provenance_markdown,
    normalize_authorship_mode,
    segment_passages_with_provenance,
)
from who.utils.text_cleaner import clean_text

logger = get_logger("who.harvest.web")


class WebHarvester:
    """Harvests web articles, blogs, and RSS feeds into normalized markdown."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        target_name: Optional[str] = None,
        authorship: str = "auto",
    ):
        self.output_dir = output_dir
        self.target_name = target_name
        self.authorship = normalize_authorship_mode(authorship)

    def _build_provenance_fields(self, body: str, source_id: str, authorship_override: Optional[str] = None) -> Dict[str, Any]:
        eff_authorship = normalize_authorship_mode(
            authorship_override if authorship_override is not None else self.authorship
        )
        effective_saved_mode = "unknown" if eff_authorship == "auto" else eff_authorship
        if not body:
            return {
                "authorship_mode": effective_saved_mode,
                "speaker": "THIRD_PARTY_CONTEXT" if effective_saved_mode == "third_party" else "ATTRIBUTION_UNKNOWN",
                "passages": [],
                "target_passages": [],
                "excluded_passages": [],
                "target_passages_count": 0,
                "context_passages_count": 0,
            }
        passages = segment_passages_with_provenance(
            body,
            target_name=self.target_name,
            authorship=effective_saved_mode,
            source_id=source_id,
            trust_internal_tags=False,
            unmarked_prose_default="unknown",
        )
        target_passages = [p for p in passages if p.get("speaker") == "TARGET_PRIMARY"]
        excluded_passages = [
            p for p in passages if p.get("speaker") not in ("TARGET_PRIMARY", "STRUCTURAL_HEADING")
        ]
        if effective_saved_mode == "third_party":
            doc_speaker = "THIRD_PARTY_CONTEXT"
        elif not target_passages:
            if excluded_passages and all(
                p.get("speaker") in ("THIRD_PARTY_NARRATIVE", "REPORTED_SPEECH")
                for p in excluded_passages
            ):
                doc_speaker = "THIRD_PARTY_CONTEXT"
            else:
                doc_speaker = "ATTRIBUTION_UNKNOWN"
        elif excluded_passages and target_passages:
            doc_speaker = "MIXED_DIARIZED"
        else:
            doc_speaker = "TARGET_PRIMARY"
        return {
            "authorship_mode": effective_saved_mode,
            "speaker": doc_speaker,
            "passages": passages,
            "target_passages": target_passages,
            "excluded_passages": excluded_passages,
            "target_passages_count": len(target_passages),
            "context_passages_count": len(excluded_passages),
        }

    async def scrape_url(self, url: str, authorship: Optional[str] = None) -> Dict[str, Any]:
        """Scrape a single URL using crawl4ai with httpx/bs4 fallback."""
        logger.info(f"Scraping web resource: {url}")
        content_markdown = ""
        title = ""

        # Attempt crawl4ai first
        try:
            from crawl4ai import AsyncWebCrawler
            async with AsyncWebCrawler(verbose=False) as crawler:
                result = await crawler.arun(url=url)
                if result and result.markdown:
                    content_markdown = result.markdown
                    title = getattr(result, "title", "") or url
        except Exception as e:
            logger.debug(f"crawl4ai not available or encountered error ({e}), falling back to httpx+BeautifulSoup")

        # Fallback to httpx + BeautifulSoup
        scrape_failed = False
        if not content_markdown:
            try:
                headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                    resp = await client.get(url, headers=headers)
                    if resp.status_code == 200:
                        soup = BeautifulSoup(resp.text, "html.parser")
                        # Strip script and style
                        for s in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                            s.decompose()
                        title = soup.title.string.strip() if soup.title and soup.title.string else url
                        # Extract article or body paragraphs
                        paragraphs = [p.get_text().strip() for p in soup.find_all(["p", "h1", "h2", "h3", "h4", "li"]) if p.get_text().strip()]
                        content_markdown = f"# {title}\n\n" + "\n\n".join(paragraphs) if paragraphs else ""
                    else:
                        scrape_failed = True
                        logger.warning(f"Web scrape returned HTTP {resp.status_code} for {url}; skipping save.")
            except Exception as e:
                scrape_failed = True
                logger.error(f"Failed to scrape URL {url}: {e}")
                content_markdown = ""

        clean_md = "" if scrape_failed else clean_text(content_markdown)
        prov = self._build_provenance_fields(clean_md, url, authorship_override=authorship)
        doc_record = {
            "source_url": url,
            "title": title or url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "content": clean_md,
            "source_type": "web_article",
            "authorship_mode": prov["authorship_mode"],
            "speaker": prov["speaker"],
            "passages": prov["passages"],
            "target_passages": prov["target_passages"],
            "excluded_passages": prov["excluded_passages"],
            "target_passages_count": prov["target_passages_count"],
            "context_passages_count": prov["context_passages_count"],
            "status": "OK" if clean_md and not scrape_failed else "FAILED",
        }

        if self.output_dir and clean_md and not scrape_failed:
            self._save_record(doc_record, url)

        return doc_record

    def parse_rss_feed(self, feed_url: str, max_entries: int = 10, authorship: Optional[str] = None) -> List[Dict[str, Any]]:
        """Parse an RSS or Atom feed using feedparser."""
        logger.info(f"Parsing RSS feed: {feed_url}")
        records = []
        try:
            import feedparser
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:max_entries]:
                title = entry.get("title", "Untitled")
                link = entry.get("link", "")
                summary = entry.get("summary", "") or entry.get("description", "")
                # Clean html tags from summary
                soup = BeautifulSoup(summary, "html.parser")
                clean_body = soup.get_text(separator="\n").strip()
                entry_content = f"# {title}\n\n{clean_body}"
                prov = self._build_provenance_fields(entry_content, link or feed_url, authorship_override=authorship)
                record = {
                    "source_url": link or feed_url,
                    "title": title,
                    "published": entry.get("published") or entry.get("updated") or None,
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "content": entry_content,
                    "source_type": "rss_entry",
                    "authorship_mode": prov["authorship_mode"],
                    "speaker": prov["speaker"],
                    "passages": prov["passages"],
                    "target_passages": prov["target_passages"],
                    "excluded_passages": prov["excluded_passages"],
                    "target_passages_count": prov["target_passages_count"],
                    "context_passages_count": prov["context_passages_count"],
                }
                records.append(record)
                if self.output_dir:
                    self._save_record(record, link or title)
        except Exception as e:
            logger.error(f"Failed to parse RSS feed {feed_url}: {e}")
        return records

    @staticmethod
    def _is_feed_url(url: str) -> bool:
        """Detect explicit RSS/Atom feed endpoints without misclassifying URLs like '/blog/ai-feedback-loops'."""
        parsed = urlparse(url.strip().lower())
        path = parsed.path or ""
        if path.endswith((".xml", ".rss", ".atom")):
            return True
        segments = [seg for seg in path.split("/") if seg]
        if any(seg in ("rss", "feed", "feeds", "atom") for seg in segments):
            return True
        return "format=rss" in (parsed.query or "") or "format=atom" in (parsed.query or "")

    def harvest_urls(self, urls: List[str]) -> List[Dict[str, Any]]:
        """Synchronous wrapper to scrape a batch of URLs."""
        results = []
        for url in urls:
            if self._is_feed_url(url):
                results.extend(self.parse_rss_feed(url))
            else:
                try:
                    res = asyncio.run(self.scrape_url(url))
                    results.append(res)
                except Exception as e:
                    logger.error(f"Async scrape error for {url}: {e}")
        return results

    def _save_record(self, record: Dict[str, Any], identifier: str) -> None:
        """Persist harvested record to disk as markdown with authorship and speaker provenance."""
        if not self.output_dir:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.md5(identifier.encode()).hexdigest()[:10]
        safe_name = f"web_{h}.md"
        out_path = self.output_dir / safe_name
        auth_mode = record.get("authorship_mode", "unknown")
        spk = record.get("speaker", "ATTRIBUTION_UNKNOWN")
        passages = record.get("passages") or []
        if spk != "TARGET_PRIMARY" and passages:
            body_out = format_provenance_markdown(passages)
        else:
            body_out = record.get("content", "")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(
                f"---\nwho_provenance: trusted_v1\nsource_url: {record.get('source_url')}\n"
                f"title: {record.get('title')}\n"
                f"source_type: {record.get('source_type')}\n"
                f"authorship_mode: {auth_mode}\n"
                f"speaker: {spk}\n---\n\n"
            )
            f.write(body_out)
