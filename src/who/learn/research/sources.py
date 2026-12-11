"""Literature source clients (arXiv, PubMed, Semantic Scholar, Crossref)."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List
from urllib.parse import quote_plus

import httpx

from who import __version__
from who.utils.logger import get_logger

logger = get_logger("who.learn.autonomous_researcher")


class LiteratureSourcesMixin:
    """HTTP queries against arXiv, PubMed, Semantic Scholar and Crossref."""

    def _source_error_log(self) -> List[str]:
        log = getattr(self, "source_errors", None)
        if log is None:
            log = []
            self.source_errors = log
        return log

    def _note_source_error(self, repository: str, exc: Exception) -> None:
        """Remember a failed repository query so callers can report it instead of hiding it."""
        msg = f"{repository}: {type(exc).__name__}: {exc}"
        self._source_error_log().append(msg)
        logger.warning(f"Literature query failed - {msg}")

    def _note_http_status(self, repository: str, resp: Any) -> None:
        code = getattr(resp, "status_code", None)
        if code is not None and code != 200:
            msg = f"{repository}: HTTP {code}"
            self._source_error_log().append(msg)
            logger.warning(f"Literature query failed - {msg}")

    def query_arxiv(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Query arXiv API via HTTPS with automatic redirect handling."""
        papers: List[Dict[str, Any]] = []
        try:
            url = f"https://export.arxiv.org/api/query?search_query=all:{quote_plus(query)}&start=0&max_results={max_results}"
            with httpx.Client(timeout=5.0, follow_redirects=True) as client:
                resp = client.get(url)
                self._note_http_status("arXiv", resp)
                if resp.status_code == 200:
                    root = ET.fromstring(resp.text)
                    ns = {"atom": "http://www.w3.org/2005/Atom"}
                    for entry in root.findall("atom:entry", ns):
                        title_el = entry.find("atom:title", ns)
                        summary_el = entry.find("atom:summary", ns)
                        id_el = entry.find("atom:id", ns)
                        pub_el = entry.find("atom:published", ns)

                        title = title_el.text.strip().replace("\n", " ") if title_el is not None and title_el.text else "Untitled"
                        summary = summary_el.text.strip().replace("\n", " ") if summary_el is not None and summary_el.text else ""
                        paper_url = id_el.text if id_el is not None and id_el.text else ""
                        pub_year = pub_el.text[:4] if pub_el is not None and pub_el.text else "2024"
                        authors: List[str] = []
                        for author_el in entry.findall("atom:author", ns):
                            name_el = author_el.find("atom:name", ns)
                            if name_el is not None and name_el.text and name_el.text.strip():
                                authors.append(name_el.text.strip())

                        # Extract clean arxiv identifier for DOI mapping
                        arxiv_id = paper_url.split("/abs/")[-1] if "/abs/" in paper_url else paper_url

                        papers.append({
                            "title": title,
                            "authors": authors,
                            "year": pub_year,
                            "doi_or_url": paper_url,
                            "doi": f"arXiv:{arxiv_id}",
                            "abstract": summary,
                            "repository": "arXiv",
                            "citation_count": None,
                            "query_matched": query,
                        })
        except Exception as e:
            logger.debug(f"arXiv API query notice: {e}")
            self._note_source_error("arXiv", e)
        return papers

    def query_pubmed(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Query NCBI PubMed E-utilities for peer-reviewed clinical and behavioral studies."""
        papers: List[Dict[str, Any]] = []
        try:
            with httpx.Client(timeout=5.0, follow_redirects=True) as client:
                # 1. ESearch for PMIDs
                esearch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={quote_plus(query)}&retmode=json&retmax={max_results}"
                resp = client.get(esearch_url)
                self._note_http_status("PubMed", resp)
                if resp.status_code == 200:
                    id_list = resp.json().get("esearchresult", {}).get("idlist", [])
                    if id_list:
                        # 2. EFetch for XML abstract & metadata
                        efetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={','.join(id_list)}&retmode=xml"
                        xml_resp = client.get(efetch_url)
                        self._note_http_status("PubMed", xml_resp)
                        if xml_resp.status_code == 200:
                            root = ET.fromstring(xml_resp.text)
                            for article in root.findall(".//PubmedArticle"):
                                title_el = article.find(".//ArticleTitle")
                                abstract_el = article.find(".//AbstractText")
                                pmid_el = article.find(".//PMID")
                                doi_el = article.find('.//ArticleId[@IdType="doi"]')
                                pubdate_el = article.find(".//JournalIssue/PubDate/Year")

                                authors: List[str] = []
                                for a_el in article.findall(".//AuthorList/Author"):
                                    coll = a_el.find("CollectiveName")
                                    if coll is not None and coll.text and coll.text.strip():
                                        authors.append(coll.text.strip())
                                        continue
                                    fore = (a_el.findtext("ForeName") or "").strip()
                                    last = (a_el.findtext("LastName") or "").strip()
                                    full = f"{fore} {last}".strip()
                                    if full:
                                        authors.append(full)

                                pmid = pmid_el.text if pmid_el is not None else ""
                                title = title_el.text if title_el is not None and title_el.text else "PubMed Study"
                                abstract = abstract_el.text if abstract_el is not None and abstract_el.text else "Peer-reviewed biomedical and behavioral assessment index."
                                year = pubdate_el.text if pubdate_el is not None else "2024"
                                doi_str = f"DOI:{doi_el.text}" if (doi_el is not None and doi_el.text) else (f"PMID:{pmid}" if pmid else "")
                                doi_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else (f"https://doi.org/{doi_el.text}" if doi_el is not None and doi_el.text else "")

                                papers.append({
                                    "title": title,
                                    "authors": authors,
                                    "year": year,
                                    "doi_or_url": doi_url or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""),
                                    "doi": doi_str,
                                    "abstract": abstract,
                                    "repository": "PubMed",
                                    "citation_count": None,
                                    "query_matched": query,
                                })
        except Exception as e:
            logger.debug(f"PubMed API query notice: {e}")
            self._note_source_error("PubMed", e)
        return papers

    def query_semantic_scholar(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Query Semantic Scholar Graph API for academic citations and abstracts."""
        papers: List[Dict[str, Any]] = []
        try:
            url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={quote_plus(query)}&limit={max_results}&fields=title,abstract,year,citationCount,externalIds,url,authors"
            headers = {"User-Agent": f"who-academic-agent/{__version__} (mailto:research@who-osint.org)"}
            api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
            if api_key:
                headers["x-api-key"] = api_key

            with httpx.Client(timeout=5.0, headers=headers) as client:
                resp = client.get(url)
                self._note_http_status("Semantic Scholar", resp)
                if resp.status_code == 200:
                    data = resp.json().get("data", [])
                    for p in data:
                        ext = p.get("externalIds", {}) or {}
                        doi_val = ext.get("DOI") or ext.get("ArXiv") or ext.get("PubMed")
                        doi_str = f"DOI:{doi_val}" if doi_val else ""
                        url_val = p.get("url") or (f"https://doi.org/{doi_val}" if doi_val else "")
                        authors = [
                            str(a.get("name", "")).strip()
                            for a in (p.get("authors") or [])
                            if isinstance(a, dict) and a.get("name")
                        ]

                        papers.append({
                            "title": p.get("title", "Untitled Semantic Scholar Paper"),
                            "authors": authors,
                            "year": str(p.get("year", 2024)),
                            "doi_or_url": url_val,
                            "doi": doi_str,
                            "abstract": p.get("abstract") or "Empirical computational literature record.",
                            "repository": "Semantic Scholar",
                            "citation_count": p.get("citationCount"),
                            "query_matched": query,
                        })
        except Exception as e:
            logger.debug(f"Semantic Scholar API query notice: {e}")
            self._note_source_error("Semantic Scholar", e)
        return papers

    def query_crossref(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Query Crossref API as a resilient open scientific fallback."""
        papers: List[Dict[str, Any]] = []
        try:
            url = f"https://api.crossref.org/works?query={quote_plus(query)}&rows={max_results}&select=DOI,title,abstract,issued,is-referenced-by-count,URL,author"
            with httpx.Client(timeout=5.0, follow_redirects=True) as client:
                resp = client.get(url)
                self._note_http_status("Crossref", resp)
                if resp.status_code == 200:
                    items = resp.json().get("message", {}).get("items", [])
                    for it in items:
                        titles = it.get("title", [])
                        title = titles[0] if titles else "Crossref Academic Record"
                        doi = it.get("DOI", "")
                        year_parts = it.get("issued", {}).get("date-parts", [[2024]])
                        year = str(year_parts[0][0]) if year_parts and year_parts[0] else "2024"
                        citations = it.get("is-referenced-by-count")
                        authors = [
                            f"{a.get('given', '')} {a.get('family', '')}".strip()
                            for a in (it.get("author") or [])
                            if isinstance(a, dict) and (a.get("family") or a.get("given"))
                        ]

                        papers.append({
                            "title": title,
                            "authors": authors,
                            "year": year,
                            "doi_or_url": it.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
                            "doi": f"DOI:{doi}" if doi else "",
                            "abstract": it.get("abstract", "Crossref peer-reviewed published record."),
                            "repository": "Crossref",
                            "citation_count": citations,
                            "query_matched": query,
                        })
        except Exception as e:
            logger.debug(f"Crossref API query notice: {e}")
            self._note_source_error("Crossref", e)
        return papers
