"""
Document ingestor for who?? using Docling.
Converts PDFs, DOCX, PPTX, and HTML into structured, normalized Markdown.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from who.utils.line_wrap import join_wrapped_lines
from who.utils.local_files import raw_file_for, read_local_text, source_origin
from who.utils.logger import get_logger
from who.utils.provenance import (
    format_provenance_markdown,
    normalize_authorship_mode,
    segment_passages_with_provenance,
)
from who.utils.text_cleaner import clean_text

logger = get_logger("who.harvest.documents")


class DocumentIngestor:
    """Ingests multi-format office and scientific documents using Docling with fallbacks."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        target_name: Optional[str] = None,
        authorship: str = "auto",
    ):
        self.output_dir = output_dir
        self.target_name = target_name
        self.authorship = normalize_authorship_mode(authorship)

    def ingest_file(
        self,
        file_path: Path | str,
        source_key: Optional[str] = None,
        target_name: Optional[str] = None,
        authorship: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Convert a single PDF, DOCX, PPTX, or text document into structured Markdown."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Target document not found: {path}")

        effective_key = str(source_key or path.name)
        logger.info(f"Ingesting structured document: {effective_key}")
        content_markdown = ""
        doc_type = path.suffix.lower()

        # 1. Attempt deep parsing via Docling
        try:
            from docling.document_converter import DocumentConverter
            converter = DocumentConverter()
            result = converter.convert(str(path))
            content_markdown = result.document.export_to_markdown()
            logger.info(f"Successfully parsed {path.name} via Docling.")
        except Exception as e:
            logger.debug(f"Docling parsing not active or failed ({e}). Attempting native format fallback.")

        # 2. Native fallbacks by file type
        if not content_markdown:
            if doc_type in (".html", ".htm"):
                content_markdown = self._parse_html_fallback(path)
            elif doc_type == ".docx":
                content_markdown = self._parse_docx_fallback(path)
            elif doc_type == ".pdf":
                content_markdown = self._parse_pdf_fallback(path)
            elif doc_type == ".pptx":
                content_markdown = self._parse_pptx_fallback(path)
            else:
                content_markdown = read_local_text(path)[0]
            if doc_type not in (".html", ".htm", ".docx", ".pptx"):
                # A page breaks its lines anywhere, also inside a word. Passages need whole sentences.
                content_markdown = join_wrapped_lines(content_markdown)

        clean_md = clean_text(content_markdown) if content_markdown.strip() else ""
        eff_target = target_name if target_name is not None else self.target_name
        eff_authorship = normalize_authorship_mode(authorship if authorship is not None else self.authorship)
        effective_saved_mode = "unknown" if eff_authorship == "auto" else eff_authorship
        passages = (
            segment_passages_with_provenance(
                clean_md,
                target_name=eff_target,
                authorship=effective_saved_mode,
                source_id=effective_key,
                trust_internal_tags=False,
                unmarked_prose_default="unknown",
            )
            if clean_md
            else []
        )
        target_passages = [p for p in passages if p.get("speaker") == "TARGET_PRIMARY"]
        excluded_passages = [
            p for p in passages if p.get("speaker") not in ("TARGET_PRIMARY", "STRUCTURAL_HEADING")
        ]

        if not clean_md:
            doc_speaker = "ATTRIBUTION_UNKNOWN"
        elif effective_saved_mode == "third_party":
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

        record = {
            "file_name": path.name,
            "source_key": effective_key,
            "source_path": str(path.absolute()),
            "doc_type": doc_type,
            "content": clean_md,
            "source_type": f"document_{doc_type.lstrip('.')}",
            "authorship_mode": effective_saved_mode,
            "speaker": doc_speaker,
            "passages": passages,
            "target_passages": target_passages,
            "excluded_passages": excluded_passages,
            "target_passages_count": len(target_passages),
            "context_passages_count": len(excluded_passages),
            "status": "OK" if clean_md else "EXTRACTION_FAILED",
        }

        if self.output_dir and clean_md:
            self._save_record(record, effective_key)
        elif not clean_md:
            logger.warning(f"Extraction yielded no text for '{effective_key}'; skipping save without placeholder text.")

        return record

    def ingest_directory(self, docs_dir: Path | str) -> List[Dict[str, Any]]:
        """Scan and ingest all supported document files within a directory."""
        directory = Path(docs_dir)
        if not directory.exists() or not directory.is_dir():
            logger.warning(f"Docs directory does not exist: {docs_dir}")
            return []

        supported_exts = {".pdf", ".docx", ".pptx", ".txt", ".md", ".html", ".htm"}
        results = []
        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in supported_exts:
                try:
                    rel_key = file_path.relative_to(directory).as_posix()
                    res = self.ingest_file(file_path, source_key=rel_key)
                    results.append(res)
                except Exception as e:
                    logger.error(f"Failed to ingest document {file_path}: {e}")
        return results

    def _parse_docx_fallback(self, path: Path) -> str:
        """Fallback DOCX parser using zipfile xml extraction."""
        import xml.etree.ElementTree as ET
        import zipfile
        try:
            with zipfile.ZipFile(path) as z:
                xml_content = z.read("word/document.xml")
                root = ET.fromstring(xml_content)
                ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                paragraphs = []
                for p in root.findall(".//w:p", ns):
                    texts = [node.text for node in p.findall(".//w:t", ns) if node.text]
                    if texts:
                        paragraphs.append("".join(texts))
                return f"# {path.stem}\n\n" + "\n\n".join(paragraphs) if paragraphs else ""
        except Exception as e:
            logger.debug(f"DOCX fallback extraction error: {e}")
            return ""

    def _parse_html_fallback(self, path: Path) -> str:
        """Fallback HTML parser stripping scripts/styles/navigation and keeping readable text."""
        try:
            from bs4 import BeautifulSoup
            raw_html = read_local_text(path, html=True)[0]
            soup = BeautifulSoup(raw_html, "html.parser")
            for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title and soup.title.string else path.stem
            blocks = [
                el.get_text(" ", strip=True)
                for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"])
                if el.get_text(" ", strip=True)
            ]
            if not blocks:
                body_text = soup.get_text("\n", strip=True)
                return f"# {title}\n\n{body_text}" if body_text else ""
            return f"# {title}\n\n" + "\n\n".join(blocks)
        except Exception as e:
            logger.debug(f"HTML fallback extraction error: {e}")
            return ""

    def _parse_pdf_fallback(self, path: Path) -> str:
        """Fallback PDF parser using pypdf/pymupdf or filtered uncompressed stream text extraction."""
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            joined = "\n\n---\n\n".join(p for p in pages if p.strip())
            return f"# {path.stem}\n\n{joined}" if joined else ""
        except Exception:
            # Filtered binary text scrape fallback (never emit PDF metadata like /Producer)
            try:
                import re
                with open(path, "rb") as f:
                    raw = f.read().decode("latin1", errors="ignore")
                stripped = re.sub(
                    r"/(?:Producer|Creator|Author|CreationDate|ModDate|Title|Subject|Keywords|Trapped)\s*\([^)]*\)",
                    " ",
                    raw,
                    flags=re.IGNORECASE,
                )
                meta_markers = ("adobe", "indesign", "acrobat", "pdfium", "quartz", "microsoft word", "libreoffice")
                candidates: List[str] = []
                for m in re.findall(r"\(([\w\s.,;:!?-]{4,})\)", stripped):
                    low = m.strip().lower()
                    if low.startswith("d:") or any(k in low for k in meta_markers):
                        continue
                    candidates.append(m.strip())
                joined = " ".join(candidates).strip()
                alpha_words = re.findall(r"[A-Za-z]{3,}", joined)
                return f"# {path.stem}\n\n{joined}" if len(alpha_words) >= 3 else ""
            except Exception as e:
                logger.debug(f"PDF fallback extraction error: {e}")
                return ""

    def _parse_pptx_fallback(self, path: Path) -> str:
        """Fallback PPTX parser using zipfile xml extraction."""
        import xml.etree.ElementTree as ET
        import zipfile
        try:
            with zipfile.ZipFile(path) as z:
                slides_text = []
                slide_files = sorted([n for n in z.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")])
                for sf in slide_files:
                    xml_content = z.read(sf)
                    root = ET.fromstring(xml_content)
                    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
                    texts = [node.text for node in root.findall(".//a:t", ns) if node.text]
                    if texts:
                        slides_text.append("\n".join(texts))
                return f"# Presentation: {path.stem}\n\n" + "\n\n---\n\n".join(slides_text) if slides_text else ""
        except Exception as e:
            logger.debug(f"PPTX fallback extraction error: {e}")
            return ""

    def _save_record(self, record: Dict[str, Any], identifier: str) -> None:
        """Persist ingested document markdown to disk with explicit authorship/speaker provenance."""
        if not self.output_dir:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.md5(identifier.encode()).hexdigest()[:10]
        auth_mode = record.get("authorship_mode", "unknown")
        spk = record.get("speaker", "ATTRIBUTION_UNKNOWN")
        passages = record.get("passages") or []
        if spk != "TARGET_PRIMARY" and passages:
            body_out = format_provenance_markdown(passages)
        else:
            body_out = record.get("content", "")
        origin = source_origin(record["source_path"])
        out_path = raw_file_for(self.output_dir, f"doc_{h}_{Path(identifier).stem}.md", origin, body_out)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(
                f"---\nwho_provenance: trusted_v1\nfile_name: {record.get('file_name')}\n"
                f"source_origin: {origin}\n"
                f"source_type: {record.get('source_type')}\n"
                f"authorship_mode: {auth_mode}\n"
                f"speaker: {spk}\n---\n\n"
            )
            f.write(body_out)
