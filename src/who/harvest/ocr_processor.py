"""
OCR processor for who?? using PaddleOCR or pytesseract.
Extracts real text from screenshots, presentation slides, and scans without fabricating placeholders.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from who.utils.local_files import raw_file_for, source_origin
from who.utils.logger import get_logger
from who.utils.provenance import normalize_authorship_mode
from who.utils.text_cleaner import clean_text

logger = get_logger("who.harvest.ocr")


class OCRProcessor:
    """Extracts text from visual documents, infographics, and slides using PaddleOCR or pytesseract."""

    def __init__(self, output_dir: Optional[Path] = None, lang: str = "en", authorship: str = "unknown"):
        self.output_dir = output_dir
        self.lang = lang
        self.authorship = normalize_authorship_mode(authorship)
        self._ocr_engine = None

    def _get_engine(self) -> Any:
        if self._ocr_engine is None:
            try:
                from paddleocr import PaddleOCR
                self._ocr_engine = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
            except Exception as e:
                logger.debug(f"PaddleOCR initialization deferred or unavailable ({e}).")
        return self._ocr_engine

    def extract_text_from_image(self, image_path: Path | str, authorship: Optional[str] = None) -> Dict[str, Any]:
        """Process an image file and return extracted text with layout, genuine engine confidence, and provenance."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found at {path}")

        eff_auth_raw = normalize_authorship_mode(authorship if authorship is not None else self.authorship)
        eff_auth = "unknown" if eff_auth_raw == "auto" else eff_auth_raw
        spk = "TARGET_PRIMARY" if eff_auth == "self" else "ATTRIBUTION_UNKNOWN"

        logger.info(f"Processing OCR for visual asset: {path.name}")
        extracted_lines: List[str] = []
        confidences: List[float] = []
        engine_used = False

        # 1. Attempt PaddleOCR
        engine = self._get_engine()
        if engine is not None:
            engine_used = True
            try:
                result = engine.ocr(str(path), cls=True)
                if result and result[0]:
                    for line in result[0]:
                        text, conf = line[1][0], line[1][1]
                        extracted_lines.append(text)
                        confidences.append(float(conf))
            except Exception as e:
                logger.debug(f"PaddleOCR processing error on {path.name}: {e}")

        # 2. Fallback to pytesseract only if available (never fabricate fixed confidence or placeholder text)
        if not extracted_lines:
            try:
                import pytesseract
                from PIL import Image
                engine_used = True
                img = Image.open(path)
                text = pytesseract.image_to_string(img)
                if text.strip():
                    extracted_lines = [t.strip() for t in text.split("\n") if t.strip()]
                    confidences = []
            except Exception as e:
                logger.debug(f"pytesseract OCR unavailable or skipped for {path.name}: {e}")

        if not engine_used:
            logger.warning(
                f"No OCR engine available (install paddleocr or pytesseract); skipping '{path.name}' without writing placeholder text."
            )
            return {
                "image_name": path.name,
                "source_path": str(path.absolute()),
                "content": "",
                "mean_confidence": 0.0,
                "line_count": 0,
                "ocr_available": False,
                "status": "OCR_ENGINE_UNAVAILABLE",
                "source_type": "ocr_extraction",
                "authorship_mode": eff_auth,
                "speaker": spk,
            }

        if not extracted_lines:
            return {
                "image_name": path.name,
                "source_path": str(path.absolute()),
                "content": "",
                "mean_confidence": 0.0,
                "line_count": 0,
                "ocr_available": True,
                "status": "NO_TEXT_DETECTED",
                "source_type": "ocr_extraction",
                "authorship_mode": eff_auth,
                "speaker": spk,
            }

        mean_confidence: Optional[float] = (
            round(sum(confidences) / len(confidences), 3) if confidences else None
        )
        content_md = f"# OCR Transcription: {path.name}\n\n" + "\n\n".join(extracted_lines)

        record = {
            "image_name": path.name,
            "source_path": str(path.absolute()),
            "content": clean_text(content_md),
            "mean_confidence": mean_confidence,
            "line_count": len(extracted_lines),
            "ocr_available": True,
            "status": "COMPLETED",
            "source_type": "ocr_extraction",
            "authorship_mode": eff_auth,
            "speaker": spk,
        }

        if self.output_dir:
            self._save_record(record, path.name)

        return record

    def process_directory(self, image_dir: Path | str) -> List[Dict[str, Any]]:
        """Process all images in a directory."""
        directory = Path(image_dir)
        if not directory.exists():
            return []

        supported_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
        records = []
        for img in directory.rglob("*"):
            if img.is_file() and img.suffix.lower() in supported_exts:
                try:
                    records.append(self.extract_text_from_image(img))
                except Exception as e:
                    logger.error(f"OCR error on {img}: {e}")
        return records

    def _save_record(self, record: Dict[str, Any], identifier: str) -> None:
        """Persist OCR result to disk."""
        if not self.output_dir:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.md5(identifier.encode()).hexdigest()[:10]
        origin = source_origin(record["source_path"])
        out_path = raw_file_for(self.output_dir, f"ocr_{h}_{Path(identifier).stem}.md", origin, record.get("content", ""))
        conf_val = record.get("mean_confidence")
        conf_str = "null" if conf_val is None else str(conf_val)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(
                f"---\nwho_provenance: trusted_v1\n"
                f"image_name: {record.get('image_name')}\n"
                f"source_origin: {origin}\n"
                f"confidence: {conf_str}\n"
                f"source_type: {record.get('source_type')}\n"
                f"authorship_mode: {record.get('authorship_mode', 'unknown')}\n"
                f"speaker: {record.get('speaker', 'ATTRIBUTION_UNKNOWN')}\n"
                f"---\n\n"
            )
            f.write(record.get("content", ""))
