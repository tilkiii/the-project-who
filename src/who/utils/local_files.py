"""
Reading the user's own text files, and choosing where an imported file is stored in raw_data/.
"""

from __future__ import annotations

import codecs
import hashlib
import os
import re
from pathlib import Path
from typing import List, Optional, Set, Tuple

from who.utils.logger import get_logger
from who.utils.provenance import parse_yaml_frontmatter_and_body

logger = get_logger("who.utils.local_files")

_LOST = "\ufffd"

# The UTF-32 mark starts with the UTF-16 one, so it comes first.
_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
_META_CHARSET_RE = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([\w.:-]+)", re.IGNORECASE)
# As in browsers: pages that declare the ISO name use the Windows characters.
_WEB_NAMES = {
    "iso-8859-9": "cp1254",
    "latin5": "cp1254",
    "iso-8859-1": "cp1252",
    "latin1": "cp1252",
    "us-ascii": "cp1252",
}


def _utf16_without_bom(data: bytes) -> Optional[str]:
    """UTF-16 stores mostly Latin text with a NUL in every second byte; other text files contain no NUL."""
    sample = data[:4096]
    half = len(sample) // 2
    if not half:
        return None
    even, odd = sample[0::2].count(0) / half, sample[1::2].count(0) / half
    if odd > 0.4 and even < 0.05:
        return "utf-16-le"
    if even > 0.4 and odd < 0.05:
        return "utf-16-be"
    return None


def decode_text(data: bytes, html: bool = False) -> Tuple[str, str]:
    """
    Text and encoding of a file's bytes. Characters that cannot be read become U+FFFD.

    UTF-16 is looked for before UTF-8, because UTF-16 text without a mark is often valid UTF-8 full of NULs.
    """
    for bom, name in _BOMS:
        if data.startswith(bom):
            return data.decode(name, errors="replace"), name
    if name := _utf16_without_bom(data):
        return data.decode(name, errors="replace"), name
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    if html and (declared := _META_CHARSET_RE.search(data[:4096])):
        name = declared.group(1).decode("ascii").lower()
        try:
            return data.decode(_WEB_NAMES.get(name, name)), _WEB_NAMES.get(name, name)
        except (LookupError, UnicodeDecodeError):
            pass
    # A UTF-8 file with a few damaged bytes stays UTF-8: read as cp1254, every accented letter would turn into two.
    text = data.decode("utf-8", errors="replace")
    if sum(ch > "\x7f" and ch != _LOST for ch in text) > text.count(_LOST):
        return text, "utf-8"
    return data.decode("cp1254", errors="replace"), "cp1254"


def read_local_text(path: Path | str, html: bool = False, quiet: bool = False) -> Tuple[str, str]:
    """Read a text file the user supplied; returns (text, encoding) and says so when it was not clean UTF-8."""
    path = Path(path)
    text, encoding = decode_text(path.read_bytes(), html=html)
    if not quiet:
        if encoding not in ("utf-8", "utf-8-sig"):
            logger.warning(
                f"'{path.name}' is not UTF-8; read as {encoding}. If letters look wrong, save it as UTF-8 and harvest again."
            )
        if lost := text.count(_LOST):
            logger.warning(f"'{path.name}': {lost} character(s) could not be read.")
    return text.replace("\r\n", "\n").replace("\r", "\n"), encoding


def source_origin(path: Path | str) -> str:
    """A hash that tells two files with the same name apart. The path itself is not stored: it can hold a user name."""
    return hashlib.sha256(os.path.normcase(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]


_LABEL_RE = re.compile(r"\[(?:[A-Z]+_)+[A-Z]+\]:\s*")


def _lines(text: str) -> Set[str]:
    """The lines of a stored source without speaker labels, so that a corrected label is no new content."""
    _, body, _ = parse_yaml_frontmatter_and_body(text)
    cleaned = (" ".join(_LABEL_RE.sub("", line, count=1).split()) for line in body.splitlines())
    return {line for line in cleaned if line}


def _contains(new: Set[str], old: Set[str]) -> bool:
    """True when nothing of the old text gets lost. Unreadable characters of an earlier import match any character."""
    for line in old - new:
        if _LOST not in line:
            return False
        pattern = re.compile(".{1,2}".join(re.escape(part) for part in line.split(_LOST)))
        if not any(pattern.fullmatch(candidate) for candidate in new):
            return False
    return True


def raw_file_for(output_dir: Path, file_name: str, origin: str, body: str) -> Path:
    """
    Where to store an imported file in raw_data/.

    The same file again, or a text that contains everything the stored one has, replaces the stored one.
    A different text from another place gets its own name.
    """
    output_dir = Path(output_dir)
    stem, suffix = os.path.splitext(file_name)
    own_name = output_dir / f"{stem}_{origin[:8]}{suffix}"
    name_re = re.compile(re.escape(stem) + r"(?:_[0-9a-f]{8})?" + re.escape(suffix))
    stored: List[Tuple[Path, str, Set[str]]] = []
    for path in sorted(output_dir.iterdir()) if output_dir.exists() else []:
        if name_re.fullmatch(path.name):
            text = path.read_text(encoding="utf-8", errors="replace")
            stored.append((path, parse_yaml_frontmatter_and_body(text)[0].get("source_origin", ""), _lines(text)))
    for path, stored_origin, _ in stored:
        if stored_origin == origin:
            return path
    new = _lines(body)
    for path, _, old in stored:
        if _contains(new, old):
            return path
    if not stored:
        return output_dir / file_name
    logger.warning(
        f"raw_data/ already has a different text under this file name; both are kept. New: {own_name.name}. "
        f'If it replaces an older version, remove that one with: who-twin revoke-source --file-name "{stored[0][0].name}"'
    )
    return own_name
