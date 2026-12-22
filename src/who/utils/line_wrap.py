"""
Put the lines of a wrapped page back together.

PDF pages and old text files break every line at the width of the page, often in the middle of a word. Read line by
line, such a text has no sentences: "the main difficulty was the" and "plot" are two passages. This module finds
out whether a text is wrapped and, if so, joins its lines into the paragraphs they came from.
"""

from __future__ import annotations

import re
from typing import List

_SOFT_HYPHEN_BREAK_RE = re.compile(r"\u00ad[ \t]*\r?\n[ \t]*")
_PAGE_BREAK_RE = re.compile(r"^-{3,}$")
_PAGE_NUMBER_RE = re.compile(r"^[-–—\s]*\d{1,4}[-–—\s]*$")
# A line that starts something of its own: a heading, a list item, a quote, a table row, a label in brackets, a time.
_OWN_LINE_RE = re.compile(r"^(?:#|>|\||\[|[-*•·]\s|\d{1,3}[.)]\s|[a-zçğıöşü][)]\s|\d{1,2}:\d{2})")
_SPEAKER_LINE_RE = re.compile(r"^\*{0,2}[A-ZÇĞİÖŞÜ][\w.'’-]*(?: [A-ZÇĞİÖŞÜ][\w.'’-]*){0,3}\*{0,2}:\s")
_SENTENCE_END_RE = re.compile(r"[.!?…:;][\"'”’»)\]]*$")

_MIN_LINES = 12
_MIN_WIDTH = 40
_MAX_WIDTH = 160


def _page_width(lines: List[str]) -> int:
    """The length that full lines have, or 0 when the text is not wrapped at a fixed width."""
    pairs = [(a, b) for a, b in zip(lines, lines[1:]) if a and b and not _OWN_LINE_RE.match(b)]
    if len(pairs) < _MIN_LINES:
        return 0
    lengths = sorted(len(a) for a, _ in pairs)
    width = lengths[int(len(lengths) * 0.8)]
    if not _MIN_WIDTH <= width <= _MAX_WIDTH:
        return 0
    full = [a for a, _ in pairs if len(a) >= 0.7 * width]
    # In a list or a chat a line ends where its sentence ends. On a wrapped page it ends anywhere.
    unfinished = sum(1 for a in full if not _SENTENCE_END_RE.search(a))
    longest = max(len(line) for line in lines)
    if len(full) < 0.5 * len(pairs) or unfinished < 0.6 * len(full) or lengths[-1] > 2 * width or longest > 4 * width:
        return 0
    return width


def _join(left: str, right: str, words: set[str]) -> str:
    if left.endswith("\u00ad"):
        return left[:-1] + right  # a soft hyphen at the end of a line always marks a word that was cut there
    if left.endswith("-") and len(left) > 1 and left[-2].isalpha() and right[:1].islower():
        head = re.split(r"[^\w-]+", left[:-1])[-1]
        tail = re.split(r"[^\w-]+", right)[0]
        # "effec-" + "tive" is one word; "middle-" + "class" keeps its hyphen when the text writes it so elsewhere.
        keeps_hyphen = f"{head}-{tail}".lower() in words and f"{head}{tail}".lower() not in words
        return left + right if keeps_hyphen else left[:-1] + right
    return f"{left} {right}"


def join_wrapped_lines(text: str) -> str:
    """Return the text with its wrapped lines joined into paragraphs; any other text is returned unchanged."""
    text = text or ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    width = _page_width(lines)
    if not width:
        return _SOFT_HYPHEN_BREAK_RE.sub("", text)

    words = set(re.findall(r"\w+(?:-\w+)*", text.lower()))
    paragraphs: List[str] = []
    current = ""
    last_len = 0  # the length of the last line that was added, not of the paragraph
    page_break = False
    for line in lines:
        if _PAGE_BREAK_RE.match(line) or _PAGE_NUMBER_RE.match(line):
            page_break = True
            continue
        if not line:
            if current and not page_break:
                paragraphs.append(current)
                current = ""
            continue
        if current:
            ends = bool(_SENTENCE_END_RE.search(current))
            new_paragraph = (
                bool(_OWN_LINE_RE.match(line))
                or current.startswith("#")
                or bool(ends and _SPEAKER_LINE_RE.match(line))
                or (ends and last_len < 0.75 * width)
                # A short line without an end is a heading, unless the sentence plainly goes on.
                or (not ends and last_len < 0.5 * width and not line[:1].islower())
                or (page_break and ends)
            )
            if new_paragraph:
                paragraphs.append(current)
                current = line
            else:
                current = _join(current, line, words)
        else:
            current = line
        last_len = len(line)
        page_break = False
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)
