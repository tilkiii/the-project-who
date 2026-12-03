"""
Word-boundary quote verification with exact source spans and negation-parity checks.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

from who.utils.provenance import extract_target_primary_passages

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)

_NEGATION_MARKERS = {
    "never", "not", "no", "none", "neither", "nor", "without", "cannot",
    "cant", "can't", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
    "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't",
    "refuse", "reject", "rejects", "rejected", "oppose", "opposes", "opposed",
    "asla", "değil", "degil", "yok", "yoktur", "hayır", "hayir",
    "reddet", "reddeder", "reddetti", "reddediyorum", "olmaz", "olmayan",
}


def _normalize_for_quotes(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "").replace("’", "'").replace("‘", "'"))


def _tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
    norm = _normalize_for_quotes(text)
    out: List[Tuple[str, int, int]] = []
    for m in _WORD_RE.finditer(norm):
        out.append((m.group(0).replace("İ", "i").lower(), m.start(), m.end()))
    return out


def _build_target_text_and_line_map(doc_text: str, source_id: str) -> Tuple[str, List[int]]:
    """
    Build target-only normalized body together with a per-character 1-based source line index.
    """
    passages = extract_target_primary_passages(doc_text, source_id=source_id)
    if not passages:
        return "", []
    pieces: List[str] = []
    char_lines: List[int] = []
    for idx, p in enumerate(passages):
        p_txt = _normalize_for_quotes(str(p.get("text") or ""))
        if not p_txt:
            continue
        if pieces:
            pieces.append("\n")
            char_lines.append(int(p.get("line_start", 1)))
        base_line = int(p.get("line_start", 1))
        cur_line = base_line
        for ch in p_txt:
            pieces.append(ch)
            char_lines.append(cur_line)
            if ch == "\n":
                cur_line += 1
    return "".join(pieces), char_lines


def verify_quote_in_document(
    quote: str,
    doc_text: str,
    *,
    source_id: str = "corpus",
) -> Dict[str, Any]:
    """
    Verify a candidate quote against a single document's TARGET_PRIMARY passages.

    Returns:
      {
        "verified": bool,
        "match_type": "verbatim" | "approximate" | "unsupported",
        "source_id": Optional[str],
        "char_start": Optional[int],
        "char_end": Optional[int],
        "line_start": Optional[int],
        "line_end": Optional[int],
        "reconstructed_span": Optional[str],
      }
    """
    empty_res: Dict[str, Any] = {
        "verified": False,
        "match_type": "unsupported",
        "source_id": None,
        "char_start": None,
        "char_end": None,
        "line_start": None,
        "line_end": None,
        "reconstructed_span": None,
    }
    q_tokens_raw = _tokenize_with_spans(quote)
    q_tokens = [tok for tok, _, _ in q_tokens_raw]
    if not q_tokens:
        return empty_res

    target_body, char_lines = _build_target_text_and_line_map(doc_text, source_id=source_id)
    if not target_body:
        return empty_res

    d_tok_spans = _tokenize_with_spans(target_body)
    d_tokens = [tok for tok, _, _ in d_tok_spans]
    if not d_tokens:
        return empty_res

    q_len = len(q_tokens)

    # 1. Exact contiguous whole-token match ('verbatim')
    if q_len <= len(d_tokens):
        for start in range(len(d_tokens) - q_len + 1):
            if d_tokens[start : start + q_len] != q_tokens:
                continue
            # Reject if immediately preceded in the same clause by an omitted negation marker
            if start > 0 and d_tokens[start - 1] in _NEGATION_MARKERS and q_tokens[0] not in _NEGATION_MARKERS:
                between = target_body[d_tok_spans[start - 1][2] : d_tok_spans[start][1]]
                if not any(sep in between for sep in (".", "!", "?", ";", "\n")):
                    continue
            char_start = d_tok_spans[start][1]
            char_end = d_tok_spans[start + q_len - 1][2]
            line_start = char_lines[char_start] if char_start < len(char_lines) else 1
            line_end = char_lines[char_end - 1] if (char_end - 1) < len(char_lines) else line_start
            return {
                "verified": True,
                "match_type": "verbatim",
                "source_id": source_id,
                "char_start": char_start,
                "char_end": char_end,
                "line_start": line_start,
                "line_end": line_end,
                "reconstructed_span": target_body[char_start:char_end],
            }

    # 2. Approximate ordered whole-token span match (>= 4 tokens, negation-parity guarded)
    if q_len < 4:
        return empty_res

    q_neg = set(q_tokens) & _NEGATION_MARKERS
    max_span_width = q_len + 3

    for start in range(len(d_tokens)):
        if d_tokens[start] != q_tokens[0] and d_tokens[start] not in q_tokens[:2]:
            continue
        q_idx = 0
        matched = 0
        span_end = start
        last_token_matched = False
        limit = min(len(d_tokens), start + max_span_width)
        for pos in range(start, limit):
            tok = d_tokens[pos]
            span_end = pos
            for probe in range(q_idx, min(q_len, q_idx + 2)):
                if tok == q_tokens[probe]:
                    matched += 1
                    if probe == q_len - 1:
                        last_token_matched = True
                    q_idx = probe + 1
                    break
            if q_idx >= q_len:
                break

        ratio = matched / float(q_len)
        if ratio >= 0.85 or (ratio >= 0.80 and last_token_matched):
            span_neg = set(d_tokens[start : span_end + 1]) & _NEGATION_MARKERS
            if start > 0 and d_tokens[start - 1] in _NEGATION_MARKERS:
                between = target_body[d_tok_spans[start - 1][2] : d_tok_spans[start][1]]
                if not any(sep in between for sep in (".", "!", "?", ";", "\n")):
                    span_neg.add(d_tokens[start - 1])
            if q_neg == span_neg:
                char_start = d_tok_spans[start][1]
                char_end = d_tok_spans[span_end][2]
                line_start = char_lines[char_start] if char_start < len(char_lines) else 1
                line_end = char_lines[char_end - 1] if (char_end - 1) < len(char_lines) else line_start
                return {
                    "verified": True,
                    "match_type": "approximate",
                    "source_id": source_id,
                    "char_start": char_start,
                    "char_end": char_end,
                    "line_start": line_start,
                    "line_end": line_end,
                    "reconstructed_span": target_body[char_start:char_end],
                }

    return empty_res


def verify_quote_across_corpus(
    quote: str,
    docs: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """
    Verify a quote across ordered (source_id, doc_text) pairs without stitching across files.
    Prefers verbatim matches over approximate matches when both exist.
    """
    best_approx: Optional[Dict[str, Any]] = None
    for source_id, doc_text in docs:
        res = verify_quote_in_document(quote, doc_text, source_id=source_id)
        if res["match_type"] == "verbatim":
            return res
        if res["match_type"] == "approximate" and best_approx is None:
            best_approx = res
    if best_approx is not None:
        return best_approx
    return {
        "verified": False,
        "match_type": "unsupported",
        "source_id": None,
        "char_start": None,
        "char_end": None,
        "line_start": None,
        "line_end": None,
        "reconstructed_span": None,
    }
