"""
Word-boundary quote verification with exact source spans and negation-parity checks.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from who.utils.provenance import segment_passages_with_provenance

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)

_NEGATION_MARKERS = {
    "never", "not", "no", "none", "neither", "nor", "without", "cannot",
    "cant", "can't", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
    "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't",
    "refuse", "reject", "rejects", "rejected", "oppose", "opposes", "opposed",
    "asla", "değil", "degil", "yok", "yoktur", "hayır", "hayir",
    "reddet", "reddeder", "reddetti", "reddediyorum", "olmaz", "olmayan",
    "etmeyiz", "etmez", "etmedi", "etmedim", "etmiyor", "etmiyorum",
    "vermeyiz", "vermez", "olmayız", "olmayiz", "istemeyiz", "istemez",
    "hiç", "hic", "hiçbir", "hicbir",
}

_EXPLICIT_MAM_MEM_NEG = {
    "etmem", "vermem", "olmam", "istemem", "yapmam", "onaylamam",
    "katılmam", "katilmam", "saymam", "bulmam",
}

_DEONTIC_MODALS = {
    "gerekiyor", "gerekir", "gerek", "gerekli", "lazım", "lazim",
    "şart", "sart", "şarttır", "sarttir", "zorunlu",
}

_TURKISH_NEG_VERB_SUFFIXES: Tuple[str, ...] = (
    "miyor", "mıyor", "muyor", "müyor",
    "miyorum", "mıyorum", "miyoruz", "mıyoruz",
    "medi", "madı", "medim", "madım", "medik", "madık",
    "meyecek", "mayacak", "meyeceğim", "mayacağım", "meyeceğiz", "mayacağız",
    "meyiz", "mayız", "mayiz",
)


def _is_quote_negation_token(tokens: Sequence[str], idx: int) -> bool:
    """Return True when `tokens[idx]` carries clausal negation (disambiguating Turkish deontic -mam/-mem)."""
    if idx < 0 or idx >= len(tokens):
        return False
    tok = tokens[idx]
    if tok in _EXPLICIT_MAM_MEM_NEG:
        if idx + 1 < len(tokens):
            nxt = tokens[idx + 1]
            if nxt in _DEONTIC_MODALS or nxt.startswith(("gerek", "lazım", "lazim", "şart", "sart")):
                return False
        return True
    if tok in _NEGATION_MARKERS:
        return True
    if len(tok) > 5 and tok not in {"komedi"} and tok.endswith(_TURKISH_NEG_VERB_SUFFIXES):
        return True
    return False


def _normalize_for_quotes(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "").replace("’", "'").replace("‘", "'"))


def _tokenize_with_spans(text: str) -> List[Tuple[str, int, int]]:
    norm = _normalize_for_quotes(text)
    out: List[Tuple[str, int, int]] = []
    for m in _WORD_RE.finditer(norm):
        out.append((m.group(0).replace("İ", "i").lower(), m.start(), m.end()))
    return out


def _build_contiguous_target_blocks(
    doc_text: str,
    source_id: str,
    target_name: Optional[str] = None,
) -> List[Tuple[str, List[int]]]:
    """
    Build uninterrupted TARGET_PRIMARY blocks paired with per-character 1-based line maps.
    Blocks split immediately whenever any non-TARGET_PRIMARY passage (e.g. interlocutor turn,
    structural heading/metadata, reported speech, or third-party narrative) intervenes so
    disjoint target utterances can never be stitched into a fake verbatim quote.
    """
    all_passages = segment_passages_with_provenance(
        doc_text,
        target_name=target_name,
        source_id=source_id,
    )
    if not all_passages:
        return []

    blocks: List[Tuple[str, List[int]]] = []
    pieces: List[str] = []
    char_lines: List[int] = []

    def _flush() -> None:
        if pieces:
            blocks.append(("".join(pieces), list(char_lines)))
            pieces.clear()
            char_lines.clear()

    for p in all_passages:
        if p.get("speaker") != "TARGET_PRIMARY":
            _flush()
            continue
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

    _flush()
    return blocks


def _map_raw_char_span(
    raw_doc_text: str,
    reconstructed_span: str,
    line_start: int,
    line_end: int,
) -> Tuple[Optional[int], Optional[int], bool]:
    """
    Map a matched span back to exact UTF-8 character coordinates [start, end) in raw_doc_text
    within the matched line range. Reports span_ambiguous=True if multiple candidates exist on those lines.
    """
    norm_raw = _normalize_for_quotes(raw_doc_text)
    if not norm_raw or not reconstructed_span:
        return None, None, False

    raw_lines = norm_raw.splitlines(keepends=True)
    if not raw_lines:
        return None, None, False

    l_start = max(1, min(line_start, len(raw_lines)))
    l_end = max(l_start, min(line_end, len(raw_lines)))
    line_char_starts: List[int] = []
    pos = 0
    for ln in raw_lines:
        line_char_starts.append(pos)
        pos += len(ln)

    region_start = line_char_starts[l_start - 1]
    region_end = line_char_starts[l_end - 1] + len(raw_lines[l_end - 1])
    region = norm_raw[region_start:region_end]

    tok_parts = [re.escape(m.group(0)) for m in _WORD_RE.finditer(reconstructed_span)]
    if not tok_parts:
        return None, None, False
    flex_pattern = re.compile(r"[^\wçğıöşüÇĞİÖŞÜ']+".join(tok_parts), re.IGNORECASE)
    matches = list(flex_pattern.finditer(region))
    if len(matches) == 1:
        return region_start + matches[0].start(), region_start + matches[0].end(), False
    if len(matches) > 1:
        return None, None, True
    return None, None, False


def verify_quote_in_document(
    quote: str,
    doc_text: str,
    *,
    source_id: str = "corpus",
    target_name: Optional[str] = None,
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
        "raw_char_start": Optional[int],
        "raw_char_end": Optional[int],
        "span_ambiguous": bool,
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
        "raw_char_start": None,
        "raw_char_end": None,
        "span_ambiguous": False,
        "line_start": None,
        "line_end": None,
        "reconstructed_span": None,
    }
    q_tokens_raw = _tokenize_with_spans(quote)
    q_tokens = [tok for tok, _, _ in q_tokens_raw]
    if not q_tokens:
        return empty_res

    target_blocks = _build_contiguous_target_blocks(doc_text, source_id=source_id, target_name=target_name)
    if not target_blocks:
        return empty_res

    q_len = len(q_tokens)

    # 1. Exact contiguous whole-token match ('verbatim') strictly within a single uninterrupted target block
    for target_body, char_lines in target_blocks:
        d_tok_spans = _tokenize_with_spans(target_body)
        d_tokens = [tok for tok, _, _ in d_tok_spans]
        if not d_tokens or q_len > len(d_tokens):
            continue
        for start in range(len(d_tokens) - q_len + 1):
            if d_tokens[start : start + q_len] != q_tokens:
                continue
            # Reject if immediately preceded or followed in the same clause by an omitted negation marker
            # (catches English pre-verbal 'never accept' AND Turkish post-verbal 'kabul etmem' / 'doğru değil')
            if start > 0 and _is_quote_negation_token(d_tokens, start - 1) and not _is_quote_negation_token(q_tokens, 0):
                between = target_body[d_tok_spans[start - 1][2] : d_tok_spans[start][1]]
                if not any(sep in between for sep in (".", "!", "?", ";", "\n")):
                    continue
            if (start + q_len) < len(d_tokens) and _is_quote_negation_token(d_tokens, start + q_len) and not _is_quote_negation_token(q_tokens, q_len - 1):
                between_after = target_body[d_tok_spans[start + q_len - 1][2] : d_tok_spans[start + q_len][1]]
                if not any(sep in between_after for sep in (".", "!", "?", ";", "\n")):
                    continue
            char_start = d_tok_spans[start][1]
            char_end = d_tok_spans[start + q_len - 1][2]
            line_start = char_lines[char_start] if char_start < len(char_lines) else 1
            line_end = char_lines[char_end - 1] if (char_end - 1) < len(char_lines) else line_start
            reconstructed = target_body[char_start:char_end]
            raw_cs, raw_ce, span_ambig = _map_raw_char_span(doc_text, reconstructed, line_start, line_end)
            return {
                "verified": True,
                "match_type": "verbatim",
                "source_id": source_id,
                "char_start": char_start,
                "char_end": char_end,
                "raw_char_start": raw_cs,
                "raw_char_end": raw_ce,
                "span_ambiguous": span_ambig,
                "line_start": line_start,
                "line_end": line_end,
                "reconstructed_span": reconstructed,
            }

    # 2. Approximate ordered whole-token span match (>= 4 tokens, negation-parity guarded) within a single block
    if q_len < 4:
        return empty_res

    q_neg_count = sum(1 for i in range(q_len) if _is_quote_negation_token(q_tokens, i))
    q_neg = {q_tokens[i] for i in range(q_len) if _is_quote_negation_token(q_tokens, i)}
    max_span_width = q_len + 3

    for target_body, char_lines in target_blocks:
        d_tok_spans = _tokenize_with_spans(target_body)
        d_tokens = [tok for tok, _, _ in d_tok_spans]
        if not d_tokens:
            continue
        for start in range(len(d_tokens)):
            if d_tokens[start] != q_tokens[0] and d_tokens[start] not in q_tokens[:2]:
                continue
            q_idx = 0
            matched = 0
            span_end = start
            last_token_matched = False
            unmatched_q_indices: List[int] = []
            limit = min(len(d_tokens), start + max_span_width)
            for pos in range(start, limit):
                tok = d_tokens[pos]
                span_end = pos
                for probe in range(q_idx, min(q_len, q_idx + 2)):
                    if tok == q_tokens[probe]:
                        if probe > q_idx:
                            unmatched_q_indices.extend(range(q_idx, probe))
                        matched += 1
                        if probe == q_len - 1:
                            last_token_matched = True
                        q_idx = probe + 1
                        break
                if q_idx >= q_len:
                    break
            if q_idx < q_len:
                unmatched_q_indices.extend(range(q_idx, q_len))

            has_prefix_truncation = any(
                len(q_tokens[ui]) >= 4
                and any(d_tok.startswith(q_tokens[ui]) and d_tok != q_tokens[ui] for d_tok in d_tokens[start : span_end + 1])
                for ui in unmatched_q_indices
            )
            if has_prefix_truncation:
                continue

            ratio = matched / float(q_len)
            if ratio >= 0.85 or (ratio >= 0.80 and last_token_matched):
                span_neg_indices = [
                    i for i in range(start, span_end + 1) if _is_quote_negation_token(d_tokens, i)
                ]
                if start > 0 and _is_quote_negation_token(d_tokens, start - 1):
                    between = target_body[d_tok_spans[start - 1][2] : d_tok_spans[start][1]]
                    if not any(sep in between for sep in (".", "!", "?", ";", "\n")):
                        span_neg_indices.append(start - 1)
                if (span_end + 1) < len(d_tokens) and _is_quote_negation_token(d_tokens, span_end + 1):
                    between_after = target_body[d_tok_spans[span_end][2] : d_tok_spans[span_end + 1][1]]
                    if not any(sep in between_after for sep in (".", "!", "?", ";", "\n")):
                        span_neg_indices.append(span_end + 1)
                span_neg = {d_tokens[i] for i in span_neg_indices}
                if q_neg == span_neg and len(span_neg_indices) == q_neg_count:
                    char_start = d_tok_spans[start][1]
                    char_end = d_tok_spans[span_end][2]
                    line_start = char_lines[char_start] if char_start < len(char_lines) else 1
                    line_end = char_lines[char_end - 1] if (char_end - 1) < len(char_lines) else line_start
                    reconstructed = target_body[char_start:char_end]
                    raw_cs, raw_ce, span_ambig = _map_raw_char_span(doc_text, reconstructed, line_start, line_end)
                    return {
                        "verified": True,
                        "match_type": "approximate",
                        "source_id": source_id,
                        "char_start": char_start,
                        "char_end": char_end,
                        "raw_char_start": raw_cs,
                        "raw_char_end": raw_ce,
                        "span_ambiguous": span_ambig,
                        "line_start": line_start,
                        "line_end": line_end,
                        "reconstructed_span": reconstructed,
                    }

    return empty_res


def verify_quote_across_corpus(
    quote: str,
    docs: Sequence[Tuple[str, str]],
    *,
    target_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify a quote across ordered (source_id, doc_text) pairs without stitching across files.
    Prefers verbatim matches over approximate matches when both exist.
    """
    best_approx: Optional[Dict[str, Any]] = None
    for source_id, doc_text in docs:
        res = verify_quote_in_document(quote, doc_text, source_id=source_id, target_name=target_name)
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
        "raw_char_start": None,
        "raw_char_end": None,
        "span_ambiguous": False,
        "line_start": None,
        "line_end": None,
        "reconstructed_span": None,
    }
