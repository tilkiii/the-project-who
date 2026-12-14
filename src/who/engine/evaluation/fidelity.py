"""Stylometric and epistemic fidelity checks for generated text."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple

from who.engine.claim_verifier import stance_contradiction
from who.engine.evaluation.metrics import compute_jensen_shannon_divergence
from who.engine.quote_verifier import verify_quote_in_document
from who.engine.stance import analyze_stance, is_verbatim_in, normalize_text
from who.engine.stance import contradicts as stance_contradicts
from who.learn.feature_extractor import (
    CERTAINTY_MARKERS,
    FIRST_PERSON_PLURAL,
    FIRST_PERSON_SINGULAR,
    TENTATIVE_MARKERS,
    FeatureExtractor,
)

# Concrete personal/biographical/habitual statements that need direct support in the corpus.
PERSONAL_CLAIM_RE = re.compile(
    r"\b(?:oturuyorum|yaşıyorum|yasiyorum|çalışıyorum|calisiyorum|okuyorum|mezunum|"
    r"her\s+(?:gün|gun|hafta|pazartesi|salı|sali|çarşamba|carsamba|perşembe|persembe|cuma|cumartesi|pazar)|"
    r"gittiğim|gittigim|live\s+in|work\s+(?:at|in)|study\s+(?:at|in)|every\s+(?:day|week|friday))\b"
    # 1.5.4: family, birth/age, name, origin, marital status, job and dated life events
    r"|\b(?:kızım|kizim|oğlum|oglum|çocuğum|cocugum|çocuklarım|cocuklarim|eşim|esim|karım|karim|kocam|"
    r"annem|babam|kardeşim|kardesim|ablam|abim|ailem|torunum|nişanlım|nisanlim|sevgilim)\b"
    r"|\b(?:doğdum|dogdum|doğumluyum|dogumluyum|yaşındayım|yasindayim|ismim|memleketim|"
    r"evliyim|bekarım|bekarim|boşandım|bosandim|mesleğim|meslegim)\b"
    r"|\bbenim\s+ad[ıi]m\b|\bad[ıi]m\s+(?-i:[A-ZÇĞİÖŞÜ])"
    r"|\bbenim\s+(?:\S+\s+){0,3}var\b"
    r"|\b(?:19|20)\d{2}\s*(?:yılında|yilinda|'?de|'?da|'?te|'?ta)\b"
    r"|\bmy\s+(?:wife|husband|son|sons|daughter|daughters|kids|children|child|mother|mom|father|dad|"
    r"brother|sister|family|name|job|hometown|partner|girlfriend|boyfriend)\b"
    r"|\bi\s+(?:have|had)\s+(?:\w+\s+)?(?:kids|children|sons|daughters|a\s+son|a\s+daughter|siblings)\b"
    r"|\b(?:i\s+was\s+born|i\s+am\s+\d+|i'?m\s+\d+|years\s+old|i'?m\s+from|i\s+am\s+from|"
    r"i\s+(?:am|got)\s+(?:married|divorced)|i\s+graduated|i\s+work\s+as)\b"
    r"|\bin\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


class StylometricFidelityMixin:
    """Stylometric vector, stance profile and epistemic fidelity referee."""

    def _compute_stylometric_vector(self, text: str) -> List[float]:
        """
        Map a text into a 5-dimensional normalized stylometric distribution vector:
        [short_sent_ratio, long_sent_ratio, ttr_weight, tentative_balance, first_person_balance]
        suitable for Jensen-Shannon Divergence comparison.
        """
        words = re.findall(r"\b\w+\b", text.lower())
        total_w = max(len(words), 1)
        unique_w = len(set(words))
        ttr = unique_w / total_w

        sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        total_s = max(len(sents), 1)
        short_s = sum(1 for s in sents if len(s.split()) < 12) / total_s
        long_s = sum(1 for s in sents if len(s.split()) >= 12) / total_s

        tent = sum(1 for w in words if w in TENTATIVE_MARKERS)
        cert = sum(1 for w in words if w in CERTAINTY_MARKERS)
        tent_bal = (tent + 1.0) / (tent + cert + 2.0)

        fp_s = sum(1 for w in words if w in FIRST_PERSON_SINGULAR)
        fp_p = sum(1 for w in words if w in FIRST_PERSON_PLURAL)
        fp_bal = (fp_s + 1.0) / (fp_s + fp_p + 2.0)

        raw_vec = [
            max(0.05, short_s),
            max(0.05, long_s),
            max(0.05, ttr),
            max(0.05, tent_bal),
            max(0.05, fp_bal),
        ]
        vec_sum = sum(raw_vec)
        return [v / vec_sum for v in raw_vec]

    @staticmethod
    def _sentence_stance_profile(sentence: str) -> Tuple[set[str], bool, int]:
        """Return (content_terms, has_negation, stance_polarity) for contradiction auditing."""
        neg_tokens = {
            "never", "not", "no", "none", "neither", "nor", "without", "cannot",
            "cant", "can't", "dont", "don't", "wont", "won't", "wouldn't", "shouldn't",
            "asla", "değil", "degil", "yok", "yoktur", "hayır", "hayir", "olmaz", "olmayan",
        }
        tr_neg_suffixes = (
            "mez", "maz", "miyor", "mıyor", "muyor", "müyor",
            "medi", "madı", "mem", "mam", "etmem", "etmez", "vermem", "vermez",
        )
        pos_verbs = {
            "support", "supports", "supported", "accept", "accepts", "accepted",
            "approve", "approves", "approved", "allow", "allows", "trust", "trusts",
            "endorse", "endorses", "endorsed",
            "destek", "destekliyor", "destekliyoruz", "kabul", "onayla", "onaylar", "onaylıyorum",
        }
        neg_verbs = {
            "reject", "rejects", "rejected", "oppose", "opposes", "opposed",
            "refuse", "refuses", "refused", "forbid", "forbids", "distrust", "veto", "vetoes",
            "reddet", "reddeder", "reddediyorum", "reddediyoruz", "karşı",
        }
        glue = {
            "this", "that", "these", "those", "with", "from", "into", "about",
            "have", "will", "would", "could", "should", "they", "their", "them",
            "there", "here", "very", "also", "only", "when", "what", "which",
            "bunu", "şunu", "için", "icin", "gibi", "daha", "olan", "olarak",
        }
        toks = re.findall(r"[^\W_]+(?:'[^\W_]+)?", (sentence or "").replace("’", "'").replace("İ", "i").lower())
        tok_set = set(toks)
        has_neg = bool(tok_set & neg_tokens) or any(len(t) >= 5 and t.endswith(tr_neg_suffixes) for t in toks)
        has_pos_v = bool(tok_set & pos_verbs)
        has_neg_v = bool(tok_set & neg_verbs)
        if has_neg_v and not has_pos_v:
            stance_pol = -1
        elif has_pos_v and not has_neg_v:
            stance_pol = 1
        else:
            stance_pol = 0
        if has_neg and stance_pol != 0:
            stance_pol = -stance_pol
        excluded = neg_tokens | pos_verbs | neg_verbs | glue
        content = {t for t in toks if len(t) >= 4 and t not in excluded}
        return content, has_neg, stance_pol

    def verify_stylometric_and_epistemic_fidelity(self, candidate_text: str) -> Dict[str, Any]:
        """
        Two-Stage Stylometric Fingerprint & Epistemic Referee Gate:
        1. Measures stylometric alignment separately (JSD between corpus and candidate).
        2. Separately evaluates epistemic claim support vs. corpus stance contradictions.
        3. Builds an Evidence Ledger linking candidate concepts back to primary corpus quotes & document IDs.
        """
        docs = self._load_raw_documents()
        cleaned_docs = [
            (src_id, FeatureExtractor._extract_target_body(text, source_id=src_id))
            for src_id, text in docs
        ]
        cleaned_docs = [(src_id, body) for src_id, body in cleaned_docs if body.strip()]
        combined_corpus = "\n\n".join(body for _, body in cleaned_docs)

        # Check operational boundary violations
        cand_lower = candidate_text.lower()
        violations: List[str] = []
        forbidden_phrases = [
            "corpus evidence analysis",
            "target profile indicates",
            "corpus kanıt analizi",
            "hedef profil şöyledir",
            "exact psychological mapping",
            "predict future behavior with certainty",
        ]
        for fp in forbidden_phrases:
            if fp in cand_lower:
                violations.append(f"Forbidden meta/deterministic phrasing detected: '{fp}'")

        if not combined_corpus.strip() or not candidate_text.strip():
            return {
                "status": "INSUFFICIENT_DATA",
                "stylometric_jsd": None,
                "stylometric_fidelity_score": None,
                "stylometric_alignment": {
                    "stylometric_jsd": None,
                    "stylometric_fidelity_score": None,
                    "style_gate_passed": False,
                },
                "epistemic_claim_support": {
                    "alignment_status": "INSUFFICIENT_DATA",
                    "contradicting_quotes": [],
                    "evidence_count": 0,
                },
                "boundary_violations": violations,
                "referee_gate_passed": False,
                "evidence_ledger": [],
            }

        p_vec = self._compute_stylometric_vector(combined_corpus)
        q_vec = self._compute_stylometric_vector(candidate_text)
        jsd = compute_jensen_shannon_divergence(p_vec, q_vec)
        fidelity_score = round(max(0.0, min(1.0, 1.0 - math.sqrt(jsd))), 3)
        style_gate_passed = jsd <= 0.25

        # Sentence-level stance contradiction check (independent of stylometric similarity)
        contradicting_quotes: List[Dict[str, Any]] = []
        cand_sentences = [s.strip() for s in re.split(r"[.!?\n]+", candidate_text) if len(s.strip()) >= 8]
        normalized_corpus = normalize_text(combined_corpus)
        corpus_profiles: List[Tuple[str, str, Any]] = []
        for source_id, body in cleaned_docs:
            for line in re.split(r"\n|(?<=[.!?])\s+", body):
                line_clean = line.strip()
                if len(line_clean) < 15 or line_clean.startswith("#"):
                    continue
                corpus_profiles.append((source_id, line_clean, analyze_stance(line_clean)))
        target_words = re.findall(r"[^\W_]{3,}", (getattr(self, "target_name", "") or "").replace("İ", "i").lower())
        all_cand_content: set[str] = set()
        for cs in cand_sentences:
            c_prof = analyze_stance(cs, ignore_terms=target_words)
            all_cand_content |= c_prof.content
            # A sentence that repeats the corpus verbatim (incl. the twin's grounded-quote framing) cannot contradict it.
            if is_verbatim_in(cs, normalized_corpus):
                continue
            if len(c_prof.content) < 2:
                continue
            for source_id, line_clean, d_prof in corpus_profiles:
                if stance_contradicts(c_prof, d_prof):
                    contradicting_quotes.append({
                        "source_id": source_id,
                        "candidate_sentence": cs[:220],
                        "corpus_quote": line_clean[:220],
                        "shared_terms": sorted(c_prof.content & d_prof.content),
                    })
                    break

            else:
                conflict = stance_contradiction(cs, [line for _, line, _ in corpus_profiles], target_words)
                if conflict:
                    contradicting_quotes.append({
                        "source_id": next(sid for sid, line, _ in corpus_profiles if line == conflict),
                        "candidate_sentence": cs[:220],
                        "corpus_quote": conflict[:220],
                        "shared_terms": sorted(c_prof.content & analyze_stance(conflict).content),
                    })

        # Exclude generic conversational filler and target name words from evidence overlap
        target_name_words = {
            t for t in re.findall(r"[^\W_]{3,}", (self.target_name or "").replace("İ", "i").lower())
        }
        generic_filler = {
            "this", "that", "these", "those", "with", "from", "into", "about", "there", "here",
            "very", "also", "only", "when", "what", "which", "have", "will", "would", "could",
            "should", "based", "statements", "documented", "hello", "great", "today", "maybe",
            "selam", "naber", "olur", "tamam", "evet", "hayır", "hayir", "bugün", "bugun",
            "yarın", "yarin", "akşam", "aksam", "biraz", "belki", "benim", "senin", "böyle",
            "boyle", "şöyle", "nasıl", "nasil", "nerede", "burada", "orada", "zaten", "falan",
            "bunu", "şunu", "için", "icin", "gibi", "daha", "olan", "olarak", "şimdi", "simdi",
            "gidelim", "yapalım", "yapalim", "bakalım", "bakalim", "sanırım", "sanirim",
        } | target_name_words

        # Construct Evidence Ledger (match candidate content words against target-only corpus sentences)
        cand_keywords = {
            w.lower().strip(".,!?;:\"'()[]")
            for w in candidate_text.replace("İ", "i").split()
            if len(w.strip(".,!?;:\"'()[]")) >= 4
            and w.lower().strip(".,!?;:\"'()[]") not in generic_filler
        }
        evidence_ledger: List[Dict[str, Any]] = []
        contradicted_snippets = {cq["corpus_quote"] for cq in contradicting_quotes}
        if cand_keywords and cleaned_docs:
            scored_quotes: List[Tuple[float, str, str]] = []
            for source_id, content in cleaned_docs:
                for line in re.split(r"\n|(?<=[.!?])\s+", content):
                    line_clean = line.strip()
                    if len(line_clean) < 20 or line_clean.startswith("#"):
                        continue
                    if line_clean[:220] in contradicted_snippets:
                        continue
                    line_words = {
                        w.lower().strip(".,!?;:\"'()[]")
                        for w in line_clean.replace("İ", "i").split()
                        if len(w.strip(".,!?;:\"'()[]")) >= 4
                        and w.lower().strip(".,!?;:\"'()[]") not in generic_filler
                    }
                    if not line_words:
                        continue
                    overlap = len(cand_keywords & line_words)
                    if overlap > 0:
                        weight = round(min(0.99, overlap / max(3, min(len(cand_keywords), len(line_words)))), 3)
                        scored_quotes.append((weight, source_id, line_clean[:220]))

            scored_quotes.sort(key=lambda x: x[0], reverse=True)
            seen_snippets = set()
            for weight, src_id, snippet in scored_quotes:
                if snippet not in seen_snippets:
                    seen_snippets.add(snippet)
                    evidence_ledger.append({
                        "source_id": src_id,
                        "quote_snippet": snippet,
                        "match_weight": weight,
                    })
                if len(evidence_ledger) >= 3:
                    break

        # Verify every sentence making a concrete personal/biographical/habitual claim has direct sentence-level support
        unverified_personal_claims: List[str] = []
        for cs in cand_sentences:
            if not PERSONAL_CLAIM_RE.search(cs):
                continue
            cs_words = {
                w.lower().strip(".,!?;:\"'()[]")
                for w in cs.replace("İ", "i").split()
                if len(w.strip(".,!?;:\"'()[]")) >= 4
                and w.lower().strip(".,!?;:\"'()[]") not in generic_filler
            }
            if not cs_words:
                unverified_personal_claims.append(cs[:200])
                continue
            sent_backed = False
            for _, content in cleaned_docs:
                for line in re.split(r"\n|(?<=[.!?])\s+", content):
                    lw = {
                        w.lower().strip(".,!?;:\"'()[]")
                        for w in line.replace("İ", "i").split()
                        if len(w.strip(".,!?;:\"'()[]")) >= 4
                        and w.lower().strip(".,!?;:\"'()[]") not in generic_filler
                    }
                    if len(cs_words & lw) >= min(2, len(cs_words)):
                        sent_backed = True
                        break
                if sent_backed:
                    break
            if not sent_backed:
                unverified_personal_claims.append(cs[:200])

        if contradicting_quotes:
            alignment_status = "CONTRADICTED_BY_CORPUS"
        elif unverified_personal_claims:
            alignment_status = "UNSUPPORTED_FACTUAL_CLAIM"
        elif evidence_ledger:
            alignment_status = "SUPPORTED"
        else:
            alignment_status = "UNSUPPORTED"

        epistemic_supported = (
            alignment_status == "SUPPORTED"
            and not unverified_personal_claims
        ) or (
            alignment_status == "UNSUPPORTED"
            and len(all_cand_content - generic_filler) < 2
            and not unverified_personal_claims
        )
        referee_passed = style_gate_passed and (len(violations) == 0) and epistemic_supported

        return {
            "status": "EVALUATED",
            "stylometric_jsd": jsd,
            "stylometric_fidelity_score": fidelity_score,
            "stylometric_alignment": {
                "stylometric_jsd": jsd,
                "stylometric_fidelity_score": fidelity_score,
                "style_gate_passed": style_gate_passed,
            },
            "epistemic_claim_support": {
                "alignment_status": alignment_status,
                "contradicting_quotes": contradicting_quotes,
                "unverified_personal_claims": unverified_personal_claims,
                "evidence_count": len(evidence_ledger),
            },
            "boundary_violations": violations,
            "referee_gate_passed": referee_passed,
            "evidence_ledger": evidence_ledger,
        }

    @staticmethod
    def _quote_matches_target_document(quote: str, doc_body: str) -> bool:
        """
        Verify a quote against a single target-only document using whole-token word boundaries
        with exact source span reconstruction and strict negation-parity checks.
        """
        return bool(verify_quote_in_document(quote, doc_body)["verified"])
