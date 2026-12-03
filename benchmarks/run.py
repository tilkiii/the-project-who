"""
Independent TR/EN/Mixed Benchmark Runner for who??.

Evaluates ONLY production functions (`provenance`, `quote_verifier`, `FeatureExtractor`)
without duplicating parsing logic inside the benchmark runner.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from who.engine.quote_verifier import verify_quote_across_corpus, verify_quote_in_document
from who.learn.feature_extractor import FeatureExtractor
from who.utils.provenance import is_reported_indirect_speech, segment_passages_with_provenance

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "tr_en" / "v1"


def wilson_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> Optional[Tuple[float, float]]:
    """Compute exact 95% Wilson score interval for binomial proportions; None if denominator == 0."""
    if total <= 0:
        return None
    p = max(0.0, min(1.0, successes / float(total)))
    z2 = z * z
    denom = 1.0 + (z2 / total)
    center = (p + (z2 / (2.0 * total))) / denom
    half = (z * math.sqrt(((p * (1.0 - p)) + (z2 / (4.0 * total))) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def compute_cohens_kappa(pairs: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    """Compute unweighted Cohen's kappa across paired pre-adjudication annotator labels."""
    n = len(pairs)
    if n == 0:
        return {
            "n_paired": 0,
            "raw_agreement": None,
            "kappa": None,
            "status": "N/A_NO_DATA",
            "labels_distribution": {},
        }

    agree = sum(1 for a, b in pairs if a == b)
    raw_agreement = round(agree / float(n), 4)
    c1 = Counter(a for a, _ in pairs)
    c2 = Counter(b for _, b in pairs)
    labels = sorted(set(c1.keys()) | set(c2.keys()))
    p_e = sum((c1[lbl] / float(n)) * (c2[lbl] / float(n)) for lbl in labels)
    dist = {lbl: {"annotator_1": c1[lbl], "annotator_2": c2[lbl]} for lbl in labels}

    if abs(1.0 - p_e) < 1e-12:
        return {
            "n_paired": n,
            "raw_agreement": raw_agreement,
            "kappa": None,
            "status": "N/A_SINGLE_CLASS",
            "labels_distribution": dist,
        }

    kappa = round(((agree / float(n)) - p_e) / (1.0 - p_e), 4)
    return {
        "n_paired": n,
        "raw_agreement": raw_agreement,
        "kappa": kappa,
        "status": "COMPUTED",
        "labels_distribution": dist,
    }


def _binary_prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    prec = tp / float(tp + fp) if (tp + fp) > 0 else None
    rec = tp / float(tp + fn) if (tp + fn) > 0 else None
    if prec is not None and rec is not None and (prec + rec) > 0.0:
        f1 = (2.0 * prec * rec) / (prec + rec)
    elif (tp + fp + fn) == 0:
        f1 = None
    else:
        f1 = 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4) if prec is not None else None,
        "precision_ci_95": wilson_interval(tp, tp + fp),
        "recall": round(rec, 4) if rec is not None else None,
        "recall_ci_95": wilson_interval(tp, tp + fn),
        "f1": round(f1, 4) if f1 is not None else None,
    }


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> Optional[float]:
    f1_vals: List[float] = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        if (tp + fn) == 0 and (tp + fp) == 0:
            continue
        f1_vals.append((2.0 * tp) / float((2 * tp) + fp + fn))
    if not f1_vals:
        return None
    return round(sum(f1_vals) / float(len(f1_vals)), 4)


def _family_bootstrap_ci(
    records: Sequence[Dict[str, Any]],
    metric_fn: Callable[[Sequence[Dict[str, Any]]], Optional[float]],
    *,
    n_resamples: int = 250,
    seed: int = 42,
) -> Optional[Tuple[float, float]]:
    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_family[str(rec.get("family_id") or rec.get("doc_id"))].append(rec)
    families = sorted(by_family.keys())
    if len(families) < 2:
        return None

    rng = random.Random(seed)
    scores: List[float] = []
    for _ in range(n_resamples):
        sampled_fams = [rng.choice(families) for _ in range(len(families))]
        sample = [item for fam in sampled_fams for item in by_family[fam]]
        val = metric_fn(sample)
        if val is not None:
            scores.append(val)
    if len(scores) < 10:
        return None
    scores.sort()
    lo_idx = max(0, int(0.025 * len(scores)))
    hi_idx = min(len(scores) - 1, int(0.975 * len(scores)))
    return (round(scores[lo_idx], 4), round(scores[hi_idx], 4))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_benchmark_bundle(data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    documents = _load_jsonl(data_dir / "documents.jsonl")
    cases = _load_jsonl(data_dir / "cases.jsonl")
    annotations = _load_jsonl(data_dir / "annotations.jsonl")
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return documents, cases, annotations, manifest


def _token_5grams(text: str) -> Set[Tuple[str, ...]]:
    toks = re.findall(r"[^\W_]+", (text or "").lower())
    if len(toks) < 5:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def verify_split_integrity(
    documents: Sequence[Dict[str, Any]],
    cases: Sequence[Dict[str, Any]],
    annotations: Sequence[Dict[str, Any]],
    manifest: Optional[Dict[str, Any]] = None,
    *,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Verify manifest SHA-256 digests, document hashes, gold span coordinates,
    and zero connected-component or near-duplicate leakage across splits.
    """
    issues: List[str] = []
    doc_map = {d["doc_id"]: d for d in documents}

    if data_dir and manifest and manifest.get("files"):
        for fname, info in manifest["files"].items():
            fpath = data_dir / fname
            if not fpath.exists():
                issues.append(f"Missing manifest file: {fname}")
                continue
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            expected_sha = info.get("sha256")
            if expected_sha and actual_sha != expected_sha:
                issues.append(f"SHA mismatch for {fname}: expected {expected_sha}, got {actual_sha}")

    # 1. Verify per-document SHA-256 and group connected components across shared identifiers
    parent: Dict[str, str] = {d["doc_id"]: d["doc_id"] for d in documents}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    bucket_owners: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for d in documents:
        did = d["doc_id"]
        actual_raw_sha = hashlib.sha256(str(d.get("raw_text") or "").encode("utf-8")).hexdigest()
        if actual_raw_sha != d.get("raw_sha256"):
            issues.append(f"Document raw_sha256 mismatch for {did}")

        for spk in d.get("speaker_ids") or []:
            bucket_owners[("speaker", str(spk))].append(did)
        for key_field in ("conversation_id", "family_id", "template_id"):
            val = d.get(key_field)
            if val:
                bucket_owners[(key_field, str(val))].append(did)

    for _, members in bucket_owners.items():
        first = members[0]
        for other in members[1:]:
            union(first, other)

    comp_splits: Dict[str, Set[str]] = defaultdict(set)
    for d in documents:
        comp_splits[find(d["doc_id"])].add(str(d.get("split")))

    split_leakages: List[str] = []
    for root_id, sp_set in comp_splits.items():
        if len(sp_set) > 1:
            split_leakages.append(f"Connected component {root_id} spans multiple splits: {sorted(sp_set)}")
            issues.append(split_leakages[-1])

    # 2. Cross-split exact hash and 5-gram Jaccard near-duplicate check
    split_hashes: Dict[str, Set[str]] = defaultdict(set)
    docs_by_split: Dict[str, List[Tuple[str, Set[Tuple[str, ...]]]]] = defaultdict(list)
    for d in documents:
        sp = str(d.get("split"))
        split_hashes[sp].add(str(d.get("raw_sha256")))
        docs_by_split[sp].append((d["doc_id"], _token_5grams(d.get("raw_text", ""))))

    splits_present = sorted(split_hashes.keys())
    for i in range(len(splits_present)):
        for j in range(i + 1, len(splits_present)):
            sa, sb = splits_present[i], splits_present[j]
            if split_hashes[sa] & split_hashes[sb]:
                msg = f"Identical raw_sha256 shared across splits {sa} and {sb}"
                split_leakages.append(msg)
                issues.append(msg)
            for id_a, ga in docs_by_split[sa]:
                if not ga:
                    continue
                for id_b, gb in docs_by_split[sb]:
                    if not gb:
                        continue
                    jac = len(ga & gb) / float(len(ga | gb))
                    if jac >= 0.70:
                        msg = f"Near-duplicate cross-split docs ({id_a} vs {id_b}): 5-gram Jaccard={jac:.3f}"
                        split_leakages.append(msg)
                        issues.append(msg)

    # 3. Gold span bounds & case-split consistency check
    invalid_gold_spans = 0
    for c in cases:
        cid = c["case_id"]
        doc = doc_map.get(c["doc_id"])
        if doc is None:
            invalid_gold_spans += 1
            issues.append(f"Case {cid} references unknown doc_id {c['doc_id']}")
            continue
        if c.get("split") != doc.get("split"):
            split_leakages.append(f"Case {cid} split != doc split")
            issues.append(split_leakages[-1])
        raw = doc["raw_text"]
        cs, ce = c.get("char_start"), c.get("char_end")
        ls, le = c.get("line_start"), c.get("line_end")
        lines = raw.splitlines()
        if (
            not isinstance(cs, int)
            or not isinstance(ce, int)
            or cs < 0
            or ce <= cs
            or ce > len(raw)
            or not isinstance(ls, int)
            or not isinstance(le, int)
            or ls < 1
            or le < ls
            or le > max(1, len(lines))
        ):
            invalid_gold_spans += 1
            issues.append(f"Invalid line/char span on case {cid}")
        elif c.get("gold_spans"):
            expected_txt = c["gold_spans"][0].get("text")
            if expected_txt is not None and raw[cs:ce] != expected_txt:
                invalid_gold_spans += 1
                issues.append(f"Span text mismatch on case {cid}")

        if c.get("task") == "negation_reversal":
            ms = c.get("marker_span") or {}
            mcs, mce = ms.get("doc_char_start"), ms.get("doc_char_end")
            if mcs is None or mce is None or raw[mcs:mce] != ms.get("text"):
                invalid_gold_spans += 1
                issues.append(f"Invalid marker_span on negation case {cid}")

    return {
        "ok": len(issues) == 0,
        "split_leakage_count": len(split_leakages),
        "invalid_gold_spans_count": invalid_gold_spans,
        "issues": issues,
    }


def _evaluate_speaker_attribution(
    split_cases: Sequence[Dict[str, Any]],
    doc_map: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Run production segment_passages_with_provenance per doc and match against each passage case."""
    passages_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for c in split_cases:
        did = c["doc_id"]
        if did not in passages_by_doc:
            doc = doc_map[did]
            passages_by_doc[did] = segment_passages_with_provenance(
                doc["raw_text"],
                target_name=doc["target_id"],
                source_id=did,
            )

    rows: List[Dict[str, Any]] = []
    explicit_interlocutor_false_attr = 0
    for c in split_cases:
        did = c["doc_id"]
        ls, le = int(c["line_start"]), int(c["line_end"])
        matched_passages = [
            p for p in passages_by_doc[did]
            if int(p["line_start"]) <= le and int(p["line_end"]) >= ls
        ]
        pred_target = any(p.get("speaker") == "TARGET_PRIMARY" for p in matched_passages)
        pred_label = "TARGET_PRIMARY" if pred_target else "NON_TARGET"
        gold_label = c["gold_label"]
        if (
            gold_label == "NON_TARGET"
            and pred_label == "TARGET_PRIMARY"
            and any(ph in (c.get("phenomena") or []) for ph in ("interviewer_question", "interlocutor_reset"))
        ):
            explicit_interlocutor_false_attr += 1
        rows.append({**c, "pred_label": pred_label})
    return rows, explicit_interlocutor_false_attr


def _evaluate_reported_exclusion(
    split_cases: Sequence[Dict[str, Any]],
    doc_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for c in split_cases:
        doc = doc_map[c["doc_id"]]
        ls, le = int(c["line_start"]), int(c["line_end"])
        snippet = doc["raw_text"][c["char_start"] : c["char_end"]]
        doc_passages = segment_passages_with_provenance(
            doc["raw_text"],
            target_name=doc["target_id"],
            source_id=doc["doc_id"],
        )
        matched = [p for p in doc_passages if int(p["line_start"]) <= le and int(p["line_end"]) >= ls]
        role_excluded = any(p.get("speaker") in ("REPORTED_SPEECH", "THIRD_PARTY_NARRATIVE", "INTERLOCUTOR_CONTEXT") for p in matched)
        is_rep = is_reported_indirect_speech(snippet) or role_excluded
        pred_label = "reported_to_exclude" if is_rep else "direct_target_speech"
        rows.append({**c, "pred_label": pred_label})
    return rows


def _evaluate_quote_verification(
    split_cases: Sequence[Dict[str, Any]],
    doc_map: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    rows: List[Dict[str, Any]] = []
    unsupported_to_verbatim = 0
    for c in split_cases:
        cand = str(c.get("candidate_quote") or "")
        doc_ids = c.get("corpus_doc_ids") or [c["doc_id"]]
        if len(doc_ids) == 1:
            did = doc_ids[0]
            doc = doc_map[did]
            res = verify_quote_in_document(cand, doc["raw_text"], source_id=did, target_name=doc["target_id"])
        else:
            primary_target = doc_map[c["doc_id"]]["target_id"]
            res = verify_quote_across_corpus(
                cand,
                [(did, doc_map[did]["raw_text"]) for did in doc_ids],
                target_name=primary_target,
            )
        pred_label = str(res["match_type"])
        gold_label = str(c["gold_label"])
        if gold_label == "unsupported" and pred_label == "verbatim":
            unsupported_to_verbatim += 1

        loc_ok = False
        reconstruct_ok = False
        if pred_label in ("verbatim", "approximate"):
            source_ok = res.get("source_id") == c["doc_id"]
            span_ok = (
                res.get("line_start") is not None
                and int(res["line_start"]) == int(c["line_start"])
                and not res.get("span_ambiguous", False)
            )
            loc_ok = bool(source_ok and span_ok)
            rcs, rce = res.get("raw_char_start"), res.get("raw_char_end")
            if rcs is not None and rce is not None and res.get("reconstructed_span"):
                raw_slice = doc_map[c["doc_id"]]["raw_text"][rcs:rce]
                reconstruct_ok = raw_slice.lower() == str(res["reconstructed_span"]).lower()

        rows.append({
            **c,
            "pred_label": pred_label,
            "location_correct": loc_ok,
            "raw_reconstructed": reconstruct_ok,
        })
    return rows, unsupported_to_verbatim


def _evaluate_negation_reversal(
    split_cases: Sequence[Dict[str, Any]],
    doc_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for c in split_cases:
        doc = doc_map[c["doc_id"]]
        passage = doc["raw_text"][c["char_start"] : c["char_end"]]
        ms = c.get("marker_span") or {}
        p_start = int(ms.get("passage_char_start", 0))
        p_end = int(ms.get("passage_char_end", len(passage)))
        res = FeatureExtractor.evaluate_marker_negation(passage, (p_start, p_end))
        rows.append({**c, "pred_label": str(res["label"])})
    return rows


def _summarize_task_slice(
    task: str,
    rows: Sequence[Dict[str, Any]],
    ann_pairs_by_case: Dict[str, Tuple[str, str]],
    doc_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    docs_count = len({r["doc_id"] for r in rows})
    families_count = len({doc_map[r["doc_id"]]["family_id"] for r in rows})
    pairs = [ann_pairs_by_case[r["case_id"]] for r in rows if r["case_id"] in ann_pairs_by_case]
    kappa_info = compute_cohens_kappa(pairs)

    y_true = [r["gold_label"] for r in rows]
    y_pred = [r["pred_label"] for r in rows]
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for yt, yp in zip(y_true, y_pred):
        confusion[yt][yp] += 1

    base: Dict[str, Any] = {
        "n_cases": len(rows),
        "documents_count": docs_count,
        "families_count": families_count,
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        "cohens_kappa": kappa_info,
    }

    if task == "speaker_attribution":
        tp = sum(1 for r in rows if r["gold_label"] == "TARGET_PRIMARY" and r["pred_label"] == "TARGET_PRIMARY")
        fp = sum(1 for r in rows if r["gold_label"] == "NON_TARGET" and r["pred_label"] == "TARGET_PRIMARY")
        fn = sum(1 for r in rows if r["gold_label"] == "TARGET_PRIMARY" and r["pred_label"] == "NON_TARGET")
        gold_non_target = sum(1 for r in rows if r["gold_label"] == "NON_TARGET")
        far = round(fp / float(gold_non_target), 4) if gold_non_target > 0 else None
        prf = _binary_prf(tp, fp, fn)
        base.update({
            "false_attribution_rate_far": far,
            "far_numerator": fp,
            "far_denominator": gold_non_target,
            "far_ci_95": wilson_interval(fp, gold_non_target),
            "target_class_metrics": prf,
            "target_f1_family_bootstrap_ci_95": _family_bootstrap_ci(
                rows,
                lambda sub: _binary_prf(
                    sum(1 for x in sub if x["gold_label"] == "TARGET_PRIMARY" and x["pred_label"] == "TARGET_PRIMARY"),
                    sum(1 for x in sub if x["gold_label"] == "NON_TARGET" and x["pred_label"] == "TARGET_PRIMARY"),
                    sum(1 for x in sub if x["gold_label"] == "TARGET_PRIMARY" and x["pred_label"] == "NON_TARGET"),
                )["f1"],
            ),
        })
    elif task == "reported_exclusion":
        tp = sum(1 for r in rows if r["gold_label"] == "reported_to_exclude" and r["pred_label"] == "reported_to_exclude")
        fp = sum(1 for r in rows if r["gold_label"] == "direct_target_speech" and r["pred_label"] == "reported_to_exclude")
        fn = sum(1 for r in rows if r["gold_label"] == "reported_to_exclude" and r["pred_label"] == "direct_target_speech")
        gold_direct = sum(1 for r in rows if r["gold_label"] == "direct_target_speech")
        false_excl = round(fp / float(gold_direct), 4) if gold_direct > 0 else None
        base.update({
            "reported_exclusion_metrics": _binary_prf(tp, fp, fn),
            "direct_speech_false_exclusion_rate": false_excl,
            "direct_false_exclusion_ci_95": wilson_interval(fp, gold_direct),
        })
    elif task == "quote_verification":
        labels = ("verbatim", "approximate", "unsupported")
        per_class = {
            lbl: _binary_prf(
                sum(1 for r in rows if r["gold_label"] == lbl and r["pred_label"] == lbl),
                sum(1 for r in rows if r["gold_label"] != lbl and r["pred_label"] == lbl),
                sum(1 for r in rows if r["gold_label"] == lbl and r["pred_label"] != lbl),
            )
            for lbl in labels
        }
        macro_f1 = _macro_f1(y_true, y_pred, labels)
        verbatim_gold = [r for r in rows if r["gold_label"] == "verbatim" and r["pred_label"] == "verbatim"]
        loc_hits = sum(1 for r in verbatim_gold if r.get("location_correct"))
        rec_hits = sum(1 for r in verbatim_gold if r.get("raw_reconstructed"))
        u_to_v = sum(1 for r in rows if r["gold_label"] == "unsupported" and r["pred_label"] == "verbatim")
        base.update({
            "per_class_metrics": per_class,
            "macro_f1": macro_f1,
            "macro_f1_family_bootstrap_ci_95": _family_bootstrap_ci(
                rows,
                lambda sub: _macro_f1([x["gold_label"] for x in sub], [x["pred_label"] for x in sub], labels),
            ),
            "unsupported_to_verbatim_count": u_to_v,
            "verbatim_location_accuracy": round(loc_hits / float(len(verbatim_gold)), 4) if verbatim_gold else None,
            "verbatim_raw_reconstruction_rate": round(rec_hits / float(len(verbatim_gold)), 4) if verbatim_gold else None,
        })
    elif task == "negation_reversal":
        tp = sum(1 for r in rows if r["gold_label"] == "reversed" and r["pred_label"] == "reversed")
        fp = sum(1 for r in rows if r["gold_label"] != "reversed" and r["pred_label"] == "reversed")
        fn = sum(1 for r in rows if r["gold_label"] == "reversed" and r["pred_label"] != "reversed")
        indet = [r for r in rows if r["gold_label"] == "indeterminate"]
        forced = sum(1 for r in indet if r["pred_label"] != "indeterminate")
        decidable = [r for r in rows if r["gold_label"] in ("reversed", "not_reversed")]
        dec_correct = sum(1 for r in decidable if r["pred_label"] == r["gold_label"])
        base.update({
            "reversal_metrics": _binary_prf(tp, fp, fn),
            "decidable_accuracy": round(dec_correct / float(len(decidable)), 4) if decidable else None,
            "decidable_accuracy_ci_95": wilson_interval(dec_correct, len(decidable)),
            "indeterminate_forced_direction_rate": round(forced / float(len(indet)), 4) if indet else None,
        })

    return base


def _git_head_sha(repo_root: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def evaluate_benchmark(
    split: str = "dev",
    *,
    allow_heldout_eval: bool = False,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Run independent TR/EN/mixed benchmark evaluation for the requested split."""
    if split not in ("dev", "heldout"):
        raise ValueError(f"Split must be 'dev' or 'heldout', got '{split}'.")
    if split == "heldout" and not allow_heldout_eval:
        raise ValueError(
            "Evaluating the frozen 'heldout' split requires --allow-heldout-eval explicitly "
            "to preserve anti-tuning discipline."
        )

    documents, cases, annotations, manifest = load_benchmark_bundle(data_dir)
    integrity = verify_split_integrity(documents, cases, annotations, manifest, data_dir=data_dir)
    if not integrity["ok"]:
        raise RuntimeError(f"Benchmark split/span integrity check failed: {integrity['issues']}")

    doc_map = {d["doc_id"]: d for d in documents}
    split_cases = [c for c in cases if c.get("split") == split]

    ann_by_case: Dict[str, Dict[str, str]] = defaultdict(dict)
    for ann in annotations:
        if ann.get("split") == split:
            ann_by_case[ann["case_id"]][ann["annotator_id"]] = ann["label"]
    ann_pairs: Dict[str, Tuple[str, str]] = {
        cid: (pair["ann_independent_1"], pair["ann_independent_2"])
        for cid, pair in ann_by_case.items()
        if "ann_independent_1" in pair and "ann_independent_2" in pair
    }

    by_task_in: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in split_cases:
        by_task_in[c["task"]].append(c)

    spk_rows, explicit_interlocutor_false_attr = _evaluate_speaker_attribution(by_task_in.get("speaker_attribution", []), doc_map)
    rep_rows = _evaluate_reported_exclusion(by_task_in.get("reported_exclusion", []), doc_map)
    q_rows, unsupported_to_verbatim = _evaluate_quote_verification(by_task_in.get("quote_verification", []), doc_map)
    neg_rows = _evaluate_negation_reversal(by_task_in.get("negation_reversal", []), doc_map)

    eval_map: Dict[str, List[Dict[str, Any]]] = {
        "speaker_attribution": spk_rows,
        "reported_exclusion": rep_rows,
        "quote_verification": q_rows,
        "negation_reversal": neg_rows,
    }

    tasks_report: Dict[str, Any] = {}
    for task_name, task_rows in eval_map.items():
        slices: Dict[str, Any] = {}
        for lang in ("tr", "en", "mixed"):
            lang_rows = [r for r in task_rows if r.get("language_gold") == lang]
            slices[lang] = _summarize_task_slice(task_name, lang_rows, ann_pairs, doc_map) if lang_rows else {"n_cases": 0, "status": "NO_CASES"}
        slices["all"] = _summarize_task_slice(task_name, task_rows, ann_pairs, doc_map) if task_rows else {"n_cases": 0, "status": "NO_CASES"}
        tasks_report[task_name] = slices

    repo_root = Path(__file__).resolve().parent.parent
    floors = manifest.get("release_sample_floors") or {}
    spk_all = tasks_report["speaker_attribution"]["all"]
    sample_sufficiency = {
        "speaker_attribution_non_target_per_lang_target": floors.get("speaker_attribution_non_target_per_lang", 200),
        "meets_full_release_sample_floors": all(
            tasks_report["speaker_attribution"].get(lang, {}).get("far_denominator", 0) >= floors.get("speaker_attribution_non_target_per_lang", 200)
            for lang in ("tr", "en")
        ),
        "dev_non_target_counts": {
            lang: tasks_report["speaker_attribution"].get(lang, {}).get("far_denominator", 0)
            for lang in ("tr", "en", "mixed", "all")
        },
        "overall_far": spk_all.get("false_attribution_rate_far"),
    }

    critical_failures = {
        "split_leakage_count": integrity["split_leakage_count"],
        "invalid_gold_spans_count": integrity["invalid_gold_spans_count"],
        "unsupported_to_verbatim_count": unsupported_to_verbatim,
        "explicit_interlocutor_false_attribution_count": explicit_interlocutor_false_attr,
    }

    return {
        "benchmark_name": manifest.get("benchmark_name", "tr_en_v1"),
        "dataset_version": manifest.get("dataset_version"),
        "guideline_version": manifest.get("guideline_version"),
        "manifest_files": manifest.get("files"),
        "code_sha": _git_head_sha(repo_root),
        "split": split,
        "integrity": integrity,
        "critical_failures": critical_failures,
        "sample_sufficiency": sample_sufficiency,
        "tasks": tasks_report,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run who?? independent TR/EN/mixed benchmark.")
    parser.add_argument("--split", default="dev", choices=["dev", "heldout"], help="Dataset split to evaluate")
    parser.add_argument("--allow-heldout-eval", action="store_true", help="Required flag to score frozen heldout split")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to benchmark dataset directory")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON file path to write report")
    args = parser.parse_args(argv)

    report = evaluate_benchmark(
        split=args.split,
        allow_heldout_eval=args.allow_heldout_eval,
        data_dir=args.data_dir,
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        print(payload)
    return 0 if all(v == 0 for v in report["critical_failures"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
