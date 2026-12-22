"""
Evidence-bootstrap ensemble simulation for who??.

Replaces the heuristic Monte Carlo sweep when an LLM provider is active.

Method
------
1. Retrieve a pool of the target's own primary passages relevant to the scenario
   (vector search + lexical fallback, target speaker only).
2. Draw ``samples`` bootstrap subsets of that pool (with replacement, shuffled order).
   Each subset is a different, equally plausible view of "what the subject has said
   that bears on this".
3. For each subset, ask the twin (LLM) to react to the scenario using ONLY those
   passages, and to label its stance as one of a fixed set of options, citing passage ids.
4. Aggregate: stance distribution, agreement (modal share), normalized entropy,
   citation validity, representative reactions and the passages behind each stance.

What the numbers mean
---------------------
The distribution measures how stable the twin's reaction is across different slices
of the subject's own evidence. High agreement means the corpus points one way;
a spread means the corpus is mixed or thin on this topic. It is NOT a calibrated
probability that the real person will act this way.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from who.config import ProviderCallError, call_llm, settings
from who.engine.claim_verifier import decompose, passage_sentences, stance_contradiction
from who.engine.provider_gate import provider_failed, provider_missing, requires_provider
from who.utils.logger import get_logger
from who.utils.translation import search_across_languages
from who.vault.vector_embedder import VectorEmbedder

logger = get_logger("who.engine.ensemble")

STANCES = ["ACCEPT", "COUNTER", "CONCEDE", "WALK_AWAY", "INSUFFICIENT_EVIDENCE"]
STANCE_DESCRIPTIONS = {
    "ACCEPT": "accepts the proposal essentially as stated",
    "COUNTER": "rejects the current terms but proposes conditions or a counter-offer",
    "CONCEDE": "reluctantly goes along, giving up something they care about",
    "WALK_AWAY": "refuses outright and disengages",
    "INSUFFICIENT_EVIDENCE": "the passages do not say enough to judge",
}
MIN_POOL_SIZE = 2
MIN_RELEVANCE = 0.25

SYSTEM_PROMPT = (
    "You simulate how a specific real person would react to a scenario, using ONLY the passages "
    "of their own words provided to you. Do not use outside knowledge about them. If the passages "
    "do not bear on the scenario, choose INSUFFICIENT_EVIDENCE. Reply with a single JSON object and nothing else."
)


def _normalized_entropy(counts: Dict[str, int], k: int) -> float:
    total = sum(counts.values())
    if total == 0 or k <= 1:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c:
            p = c / total
            h -= p * math.log(p)
    return round(h / math.log(k), 4)


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


class EnsembleSimulator:
    """Evidence-bootstrap ensemble of twin reactions to a scenario."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.vector_store = VectorEmbedder(target_name, chroma_dir=self.dirs.chroma_dir)

    # ----------------------------------------------------------- retrieval
    def retrieve_evidence_pool(self, scenario: str, pool_size: int = 10) -> List[Dict[str, Any]]:
        pool: List[Dict[str, Any]] = []
        seen: set[str] = set()

        def _add(item: Dict[str, Any], origin: str) -> None:
            text = " ".join(str(item.get("text") or "").split())
            meta = item.get("metadata") or {}
            if not text or text in seen:
                return
            # Missing speaker = unknown attribution; never admit it into the evidence pool.
            if meta.get("speaker") != "TARGET_PRIMARY":
                return
            if not meta.get("source_id"):
                return
            if float(item.get("similarity_score", 0.0)) < MIN_RELEVANCE:
                return
            seen.add(text)
            pool.append({
                "text": text,
                "source_id": meta.get("source_id"),
                "passage_id": meta.get("passage_id"),
                "similarity_score": round(float(item.get("similarity_score", 0.0)), 3),
                "retrieval": origin,
            })

        for item in self.vector_store.search_similar(scenario, top_k=pool_size):
            _add(item, "vector")
        if len(pool) < pool_size and self.dirs.raw_data_dir.exists():
            for item in search_across_languages(
                self.dirs.raw_data_dir, scenario, self.target_name, top_k=pool_size
            ):
                _add(item, "lexical")
                if len(pool) >= pool_size:
                    break

        for idx, item in enumerate(pool, start=1):
            item["ref"] = f"Q{idx}"
        return pool

    # ------------------------------------------------------------ sampling
    def _build_prompt(self, scenario: str, passages: List[Dict[str, Any]]) -> str:
        passage_block = "\n".join(f"[{p['ref']}] {p['text']}" for p in passages)
        options = "\n".join(f"- {k}: {v}" for k, v in STANCE_DESCRIPTIONS.items())
        return (
            f"Person: {self.target_name}\n\n"
            f"Passages of their own words:\n{passage_block}\n\n"
            f"Scenario:\n{scenario}\n\n"
            f"Stance options:\n{options}\n\n"
            "Return JSON with keys:\n"
            '  "stance": one of the option names above,\n'
            '  "reaction": 1-3 sentences in the person\'s own voice and in the language of the scenario,\n'
            '  "cited": list of passage refs (e.g. ["Q2","Q5"]) that support the stance,\n'
            '  "reasoning": one sentence on why those passages imply this stance.'
        )

    def _run_sample(self, scenario: str, passages: List[Dict[str, Any]]) -> Dict[str, Any]:
        raw = call_llm(self._build_prompt(scenario, passages), system_prompt=SYSTEM_PROMPT, max_tokens=1024, fallback=False)
        parsed = _parse_json_object(raw)
        valid_refs = {p["ref"] for p in passages}
        if not parsed or str(parsed.get("stance", "")).upper() not in STANCES:
            return {"stance": "UNPARSEABLE", "reaction": (raw or "")[:300], "cited": [], "invalid_citations": [],
                    "rejection_reason": "unparseable_output"}
        proposed = str(parsed["stance"]).upper()
        cited_raw = parsed.get("cited")
        result = {
            "stance": proposed,
            "reaction": str(parsed.get("reaction", "")).strip(),
            "reasoning": str(parsed.get("reasoning", "")).strip(),
            "cited": [],
            "invalid_citations": [],
        }
        if cited_raw is None:
            cited_raw = []
        if not isinstance(cited_raw, list):
            result.update(stance="INVALID_SAMPLE", proposed_stance=proposed,
                          rejection_reason="cited_not_a_list", invalid_citations=[str(cited_raw)])
            return result
        cited = [str(c).strip() for c in cited_raw if isinstance(c, (str, int))]
        result["cited"] = [c for c in cited if c in valid_refs]
        result["invalid_citations"] = [c for c in cited if c not in valid_refs]
        # A stance vote counts only when it is tied to shown passages and invents none.
        if result["invalid_citations"]:
            result.update(stance="INVALID_SAMPLE", proposed_stance=proposed, rejection_reason="invalid_citation")
        elif proposed != "INSUFFICIENT_EVIDENCE" and not result["cited"]:
            result.update(stance="INVALID_SAMPLE", proposed_stance=proposed, rejection_reason="no_citation")
        else:
            shown = [s for p in passages for s in passage_sentences(p["text"])]
            name_parts = re.findall(r"[^\W_]+", self.target_name.lower())
            conflict = next(
                (c for part in decompose(result["reaction"]) if (c := stance_contradiction(part, shown, name_parts))), None
            )
            if conflict:
                # The reaction says the opposite of what the subject wrote; a citation does not repair that.
                result.update(stance="INVALID_SAMPLE", proposed_stance=proposed,
                              rejection_reason="reaction_contradicts_evidence", contradicted_passage=conflict)
        return result

    # ------------------------------------------------------------- public
    def simulate(
        self,
        scenario: str,
        samples: int = 12,
        subset_size: int = 5,
        pool_size: int = 10,
        random_seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
            raise ValueError(f"samples must be a positive integer >= 1, got {samples!r}")

        base: Dict[str, Any] = {
            "target_name": self.target_name,
            "scenario": scenario,
            "method": "evidence_bootstrap_ensemble",
            "interpretation": (
                "The counts show how often the twin took each stance when it was given different random samples of "
                "the person's own passages. They show how consistent the texts are, not the chance that the person acts so."
            ),
        }

        if provider_missing():
            return {**base, **requires_provider("simulate --monte-carlo"), "samples_run": 0}

        pool = self.retrieve_evidence_pool(scenario, pool_size=pool_size)
        if len(pool) < MIN_POOL_SIZE:
            return {**base, "status": "INSUFFICIENT_EVIDENCE", "samples_run": 0, "evidence_pool": pool,
                    "message": f"Only {len(pool)} relevant primary passage(s) found; at least {MIN_POOL_SIZE} needed."}

        rng = random.Random(random_seed) if random_seed is not None else random.Random()
        k = max(1, min(subset_size, len(pool)))
        runs: List[Dict[str, Any]] = []
        for i in range(samples):
            # Bootstrap: sample with replacement, de-duplicate, shuffle presentation order.
            drawn = [pool[rng.randrange(len(pool))] for _ in range(k)]
            subset = list({p["ref"]: p for p in drawn}.values())
            rng.shuffle(subset)
            try:
                result = self._run_sample(scenario, subset)
            except ProviderCallError as exc:
                # A template in place of a failed call would be counted as a vote: stop instead.
                return {**base, **provider_failed(exc), "samples_run": i, "evidence_pool": pool}
            result["sample"] = i + 1
            result["passages_shown"] = [p["ref"] for p in subset]
            runs.append(result)

        counts = Counter(r["stance"] for r in runs)
        decided = {s: counts.get(s, 0) for s in STANCES}
        n = len(runs)
        valid_n = sum(decided.values())
        distribution = {s: round(c / n, 4) for s, c in decided.items()}
        for bad in ("UNPARSEABLE", "INVALID_SAMPLE"):
            if counts.get(bad):
                distribution[bad] = round(counts[bad] / n, 4)
        total_cites = sum(len(r["cited"]) + len(r["invalid_citations"]) for r in runs)
        invalid_cites = sum(len(r["invalid_citations"]) for r in runs)

        if valid_n == 0:
            return {
                **base,
                "status": "NO_VALID_SAMPLES",
                "provider": settings.active_provider,
                "samples_run": n,
                "valid_samples": 0,
                "subset_size": k,
                "evidence_pool_size": len(pool),
                "dominant_stance": None,
                "stance_distribution": distribution,
                "agreement": None,
                "verdict": "NO_VALID_SAMPLES",
                "citation_validity": round(1.0 - invalid_cites / total_cites, 4) if total_cites else None,
                "message": "No sample produced a parseable stance tied to valid passage citations.",
                "evidence_pool": pool,
                "runs": runs,
            }

        modal_stance, modal_count = max(decided.items(), key=lambda kv: kv[1])

        stance_support: Dict[str, Dict[str, Any]] = {}
        ref_to_passage = {p["ref"]: p for p in pool}
        for stance in STANCES:
            stance_runs = [r for r in runs if r["stance"] == stance]
            if not stance_runs:
                continue
            ref_counts = Counter(c for r in stance_runs for c in r["cited"])
            stance_support[stance] = {
                "share": distribution[stance],
                "example_reaction": stance_runs[0]["reaction"],
                "top_passages": [
                    {"ref": ref, "times_cited": cnt, "text": ref_to_passage[ref]["text"],
                     "source_id": ref_to_passage[ref]["source_id"]}
                    for ref, cnt in ref_counts.most_common(3)
                ],
            }

        # Agreement is measured over valid votes only; invalid samples are reported, not voted.
        agreement = round(modal_count / valid_n, 4)
        if valid_n / n < 0.5:
            verdict = "TOO_MANY_INVALID_SAMPLES"
        elif decided["INSUFFICIENT_EVIDENCE"] / valid_n >= 0.5:
            verdict = "EVIDENCE_TOO_THIN"
        elif agreement >= 0.75:
            verdict = "CONSISTENT"
        elif agreement >= 0.5:
            verdict = "LEANING"
        else:
            verdict = "MIXED_EVIDENCE"

        return {
            **base,
            "status": "OK",
            "provider": settings.active_provider,
            "samples_run": n,
            "valid_samples": valid_n,
            "subset_size": k,
            "evidence_pool_size": len(pool),
            "dominant_stance": modal_stance,
            "stance_distribution": distribution,
            "stance_counts": {st: int(c) for st, c in decided.items()},
            "citations_total": total_cites,
            "citations_invalid": invalid_cites,
            "agreement": agreement,
            "normalized_entropy": _normalized_entropy(decided, len(STANCES)),
            "verdict": verdict,
            "citation_validity": round(1.0 - invalid_cites / total_cites, 4) if total_cites else None,
            "stance_support": stance_support,
            "evidence_pool": pool,
            "runs": runs,
        }
