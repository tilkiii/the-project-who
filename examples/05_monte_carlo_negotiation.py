"""
05_monte_carlo_negotiation.py - Several reactions to one scenario
=================================================================
Asks the twin to react to a scenario several times, each time from a different random sample of
Target X's own passages, and counts the stances (accept, counter, concede, walk away, or "the texts
do not say"). The counts show how consistent the texts are, not the chance that the person acts so.

Needs an AI provider. Without one the result has status REQUIRES_LLM_PROVIDER and nothing is generated.
"""

import sys

from who import CognitiveTwin


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    target_name = "Target X"
    twin = CognitiveTwin(target_name)

    scenario = (
        "Hostile consortium proposes an acquisition requiring immediate transfer of core cryptographic keys "
        "and unilateral board veto, threatening aggressive public litigation and media campaign if not accepted within 48 hours."
    )

    print(f"=== Several reactions of {target_name} ===")
    print(f"Scenario: \"{scenario}\"\n")
    print_ensemble(twin.simulate_monte_carlo(scenario, iterations=8, random_seed=42))


def print_ensemble(result):
    status = result.get("status")
    print(f"Status: {status}")
    if status != "OK":
        print(f"  {result.get('message', 'No result.')}")
        return

    valid = result.get("valid_samples")
    print(f"Usable answers: {valid} of {result.get('samples_run')} | Passages: {result.get('evidence_pool_size')}\n")
    print("--- Stances ---")
    for stance, count in sorted((result.get("stance_counts") or {}).items(), key=lambda x: x[1], reverse=True):
        if count:
            print(f"  {stance:<24} {count} of {valid}")

    if result.get("citations_total"):
        good = result["citations_total"] - result.get("citations_invalid", 0)
        print(f"\nCitations pointing to a given passage: {good} of {result['citations_total']}")

    dom = result.get("dominant_stance")
    support = result.get("stance_support", {}).get(dom, {})
    if support:
        print(f"\n--- Example reaction ({dom}) ---")
        print(f"  {support.get('example_reaction')}")
        for p in support.get("top_passages", [])[:2]:
            print(f"  [{p.get('ref')}] cited {p.get('times_cited')} times: {str(p.get('text', ''))[:160]}")
    print(f"\nNote: {result.get('interpretation')}")


if __name__ == "__main__":
    main()
