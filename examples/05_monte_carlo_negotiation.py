"""
05_monte_carlo_negotiation.py - Monte Carlo Negotiation Simulator
===================================================================
Executes a multi-iteration stochastic simulation perturbing counterparty leverage,
deadline pressure, information asymmetry, and reputation risk against Target X's
cognitive psychometrics (Loss Aversion, Machiavellianism, Need for Closure).

With an AI provider this runs the evidence-bootstrap ensemble: the twin reacts to the scenario several
times, each time grounded in a different slice of the subject's own passages, and the example prints the
stance distribution, agreement and cited passages.
Without an AI provider this runs the experimental heuristic sweep: each branch gets a score from
hand-set heuristic weights and a softmax turns the scores into probabilities.
The 4 negotiation branches:
1. REJECT_AND_COUNTER (Normative counter-offer)
2. STRATEGIC_CONCESSION (Guarded conditional acceptance)
3. SUBGAME_EQUILIBRIUM_ACCEPT (Pareto-aligned convergence)
4. DEADLOCK_WALKAWAY (Unilateral walkaway / BATNA exercise)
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

    print(f"=== Monte Carlo Negotiation Simulation for {target_name} ===")
    print(f"Scenario: \"{scenario}\"\n")

    # With an LLM provider, simulate_monte_carlo runs the evidence-bootstrap ensemble
    # (one LLM call per sample, capped at 20). Offline it runs the heuristic sweep.
    # The two modes return different result schemas, so print whichever one came back.
    result = twin.simulate_monte_carlo(scenario, iterations=8, random_seed=42)

    if result.get("method") == "evidence_bootstrap_ensemble":
        print_ensemble(result)
    else:
        print_heuristic(result)


def _bar(share: float) -> str:
    n = int(round(share * 20))
    return "█" * n + "░" * (20 - n)


def print_ensemble(result):
    status = result.get("status")
    print(f"Mode: evidence-bootstrap ensemble | Status: {status}")
    if status != "OK":
        print(f"  {result.get('message', 'No result.')}")
        return

    print(f"Samples: {result.get('samples_run')} | Evidence pool: {result.get('evidence_pool_size')} passages\n")
    print("--- 🎲 Stance Distribution (agreement across evidence slices, not a calibrated probability) ---")
    dom = result.get("dominant_stance")
    for stance, share in sorted(result.get("stance_distribution", {}).items(), key=lambda x: x[1], reverse=True):
        star = " ★" if stance == dom else ""
        print(f"  {stance:<28} [{_bar(share)}] {share*100:>5.1f}%{star}")

    print(f"\nAgreement: {result.get('agreement')} | Normalized entropy: {result.get('normalized_entropy')}")
    print(f"Citation validity: {result.get('citation_validity')} | Verdict: {result.get('verdict')}")

    support = result.get("stance_support", {}).get(dom, {})
    if support:
        print(f"\n--- 💬 Example reaction for {dom} ---")
        print(f"  {support.get('example_reaction')}")
        for p in support.get("top_passages", [])[:2]:
            print(f"  [{p.get('ref')}] cited {p.get('times_cited')}x: {str(p.get('text', ''))[:160]}")
    print(f"\nNote: {result.get('interpretation')}")


def print_heuristic(result):
    print("Mode: experimental heuristic sweep (no AI provider)\n")
    print("--- 🎲 Decision Branch Distribution ---")
    probs = result.get("branch_probabilities", {})
    dom = result.get("dominant_branch", "")
    for branch, pct in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        star = " ★" if branch == dom else ""
        print(f"  {branch:<28} [{_bar(pct)}] {pct*100:>5.1f}%{star}")

    print("\n--- 📊 Heuristic Payoff Metrics ---")
    bounds = result.get("payoff_bounds", {})
    print(f"  Expected Heuristic Payoff (E[U]): {result.get('expected_nash_payoff')}")
    print(f"  Payoff Range: P10={bounds.get('p10')} | Median={bounds.get('median')} | P90={bounds.get('p90')}")

    sens = result.get("critical_sensitivity", {})
    print("\n--- ⚡ Critical Sensitivity Variable ---")
    print(f"  Driver: {sens.get('key_variable')}")
    print(f"  Analysis: {sens.get('finding')}")

    print("\n--- 💡 Strategic Negotiation Synthesis ---")
    print(result.get("strategic_synthesis"))
    tr = result.get("model_transparency", {})
    anchors = tr.get("matched_knowledge_graph_anchors", [])
    print(f"\nModel Type: {tr.get('model_type')} | Matched KG Anchors: {', '.join(anchors) if anchors else 'None'}")
    print(f"Epistemic Notice: {result.get('epistemic_qualification')}")

if __name__ == "__main__":
    main()
