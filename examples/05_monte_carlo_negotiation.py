"""
05_monte_carlo_negotiation.py - Monte Carlo Negotiation Simulator
===================================================================
Executes a multi-iteration stochastic simulation perturbing counterparty leverage,
deadline pressure, information asymmetry, and reputation risk against Target X's
cognitive psychometrics (Loss Aversion, Machiavellianism, Need for Closure).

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

    # Run 30 stochastic iterations
    result = twin.simulate_monte_carlo(scenario, iterations=30, random_seed=42)

    print("--- 🎲 Decision Branch Probability Distribution ---")
    probs = result.get("branch_probabilities", {})
    dom = result.get("dominant_branch", "")
    for branch, pct in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        bar_len = int(pct * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        star = " ★ [MOST LIKELY]" if branch == dom else ""
        print(f"  {branch:<28} [{bar}] {pct*100:>5.1f}%{star}")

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
