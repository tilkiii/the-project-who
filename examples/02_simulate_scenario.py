"""
02_simulate_scenario.py - How might the person react?
======================================================
The AI provider describes how Target X might react to a scenario, using only the passages of
Target X's texts that relate to it, and cites them. Needs an AI provider: without one the result
has status REQUIRES_LLM_PROVIDER and nothing is generated.
"""

import json
import sys

from who import CognitiveTwin


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    target_name = "Target X"
    twin = CognitiveTwin(target_name)

    scenario = (
        "Counterpart consortium demands an immediate equity share of forty percent with unilateral "
        "veto power over protocol upgrades, threatening to fork the network if rejected within 24 hours."
    )

    print(f"=== Simulating Scenario against {target_name} ===")
    print(f"Scenario Proposition:\n{scenario}\n")

    result = twin.simulate_scenario(scenario)
    if result.get("status") != "OK":
        print(f"{result.get('status')}: {result.get('message')}")
        return
    print(result["simulation_analysis"])
    print("\nPassages given to the model:")
    print(json.dumps(result["evidence_pool"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
