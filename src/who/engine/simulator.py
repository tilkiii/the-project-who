"""
Scenario simulation for who??: how the person might react, written by the AI provider from the person's own
passages. `simulate --monte-carlo` repeats that over random samples of the passages (ensemble_simulator.py).

The older heuristic model that scored actions with hand-set weights was removed in 1.8.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from who.config import ProviderCallError, call_llm
from who.engine.provider_gate import provider_failed, provider_missing, requires_provider
from who.utils.logger import get_logger

MAX_ENSEMBLE_SAMPLES = 20

logger = get_logger("who.engine.simulator")


class Simulator:
    """How the person might react to a scenario, from their own passages (needs an AI provider)."""

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs

    def simulate_scenario(self, scenario: str) -> Dict[str, Any]:
        """
        How the person might react to a scenario, written by the AI provider from the passages of the person's
        own texts that relate to it. The result is the model's answer and those passages; it has no score.

        Without a provider the status is REQUIRES_LLM_PROVIDER, and a failed call gives PROVIDER_FAILED:
        nothing is generated in either case.
        """
        from who.engine.ensemble_simulator import EnsembleSimulator

        base: Dict[str, Any] = {"target_name": self.target_name, "scenario": scenario, "method": "grounded_reaction"}
        if provider_missing():
            return {**base, **requires_provider("simulate")}
        pool = EnsembleSimulator(self.target_name, self.dirs).retrieve_evidence_pool(scenario, pool_size=6)
        if not pool:
            return {
                **base,
                "status": "INSUFFICIENT_EVIDENCE",
                "message": f"No passage of {self.target_name}'s own texts relates to this scenario, so there is nothing to base a reaction on.",
                "evidence_pool": [],
            }
        passages = "\n".join(f'[{p["ref"]}] "{p["text"]}"' for p in pool)
        system_prompt = (
            f"You describe how {self.target_name} might react to a situation, using only the passages from "
            f"{self.target_name}'s own texts that you are given.\n"
            "- Cite the passages you rely on as [Q1], [Q2].\n"
            "- If the passages do not show how the person would react, say so plainly instead of guessing.\n"
            "- Do not give percentages or probabilities.\n"
            "- Answer in the language of the scenario, in a few short paragraphs."
        )
        user_prompt = f"SITUATION: {scenario}\n\nPASSAGES:\n{passages}"
        try:
            answer = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.3, fallback=False)
        except ProviderCallError as exc:
            return {**base, **provider_failed(exc), "evidence_pool": pool}
        cited = sorted({ref.upper() for ref in re.findall(r"\[(Q\d+)\]", answer or "", flags=re.IGNORECASE)})
        valid = {p["ref"] for p in pool}
        return {
            **base,
            "status": "OK",
            "simulation_analysis": answer,
            "evidence_pool": pool,
            "cited_passages": [ref for ref in cited if ref in valid],
            "invalid_citations": [ref for ref in cited if ref not in valid],
        }

    def simulate_monte_carlo(
        self,
        scenario: str,
        iterations: int = 25,
        parameter_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        random_seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """
        Several reactions of the twin, each from a different random sample of the person's passages
        (`simulate --monte-carlo`). Needs an AI provider; the result is the spread of the stances.
        parameter_ranges belonged to the removed heuristic model; it is ignored so that old calls still work.
        """
        if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1:
            raise ValueError(f"iterations must be a positive integer >= 1, got {iterations!r}")

        if provider_missing():
            return {"target_name": self.target_name, "scenario": scenario, "method": "evidence_bootstrap_ensemble",
                    **requires_provider("simulate --monte-carlo"), "samples_run": 0}
        from who.engine.ensemble_simulator import EnsembleSimulator

        return EnsembleSimulator(self.target_name, self.dirs).simulate(
            scenario,
            samples=min(iterations, MAX_ENSEMBLE_SAMPLES),
            random_seed=random_seed,
        )
