"""
Scenario simulation for who??: how the person might react, written by the AI provider from the person's own
passages. `simulate --monte-carlo` repeats that over random samples of the passages (ensemble_simulator.py).

The older heuristic paths (_heuristic_simulate_scenario, _heuristic_sweep) score actions with hand-set weights.
No command, SDK or MCP call uses them any more; they are removed in 1.8.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from who.config import ProviderCallError, call_llm
from who.engine.evaluator import ProfileEvaluator
from who.engine.provider_gate import provider_failed, provider_missing, requires_provider
from who.engine.simulation.context import SimulatorContextMixin
from who.engine.simulation.scoring import SimulatorScoringMixin
from who.engine.simulation.softmax import (
    _round_simplex,  # noqa: F401  (re-export)
    compute_softmax_action_distribution,  # noqa: F401  (re-export)
)
from who.utils.logger import get_logger

MAX_ENSEMBLE_SAMPLES = 20

logger = get_logger("who.engine.simulator")


# Backward-compatible alias (old, physics-flavoured name for the same softmax).
compute_boltzmann_gibbs_distribution = compute_softmax_action_distribution


class Simulator(SimulatorContextMixin, SimulatorScoringMixin):
    """Simulates plausible behavioral reactions and counter-moves under explicit scenario assumptions."""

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

    def _heuristic_simulate_scenario(self, scenario: str) -> Dict[str, Any]:
        """
        Pre-1.7 single-pass simulation with hand-tuned weights. No command, SDK or MCP call uses it; it stays
        until the cleanup in 1.8.
        """
        logger.info(f"Simulating reaction for {self.target_name} on scenario: '{scenario[:60]}...'")
        mindset_text, skill_data, features_data, graph_metrics = self._load_profile_context()
        knowledge_graph = self._load_knowledge_graph()
        b_prof = skill_data.get("behavioral_profile", {})
        psychometrics = b_prof.get("extended_psychometrics", {})
        cog_style = b_prof.get("cognitive_style", "Empirical")

        caps_matrix = (
            b_prof.get("caps_contextual_matrix")
            or features_data.get("caps_contextual_matrix")
            or {}
        )
        pref_data = (
            b_prof.get("stated_vs_revealed_preference")
            or features_data.get("stated_vs_revealed_preference")
            or {}
        )

        loss_aversion, loss_prov = self._resolve_param_with_provenance(
            psychometrics.get("loss_aversion", {}),
            features_data.get("loss_aversion_index", {}),
            "estimated_score",
            # who?? heuristic default used only when the profile has no loss-aversion estimate. It is not
            # a literature value: Tversky & Kahneman (1992) report a median loss-aversion coefficient
            # lambda ≈ 2.25 for monetary gambles, which does not transfer to lexical scores.
            1.85,
        )
        need_for_closure, closure_prov = self._resolve_param_with_provenance(
            psychometrics.get("need_for_closure", {}),
            features_data.get("need_for_closure_index", {}),
            "estimated_score",
            0.50,
        )
        volatility, vol_prov = self._resolve_param_with_provenance(
            psychometrics.get("affective_volatility", {}),
            features_data.get("affective_volatility_index", {}),
            "volatility_score",
            0.20,
        )

        field_analysis = self._evaluate_scenario_external_fields_and_commitments(
            scenario=scenario,
            features_data=features_data,
            graph_metrics=graph_metrics,
            knowledge_graph=knowledge_graph,
        )
        red_line_viol = float(field_analysis.get("red_line_violation_score", 0.0))
        clause_pol = float(field_analysis.get("clause_polarity", 0.0))
        net_kg = float(field_analysis.get("kg_alignment_bias", 0.0)) - float(field_analysis.get("kg_tension_bias", 0.0))

        if red_line_viol >= 0.65 and loss_aversion >= 1.80:
            inferred_dominant_branch = "DEADLOCK_WALKAWAY"
        elif (clause_pol + net_kg) >= 0.25 and red_line_viol < 0.20:
            inferred_dominant_branch = "SUBGAME_EQUILIBRIUM_ACCEPT"
        elif (clause_pol + net_kg) > 0.05 and loss_aversion < 1.60:
            inferred_dominant_branch = "STRATEGIC_CONCESSION"
        else:
            inferred_dominant_branch = "REJECT_AND_COUNTER"

        caps_context = self._detect_situational_context(scenario, caps_matrix)
        dual_layer = self._build_dual_layer_prediction(
            pref_data,
            dominant_branch=inferred_dominant_branch,
            active_context=caps_context["active_context"],
        )

        frustration_phi = float(
            graph_metrics.get("cognitive_dissonance", {})
            .get("ising_spin_glass_physics", {})
            .get("structural_frustration_index", 0.0)
        )
        beta = self._compute_inverse_temperature_beta(
            need_for_closure=need_for_closure,
            affective_volatility=volatility,
            active_context=caps_context["active_context"],
            frustration_index=frustration_phi,
        )

        matched_kg_anchors = field_analysis.get("matched_knowledge_graph_anchors", [])
        anchors_str = ", ".join(matched_kg_anchors[:6]) if matched_kg_anchors else "None matched in local graph"

        interpersonal_hint = (
            "- Context is INTERPERSONAL_DIALOGUE: use natural interpersonal/relational phrasing instead of corporate contract or institutional veto jargon.\n"
            if caps_context["active_context"] == "INTERPERSONAL_DIALOGUE"
            else ""
        )
        system_prompt = (
            f"You are the Behavioral Simulation Engine for {self.target_name}.\n"
            "EPISTEMOLOGICAL RULES:\n"
            "- You MUST NOT claim to predict the future or know secret intentions with certainty.\n"
            "- You MUST simulate plausible reactions under explicit assumptions.\n"
            "- Use probabilistic phrasing: 'Under the assumption that [X], the data suggests a plausible alignment with [Y]...'\n"
            "- Explicitly separate (A) Stated Outward Reaction vs. (B) Revealed Practical Action.\n"
            "- Do NOT output numeric confidence percentages in prose; the structured calibrated confidence is reported separately.\n"
            f"{interpersonal_hint}"
            f"- Apply Active CAPS Rule: {caps_context['if_then_signature']}\n"
            "- Respond in the same language as the SCENARIO PROPOSITION.\n"
        )

        user_prompt = (
            f"SCENARIO PROPOSITION:\n\"{scenario}\"\n\n"
            f"ACTIVE SITUATIONAL CONTEXT (CAPS): {caps_context['active_context']}\n"
            f"SOFTMAX CHOICE SHARPNESS (heuristic β): {beta}\n"
            f"MATCHED KNOWLEDGE GRAPH ANCHORS: {anchors_str}\n"
            f"STATED VS REVEALED PREFERENCE VERDICT: {dual_layer['divergence_verdict']} "
            f"(Divergence Index: {dual_layer['preference_divergence_index']})\n"
            f"OBSERVED COGNITIVE PROFILE:\n{mindset_text[:1000]}\n\n"
            "Simulate:\n"
            "1. Stated Outward Reaction\n"
            "2. Revealed Practical Action / Boundary Adjustment\n"
            "3. Key Friction Points & Contextual Triggers\n"
            "4. Plausible Alternative Reaction Under Divergent Context."
        )

        simulation_output = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.3)

        evaluator = ProfileEvaluator(self.target_name, self.dirs)
        referee_audit = evaluator.verify_stylometric_and_epistemic_fidelity(simulation_output)
        confidence, backtest = self._compute_calibrated_confidence(
            evaluator=evaluator,
            features_data=features_data,
            stylometric_fidelity=referee_audit.get("stylometric_fidelity_score"),
            has_mindset=bool(mindset_text),
        )

        parameter_provenance = {
            "loss_aversion": loss_prov,
            "need_for_closure": closure_prov,
            "affective_volatility": vol_prov,
            "caps_contextual_matrix": "observed_caps_matrix" if caps_matrix.get("contexts") else "default_prior_fallback",
            "knowledge_graph": (
                f"observed_graph ({len(knowledge_graph.get('nodes', []))} nodes)"
                if knowledge_graph.get("nodes")
                else "default_prior_fallback"
            ),
            "mindset_summary": "observed_mindset_summary.md" if bool(mindset_text) else "default_prior_fallback",
        }
        model_transparency = self._build_model_transparency(
            features_data=features_data,
            knowledge_graph=knowledge_graph,
            field_analysis=field_analysis,
            has_mindset=bool(mindset_text),
            has_skill=bool(skill_data),
            parameter_provenance=parameter_provenance,
        )

        return {
            "target_name": self.target_name,
            "scenario": scenario,
            "inferred_dominant_branch": inferred_dominant_branch,
            "simulation_analysis": simulation_output,
            "confidence_score": confidence,
            "cognitive_style_assumed": cog_style,
            "caps_situational_context": caps_context,
            "dual_layer_prediction": dual_layer,
            "scenario_field_and_commitments": {
                "clause_polarity": field_analysis["clause_polarity"],
                "red_line_violation_score": field_analysis["red_line_violation_score"],
                "commitment_alignment_score": field_analysis["commitment_alignment_score"],
                "matched_knowledge_graph_anchors": matched_kg_anchors,
                "kg_alignment_bias": field_analysis["kg_alignment_bias"],
                "kg_tension_bias": field_analysis["kg_tension_bias"],
            },
            "statistical_mechanics": {
                "inverse_temperature_beta": beta,
                "cognitive_temperature_T": round(1.0 / beta, 4),
                "ising_frustration_index_phi": frustration_phi,
            },
            "calibration_metrics": {
                "brier_score": backtest.get("brier_score", 0.20),
                "holdout_accuracy_pct": backtest.get("holdout_accuracy_pct", 80.0),
                "stylometric_jsd": referee_audit.get("stylometric_jsd", 0.05),
                "stylometric_fidelity_score": referee_audit.get("stylometric_fidelity_score", 0.80),
            },
            "model_transparency": model_transparency,
            "evidence_ledger": referee_audit.get("evidence_ledger", []),
            "epistemic_qualification": (
                "Corpus-conditioned scenario model (not a trained empirical behavioral predictor), evaluated "
                "under explicit CAPS situational assumptions and a heuristic softmax temperature. The scenario "
                "itself is not out-of-sample verified; the confidence figure reuses the profile-level temporal "
                "holdout check (a property of the corpus, not of this prediction)."
            ),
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

    def _heuristic_sweep(
        self,
        scenario: str,
        iterations: int = 25,
        parameter_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        random_seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """Pre-1.7 sweep with hand-set weights. No command, SDK or MCP call uses it; removed in 1.8."""
        logger.info(f"Executing heuristic sensitivity sweep for {self.target_name} (N={iterations}, experimental)...")
        mindset_text, skill_data, features_data, graph_metrics = self._load_profile_context()
        knowledge_graph = self._load_knowledge_graph()

        # Extract target psychometrics with explicit provenance
        b_prof = skill_data.get("behavioral_profile", {})
        psychometrics = b_prof.get("extended_psychometrics", {})
        cog_style = b_prof.get("cognitive_style", "Empirical")

        loss_aversion, loss_prov = self._resolve_param_with_provenance(
            psychometrics.get("loss_aversion", {}),
            features_data.get("loss_aversion_index", {}),
            "estimated_score",
            # who?? heuristic default used only when the profile has no loss-aversion estimate. It is not
            # a literature value: Tversky & Kahneman (1992) report a median loss-aversion coefficient
            # lambda ≈ 2.25 for monetary gambles, which does not transfer to lexical scores.
            1.85,
        )
        machiavellianism, mach_prov = self._resolve_param_with_provenance(
            psychometrics.get("machiavellianism", {}),
            features_data.get("machiavellianism_index", {}),
            "estimated_score",
            0.35,
        )
        need_for_closure, closure_prov = self._resolve_param_with_provenance(
            psychometrics.get("need_for_closure", {}),
            features_data.get("need_for_closure_index", {}),
            "estimated_score",
            0.50,
        )
        volatility, vol_prov = self._resolve_param_with_provenance(
            psychometrics.get("affective_volatility", {}),
            features_data.get("affective_volatility_index", {}),
            "volatility_score",
            0.20,
        )

        caps_matrix = (
            b_prof.get("caps_contextual_matrix")
            or psychometrics.get("caps_contextual_matrix")
            or features_data.get("caps_contextual_matrix")
            or {}
        )
        pref_data = (
            b_prof.get("stated_vs_revealed_preference")
            or psychometrics.get("stated_vs_revealed_preference")
            or features_data.get("stated_vs_revealed_preference")
            or {}
        )

        loss_aversion_base = loss_aversion
        machiavellianism_base = machiavellianism
        need_for_closure_base = need_for_closure

        # Apply Mischel CAPS Context-Conditional parameter shift
        caps_context = self._detect_situational_context(scenario, caps_matrix)
        active_ctx = caps_context["active_context"]
        ctx_metrics = caps_context.get("context_metrics", {})

        if active_ctx == "HIGH_STAKES_CRISIS":
            loss_aversion = round(min(2.50, loss_aversion * 1.12), 2)
            need_for_closure = round(min(1.00, need_for_closure * 1.15), 2)
        elif active_ctx == "FORMAL_ACADEMIC":
            need_for_closure = round(max(0.15, need_for_closure * 0.88), 2)
        elif active_ctx == "STRATEGIC_NEGOTIATION":
            machiavellianism = round(min(1.00, machiavellianism * 1.10), 2)

        if ctx_metrics.get("segment_count", 0) >= 2 and ctx_metrics.get("contextual_loss_aversion"):
            loss_aversion = round(0.7 * loss_aversion + 0.3 * float(ctx_metrics["contextual_loss_aversion"]), 2)

        # Evaluate Scenario-Induced External Fields h_i(x), Knowledge Graph anchors, and Conditional Commitments
        field_analysis = self._evaluate_scenario_external_fields_and_commitments(
            scenario=scenario,
            features_data=features_data,
            graph_metrics=graph_metrics,
            knowledge_graph=knowledge_graph,
        )
        cov_shifts = field_analysis["covariate_shifts"]
        clause_pol = float(field_analysis["clause_polarity"])
        red_line_viol = float(field_analysis["red_line_violation_score"])
        comm_align = float(field_analysis["commitment_alignment_score"])
        kg_align_bias = float(field_analysis.get("kg_alignment_bias", 0.0))
        kg_tens_bias = float(field_analysis.get("kg_tension_bias", 0.0))

        # Extract signed concept-graph frustration index if available
        ising_data = graph_metrics.get("cognitive_dissonance", {}).get("ising_spin_glass_physics", {})
        frustration_phi = float(ising_data.get("structural_frustration_index", 0.0))

        # Compute heuristic softmax sharpness beta (= 1 / T)
        beta = self._compute_inverse_temperature_beta(
            need_for_closure=need_for_closure,
            affective_volatility=volatility,
            active_context=active_ctx,
            frustration_index=frustration_phi,
        )

        # Single hand-set weight kappa for the concept-graph adjustment
        kappa_couple = round(0.35 + (0.45 * frustration_phi), 4)

        ranges = {
            "counterparty_leverage": (0.15, 0.85),
            "deadline_pressure_days": (1.0, 14.0),
            "information_asymmetry": (0.05, 0.65),
            "reputation_risk": (0.10, 0.80),
        }
        if parameter_ranges:
            ranges.update(parameter_ranges)

        rng = random.Random(random_seed) if random_seed is not None else random.Random()

        BRANCH_COUNTER = "REJECT_AND_COUNTER"
        BRANCH_CONCESSION = "STRATEGIC_CONCESSION"
        BRANCH_ACCEPT = "SUBGAME_EQUILIBRIUM_ACCEPT"
        BRANCH_DEADLOCK = "DEADLOCK_WALKAWAY"
        all_branches = [BRANCH_COUNTER, BRANCH_CONCESSION, BRANCH_ACCEPT, BRANCH_DEADLOCK]

        iteration_records: List[Dict[str, Any]] = []
        branch_counts = {b: 0 for b in all_branches}
        boltzmann_prob_sums = {b: 0.0 for b in all_branches}
        m1_prob_sums = {b: 0.0 for b in all_branches}
        m2_prob_sums = {b: 0.0 for b in all_branches}
        m3_prob_sums = {b: 0.0 for b in all_branches}

        payoffs: List[float] = []
        entropies: List[float] = []
        free_energies: List[float] = []
        smoothed_max_utilities: List[float] = []
        specific_heats: List[float] = []
        partition_zs: List[float] = []
        last_gibbs_state: Dict[str, Any] = {}

        p_frustrated_mode = min(0.45, max(0.0, 0.5 * frustration_phi))

        for i in range(iterations):
            lev_raw = rng.uniform(*ranges["counterparty_leverage"])
            deadline = rng.uniform(*ranges["deadline_pressure_days"])
            asym_raw = rng.uniform(*ranges["information_asymmetry"])
            rep_raw = rng.uniform(*ranges["reputation_risk"])

            # Apply scenario-induced covariate shifts (clamped to valid domain [0.02, 0.98])
            lev = min(0.98, max(0.02, lev_raw + cov_shifts["leverage_shift"]))
            asym = min(0.98, max(0.02, asym_raw + cov_shifts["asymmetry_shift"]))
            rep = min(0.98, max(0.02, rep_raw + cov_shifts["reputation_risk_shift"]))

            # M1: Baseline trait scores (no CAPS shift, no clause polarity, no concept-graph or red-line adjustment)
            u_m1 = {
                BRANCH_ACCEPT: (1.0 - lev_raw) * (1.0 - rep_raw) - (loss_aversion_base * asym_raw) + (machiavellianism_base * 0.20),
                BRANCH_COUNTER: (0.60 * (1.0 - lev_raw)) + (0.35 * (1.0 - asym_raw)) + (0.25 * machiavellianism_base) - (0.15 / max(deadline, 1.0)),
                BRANCH_CONCESSION: (0.45 * lev_raw * machiavellianism_base) + (0.30 * (1.0 / max(deadline, 1.0)) * need_for_closure_base) - (0.25 * loss_aversion_base * rep_raw),
                BRANCH_DEADLOCK: 0.20 + (0.45 * loss_aversion_base * asym_raw) + (0.40 * rep_raw) - (0.35 * need_for_closure_base),
            }
            bg_m1 = compute_softmax_action_distribution(u_m1, beta=beta)

            # M2: CAPS Context-Conditional + Scenario Clause Polarity Utilities
            u_m2 = {
                BRANCH_ACCEPT: (1.0 - lev) * (1.0 - rep) - (loss_aversion * asym) + (machiavellianism * 0.20) + (0.55 * clause_pol),
                BRANCH_COUNTER: (0.60 * (1.0 - lev)) + (0.35 * (1.0 - asym)) + (0.25 * machiavellianism) - (0.15 / max(deadline, 1.0)) - (0.25 * clause_pol),
                BRANCH_CONCESSION: (0.45 * lev * machiavellianism) + (0.30 * (1.0 / max(deadline, 1.0)) * need_for_closure) - (0.25 * loss_aversion * rep) + (0.20 * clause_pol),
                BRANCH_DEADLOCK: 0.20 + (0.45 * loss_aversion * asym) + (0.40 * rep) - (0.35 * need_for_closure) - (0.40 * clause_pol),
            }
            bg_m2 = compute_softmax_action_distribution(u_m2, beta=beta)

            # M3: Heuristic concept-graph adjustment (corpus field h_corpus + scenario field h(x))
            gibbs_m3 = self._compute_centered_joint_gibbs_coupling(
                base_utilities=u_m2,
                beta=beta,
                kappa=kappa_couple,
                field_analysis=field_analysis,
            )

            # M4 (full heuristic model): concept-graph adjustment + conditional commitment & red-line guard + KG anchors
            u_m4 = {
                BRANCH_ACCEPT: u_m2[BRANCH_ACCEPT] + (0.45 * comm_align) - (0.85 * loss_aversion * red_line_viol) + kg_align_bias - (0.65 * kg_tens_bias),
                BRANCH_COUNTER: u_m2[BRANCH_COUNTER] + (0.40 * red_line_viol) - (0.15 * comm_align) + (0.55 * kg_tens_bias) - (0.20 * kg_align_bias),
                BRANCH_CONCESSION: u_m2[BRANCH_CONCESSION] + (0.15 * comm_align) - (0.55 * red_line_viol) + (0.20 * kg_align_bias) - (0.35 * kg_tens_bias),
                BRANCH_DEADLOCK: u_m2[BRANCH_DEADLOCK] + (0.50 * loss_aversion * red_line_viol) - (0.30 * comm_align) + (0.45 * kg_tens_bias) - (0.25 * kg_align_bias),
            }
            bg_state = self._compute_centered_joint_gibbs_coupling(
                base_utilities=u_m4,
                beta=beta,
                kappa=kappa_couple,
                field_analysis=field_analysis,
            )
            last_gibbs_state = bg_state

            for b_key in all_branches:
                boltzmann_prob_sums[b_key] += bg_state["probabilities"][b_key]
                m1_prob_sums[b_key] += bg_m1["probabilities"][b_key]
                m2_prob_sums[b_key] += bg_m2["probabilities"][b_key]
                m3_prob_sums[b_key] += gibbs_m3["probabilities"][b_key]

            entropies.append(bg_state["shannon_entropy_S"])
            free_energies.append(bg_state["helmholtz_free_energy_F"])
            smoothed_max_utilities.append(bg_state["smoothed_max_utility_logZ"])
            specific_heats.append(bg_state["specific_heat_capacity_C"])
            partition_zs.append(bg_state["partition_function_Z"])

            # Expected heuristic payoff under the marginalized softmax distribution P(a | x)
            qre_expected_payoff_i = round(
                sum(bg_state["probabilities"][b_k] * u_m4[b_k] for b_k in all_branches),
                4,
            )
            chosen_branch = max(bg_state["probabilities"], key=bg_state["probabilities"].get)
            branch_counts[chosen_branch] += 1
            payoffs.append(qre_expected_payoff_i)

            iteration_records.append({
                "iteration": i + 1,
                "parameters": {
                    "counterparty_leverage": round(lev, 3),
                    "deadline_days": round(deadline, 1),
                    "information_asymmetry": round(asym, 3),
                    "reputation_risk": round(rep, 3),
                },
                "payoff": qre_expected_payoff_i,
                "branch": chosen_branch,
                "boltzmann_probabilities": bg_state["probabilities"],
                "shannon_entropy_S": bg_state["shannon_entropy_S"],
            })

        total_runs = float(max(1, iterations))
        argmax_frequencies = {k: round(v / total_runs, 4) for k, v in branch_counts.items()}
        boltzmann_distribution = {k: round(v / total_runs, 4) for k, v in boltzmann_prob_sums.items()}
        # Unify user-facing branch_probabilities, boltzmann_branch_probabilities (legacy key), and dominant_branch
        # on the same softmax distribution
        distribution = dict(boltzmann_distribution)
        dominant_branch = max(boltzmann_distribution, key=boltzmann_distribution.get)

        m1_dist = {k: round(v / total_runs, 4) for k, v in m1_prob_sums.items()}
        m2_dist = {k: round(v / total_runs, 4) for k, v in m2_prob_sums.items()}
        m3_dist = {k: round(v / total_runs, 4) for k, v in m3_prob_sums.items()}

        field_with_sens = dict(field_analysis)
        field_with_sens["concept_field_log_odds_sensitivity"] = last_gibbs_state.get(
            "concept_field_log_odds_sensitivity", {}
        )
        competing_mechanisms = self._compute_competing_mechanisms_and_evidence_recommender(
            probs_m1_trait=m1_dist,
            probs_m2_caps=m2_dist,
            probs_m3_gibbs=m3_dist,
            probs_m4_commitment=boltzmann_distribution,
            field_analysis=field_with_sens,
        )

        mean_entropy_s = round(sum(entropies) / len(entropies), 4) if entropies else 0.0
        norm_entropy = round(mean_entropy_s / math.log(4), 4)
        valid_fs = [f for f in free_energies if f is not None]
        mean_free_energy_f = round(sum(valid_fs) / len(valid_fs), 4) if valid_fs else 0.0
        valid_smax = [v for v in smoothed_max_utilities if v is not None]
        mean_smoothed_max_u = round(sum(valid_smax) / len(valid_smax), 4) if valid_smax else 0.0
        mean_specific_heat_c = round(sum(specific_heats) / len(specific_heats), 4) if specific_heats else 0.0
        valid_zs = [z for z in partition_zs if z is not None]
        mean_partition_z = round(sum(valid_zs) / len(valid_zs), 4) if valid_zs else None

        # Harary-Balanced Counterfactual Control (E2_BAL) on final iteration utilities
        bal_gibbs_state = self._compute_centered_joint_gibbs_coupling(
            base_utilities=u_m4,
            beta=beta,
            kappa=kappa_couple,
            field_analysis=field_analysis,
            use_balanced_counterfactual=True,
        ) if last_gibbs_state else {}

        if norm_entropy <= 0.65:
            phase_regime = "ORDERED_LOW_ENTROPY_REGIME"
        elif norm_entropy <= 0.85:
            phase_regime = "SCHOTTKY_CROSSOVER_REGIME"
        else:
            phase_regime = "HIGH_ENTROPY_STOCHASTIC_REGIME"

        dual_layer = self._build_dual_layer_prediction(
            pref_data,
            dominant_branch=dominant_branch,
            active_context=active_ctx,
        )

        sorted_payoffs = sorted(payoffs)
        p10 = sorted_payoffs[max(0, int(0.10 * len(sorted_payoffs)))]
        p50 = sorted_payoffs[int(0.50 * len(sorted_payoffs))]
        p90 = sorted_payoffs[min(len(sorted_payoffs) - 1, int(0.90 * len(sorted_payoffs)))]
        expected_nash_payoff = round(sum(payoffs) / len(payoffs), 3)

        deadlock_asym_vals = [r["parameters"]["information_asymmetry"] for r in iteration_records if r["branch"] == BRANCH_DEADLOCK]
        normal_asym_vals = [r["parameters"]["information_asymmetry"] for r in iteration_records if r["branch"] != BRANCH_DEADLOCK]

        if deadlock_asym_vals and normal_asym_vals:
            avg_deadlock_asym = sum(deadlock_asym_vals) / len(deadlock_asym_vals)
            avg_normal_asym = sum(normal_asym_vals) / len(normal_asym_vals)
            critical_tipping_metric = "Information Asymmetry (α)"
            tipping_statement = (
                f"Information Asymmetry (α) is the critical Schottky crossover parameter: "
                f"avg α was {avg_deadlock_asym:.2f} under Deadlock vs {avg_normal_asym:.2f} in constructive branches. "
                f"High opacity triggers the target's loss-aversion threshold (β_loss={loss_aversion:.2f}), causing immediate walkaways."
            )
        else:
            critical_tipping_metric = "Counterparty Leverage (λ)"
            tipping_statement = (
                "Counterparty Leverage (λ) is the primary friction point. "
                "When leverage exceeds 0.70, the target's autonomy preservation overrides concessions."
            )

        matched_kg_anchors = field_analysis.get("matched_knowledge_graph_anchors", [])
        anchors_str = ", ".join(matched_kg_anchors[:6]) if matched_kg_anchors else "None matched in local graph"

        system_prompt = (
            f"You are the Game Theory and Behavioral Strategy Analyst for {self.target_name}.\n"
            "Summarize the heuristic Monte Carlo sweep results using strategic and statistical decision reasoning, "
            "explicitly distinguishing Stated Public Reaction from Revealed Strategic Action.\n"
            "Respond in the same language as the SCENARIO."
        )
        user_prompt = (
            f"SCENARIO: \"{scenario}\"\n\n"
            f"ACTIVE CAPS CONTEXT: {active_ctx} ({caps_context['if_then_signature']})\n"
            f"MATCHED KNOWLEDGE GRAPH ANCHORS: {anchors_str}\n"
            f"MONTE CARLO HEURISTIC SWEEP RESULTS ({iterations} stochastic iterations):\n"
            f"- Outcome Distribution: {distribution}\n"
            f"- Softmax Action Distribution (heuristic scores): {boltzmann_distribution}\n"
            f"- Softmax Sharpness (β=1/T): {beta} | Shannon Entropy (S): {mean_entropy_s} ({phase_regime})\n"
            f"- Most Likely Branch: {dominant_branch} ({int(distribution[dominant_branch]*100)}%)\n"
            f"- Expected Payoff (E[U]): {expected_nash_payoff} [P10: {p10}, Median: {p50}, P90: {p90}]\n"
            f"- Sensitivity Finding: {tipping_statement}\n"
            f"- Stated vs. Revealed Divergence: {dual_layer['divergence_verdict']} (Δ={dual_layer['preference_divergence_index']})\n\n"
            "Provide:\n"
            "1. Strategic Assessment of the Heuristic Action Distribution\n"
            "2. Stated Public Posture vs. Revealed Operational Counter-Move\n"
            "3. Actionable Negotiation Advice to align with target's subgame incentives."
        )

        strategic_synthesis = call_llm(user_prompt, system_prompt=system_prompt, temperature=0.2)

        evaluator = ProfileEvaluator(self.target_name, self.dirs)
        referee_audit = evaluator.verify_stylometric_and_epistemic_fidelity(strategic_synthesis)
        confidence, backtest = self._compute_calibrated_confidence(
            evaluator=evaluator,
            features_data=features_data,
            stylometric_fidelity=referee_audit.get("stylometric_fidelity_score"),
            has_mindset=bool(mindset_text),
        )

        parameter_provenance = {
            "loss_aversion": loss_prov,
            "machiavellianism": mach_prov,
            "need_for_closure": closure_prov,
            "affective_volatility": vol_prov,
            "caps_contextual_matrix": "observed_caps_matrix" if caps_matrix.get("contexts") else "default_prior_fallback",
            "knowledge_graph": (
                f"observed_graph ({len(knowledge_graph.get('nodes', []))} nodes)"
                if knowledge_graph.get("nodes")
                else "default_prior_fallback"
            ),
            "mindset_summary": "observed_mindset_summary.md" if bool(mindset_text) else "default_prior_fallback",
        }
        model_transparency = self._build_model_transparency(
            features_data=features_data,
            knowledge_graph=knowledge_graph,
            field_analysis=field_analysis,
            has_mindset=bool(mindset_text),
            has_skill=bool(skill_data),
            parameter_provenance=parameter_provenance,
        )

        return {
            "target_name": self.target_name,
            "scenario": scenario,
            "method": "heuristic_sensitivity_sweep",
            "experimental": True,
            "method_note": (
                "Hand-tuned utility formulas swept over random external conditions; reflects the model's "
                "assumptions more than the subject. Configure an LLM provider for the evidence-bootstrap ensemble."
            ),
            "iterations": iterations,
            "dominant_branch": dominant_branch,
            "branch_probabilities": distribution,
            "boltzmann_branch_probabilities": boltzmann_distribution,
            "deterministic_argmax_frequencies": argmax_frequencies,
            "conformal_prediction_set_90": competing_mechanisms["conformal_prediction_set_90"],
            "expected_qre_payoff": expected_nash_payoff,
            "expected_nash_payoff": expected_nash_payoff,
            "payoff_bounds": {"p10": p10, "median": p50, "p90": p90},
            "statistical_mechanics": {
                "inverse_temperature_beta": beta,
                "cognitive_temperature_T": round(1.0 / beta, 4),
                "mean_partition_function_Z": mean_partition_z,
                "helmholtz_free_energy_F": mean_free_energy_f,
                "smoothed_max_utility_logZ": mean_smoothed_max_u,
                "specific_heat_capacity_C": mean_specific_heat_c,
                "shannon_decision_entropy_S": mean_entropy_s,
                "normalized_entropy": norm_entropy,
                "crossover_regime": phase_regime,
                "phase_regime": phase_regime,
                "ising_frustration_index_phi": frustration_phi,
                "joint_gibbs_coupling_kappa": kappa_couple,
                "joint_gibbs_frustrated_mode_weight": round(p_frustrated_mode, 4),
                "dimensionless_temperature_Tb_over_meanJ": last_gibbs_state.get("dimensionless_temperature_Tb_over_meanJ", 0.0),
                "tr_Sigma_per_node": last_gibbs_state.get("tr_Sigma_per_node", 0.0),
                "balanced_counterfactual_trSigma": bal_gibbs_state.get("frustration_covariance_trace_trSigma", 0.0),
                "frustration_attributable_sigma_delta": round(
                    float(last_gibbs_state.get("frustration_covariance_trace_trSigma", 0.0))
                    - float(bal_gibbs_state.get("frustration_covariance_trace_trSigma", 0.0)),
                    5,
                ),
                "frustration_covariance_trace_trSigma": last_gibbs_state.get("frustration_covariance_trace_trSigma", 0.0),
                "frustration_covariance_Sigma": last_gibbs_state.get("frustration_covariance_Sigma", {}),
                "action_conditioned_free_energies_F_a": last_gibbs_state.get("action_conditioned_free_energies_F_a", {}),
                "top_vs_runner_up_free_energy_gap_deltaF": last_gibbs_state.get("top_vs_runner_up_free_energy_gap_deltaF", 0.0),
                "concept_field_log_odds_sensitivity": last_gibbs_state.get("concept_field_log_odds_sensitivity", {}),
            },
            "scenario_field_and_commitments": {
                "clause_polarity": field_analysis["clause_polarity"],
                "red_line_violation_score": field_analysis["red_line_violation_score"],
                "commitment_alignment_score": field_analysis["commitment_alignment_score"],
                "triggered_commitments": field_analysis["triggered_commitments"],
                "matched_knowledge_graph_anchors": matched_kg_anchors,
                "kg_alignment_bias": kg_align_bias,
                "kg_tension_bias": kg_tens_bias,
                "corpus_external_fields_h": field_analysis["corpus_external_fields_h"],
                "scenario_external_fields_h_x": field_analysis["scenario_external_fields_h_x"],
                "total_external_fields_h_total": field_analysis["total_external_fields_h_total"],
            },
            "competing_mechanisms_analysis": competing_mechanisms,
            "critical_sensitivity": {
                "key_variable": critical_tipping_metric,
                "finding": tipping_statement,
            },
            "caps_situational_context": caps_context,
            "dual_layer_prediction": dual_layer,
            "strategic_synthesis": strategic_synthesis,
            "confidence_score": confidence,
            "calibration_metrics": {
                "brier_score": backtest.get("brier_score"),
                "is_prior_fallback": backtest.get("is_prior_fallback", False),
                "holdout_accuracy_pct": backtest.get("holdout_accuracy_pct"),
                "stylometric_jsd": referee_audit.get("stylometric_jsd", 0.05),
                "stylometric_fidelity_score": referee_audit.get("stylometric_fidelity_score", 0.80),
            },
            "model_transparency": model_transparency,
            "evidence_ledger": referee_audit.get("evidence_ledger", []),
            "assumed_psychometrics": {
                "loss_aversion": loss_aversion,
                "machiavellianism": machiavellianism,
                "need_for_closure": need_for_closure,
                "cognitive_style": cog_style,
            },
            "sample_iterations": iteration_records[:5],
            "epistemic_qualification": (
                f"Corpus-conditioned scenario model (not a trained empirical behavioral predictor) across {iterations} "
                f"Monte Carlo perturbations of hand-weighted heuristic action scores (softmax choice rule) conditioned on CAPS context [{active_ctx}], "
                f"softmax sharpness β={beta} and concept-graph field h_i(x). No out-of-sample verification is run for this scenario."
            ),
        }
