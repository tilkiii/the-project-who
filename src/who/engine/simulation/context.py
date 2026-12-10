"""Profile loading, CAPS context detection, dual-layer prediction and confidence for the Simulator."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from who.engine.evaluator import ProfileEvaluator
from who.learn.feature_extractor import CAPS_CONTEXT_MARKERS


class SimulatorContextMixin:
    """Profile/graph loading, parameter provenance, CAPS context, dual-layer prediction and calibrated confidence."""

    def _load_profile_context(self) -> Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """Load mindset summary, mapping skill data, extracted features, and graph physics metrics."""
        mindset_path = self.dirs.vault_dir / "mindset_summary.md"
        mindset_text = mindset_path.read_text(encoding="utf-8") if mindset_path.exists() else ""

        skill_path = self.dirs.learned_skills_dir / "generated_mapping_skill.json"
        skill_data: Dict[str, Any] = {}
        if skill_path.exists():
            try:
                with open(skill_path, "r", encoding="utf-8") as f:
                    skill_data = json.load(f)
            except Exception:
                pass

        features_path = self.dirs.learned_skills_dir / "features.json"
        features_data: Dict[str, Any] = {}
        if features_path.exists():
            try:
                with open(features_path, "r", encoding="utf-8") as f:
                    features_data = json.load(f)
            except Exception:
                pass

        graph_metrics_path = self.dirs.vault_dir / "graph_metrics.json"
        graph_metrics: Dict[str, Any] = {}
        if graph_metrics_path.exists():
            try:
                with open(graph_metrics_path, "r", encoding="utf-8") as f:
                    graph_metrics = json.load(f)
            except Exception:
                pass

        return mindset_text, skill_data, features_data, graph_metrics

    def _load_knowledge_graph(self) -> Dict[str, Any]:
        """Load and normalize nodes/edges from local concept_network.json and knowledge_graph.json."""
        nodes_by_lower: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []
        seen_edges = set()
        loaded_files: List[str] = []

        if not self.dirs or not hasattr(self.dirs, "vault_dir"):
            return {"nodes": [], "edges": [], "loaded_files": []}

        for filename in ("concept_network.json", "knowledge_graph.json"):
            path = self.dirs.vault_dir / filename
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                loaded_files.append(filename)
            except Exception:
                continue

            for raw_n in data.get("nodes", []):
                if isinstance(raw_n, dict):
                    n_name = str(raw_n.get("name") or raw_n.get("id") or "").strip()
                    if n_name:
                        key = n_name.lower()
                        if key not in nodes_by_lower:
                            nodes_by_lower[key] = {"name": n_name, **raw_n}
                elif isinstance(raw_n, str) and raw_n.strip():
                    n_name = raw_n.strip()
                    key = n_name.lower()
                    if key not in nodes_by_lower:
                        nodes_by_lower[key] = {"name": n_name}

            raw_edges = data.get("relationships") or data.get("edges") or data.get("links") or []
            for raw_e in raw_edges:
                if not isinstance(raw_e, dict):
                    continue
                src = str(raw_e.get("source") or "").strip()
                tgt = str(raw_e.get("target") or "").strip()
                rel = str(raw_e.get("relation") or "RELATES_TO").strip().upper()
                if src and tgt:
                    ek = (src.lower(), tgt.lower(), rel)
                    if ek not in seen_edges:
                        seen_edges.add(ek)
                        edges.append({
                            "source": src,
                            "target": tgt,
                            "relation": rel,
                            "weight": float(raw_e.get("weight", 0.8) or 0.8),
                        })

        return {
            "nodes": list(nodes_by_lower.values()),
            "edges": edges,
            "loaded_files": loaded_files,
        }

    @staticmethod
    def _resolve_param_with_provenance(
        skill_section: Dict[str, Any],
        feature_section: Dict[str, Any],
        key: str,
        default_val: float,
    ) -> Tuple[float, str]:
        """Resolve numeric parameter preferring observed skill/features with explicit provenance tracking."""
        if isinstance(skill_section, dict) and skill_section.get(key) is not None:
            try:
                return float(skill_section[key]), "observed_skill"
            except (ValueError, TypeError):
                pass
        if isinstance(feature_section, dict) and feature_section.get(key) is not None:
            try:
                return float(feature_section[key]), "observed_features.json"
            except (ValueError, TypeError):
                pass
        return float(default_val), "default_prior_fallback"

    @staticmethod
    def _build_model_transparency(
        *,
        features_data: Dict[str, Any],
        knowledge_graph: Dict[str, Any],
        field_analysis: Dict[str, Any],
        has_mindset: bool,
        has_skill: bool,
        parameter_provenance: Dict[str, str],
    ) -> Dict[str, Any]:
        """Construct transparent provenance and non-predictive disclaimer metadata."""
        total_words = int(features_data.get("corpus_stats", {}).get("total_words", 0) or 0)
        kg_nodes = knowledge_graph.get("nodes", []) if isinstance(knowledge_graph, dict) else []
        kg_edges = knowledge_graph.get("edges", []) if isinstance(knowledge_graph, dict) else []
        observed_sources: List[str] = []
        if total_words > 0:
            observed_sources.append("features.json")
        if has_skill:
            observed_sources.append("generated_mapping_skill.json")
        if has_mindset:
            observed_sources.append("mindset_summary.md")
        for fn in knowledge_graph.get("loaded_files", []):
            if fn not in observed_sources:
                observed_sources.append(fn)

        corpus_grounded = bool(total_words > 0 or len(kg_nodes) > 0 or has_mindset or has_skill)
        return {
            "model_type": "corpus_conditioned_scenario_model",
            "is_trained_behavioral_predictor": False,
            "corpus_grounded": corpus_grounded,
            "corpus_word_count": total_words,
            "knowledge_graph_nodes_loaded": len(kg_nodes),
            "knowledge_graph_edges_loaded": len(kg_edges),
            "matched_knowledge_graph_anchors": field_analysis.get("matched_knowledge_graph_anchors", []),
            "corpus_field_source": field_analysis.get("corpus_field_source", "default_prior_fallback"),
            "observed_sources_used": observed_sources,
            "parameter_provenance": parameter_provenance,
            "disclaimer": (
                "Outputs reflect a corpus-conditioned analytical scenario model driven by observed lexical "
                "indicators, knowledge-graph topology, and heuristic game-theoretic payoffs — NOT a trained "
                "empirical behavioral predictor."
            ),
        }

    def _compute_inverse_temperature_beta(
        self,
        need_for_closure: float,
        affective_volatility: float,
        active_context: str,
        frustration_index: float = 0.0,
    ) -> float:
        """
        Compute the softmax sharpness parameter beta (inverse temperature, beta = 1 / T) from hand-set rules:
        - High Need for Closure and low Affective Volatility yield higher beta (sharper choice).
        - High Affective Volatility or high concept-graph frustration Phi lower beta (flatter choice).
        """
        base_beta = 2.8 + (2.4 * need_for_closure)
        thermal_noise = 1.0 + (0.9 * affective_volatility) + (0.8 * frustration_index)
        beta = base_beta / thermal_noise

        if active_context == "FORMAL_ACADEMIC":
            beta *= 1.15  # Cooler, analytical precision
        elif active_context == "HIGH_STAKES_CRISIS":
            beta *= 1.08  # Rigid boundary locking under high closure
        elif active_context == "INTERPERSONAL_DIALOGUE":
            beta *= 0.88  # Warmer, exploratory flexibility

        return round(max(0.8, min(12.0, beta)), 3)

    def _detect_situational_context(
        self,
        scenario: str,
        caps_matrix: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Classify scenario into one of Mischel's 4 CAPS situational contexts:
        FORMAL_ACADEMIC, HIGH_STAKES_CRISIS, STRATEGIC_NEGOTIATION, INTERPERSONAL_DIALOGUE.
        """
        words = set(re.findall(r"[^\W_]+", scenario.replace("İ", "i").lower(), re.UNICODE))
        scores: Dict[str, int] = {}
        for ctx_name, markers in CAPS_CONTEXT_MARKERS.items():
            scores[ctx_name] = sum(
                1 for w in words if w in markers or any(len(m) >= 5 and w.startswith(m) for m in markers)
            )

        best_ctx = max(scores, key=scores.get) if any(scores.values()) else "STRATEGIC_NEGOTIATION"
        ctx_profiles = caps_matrix.get("contexts", {})
        active_ctx_metrics = ctx_profiles.get(best_ctx, {})

        matched_signature = ""
        for sig in caps_matrix.get("if_then_signatures", []):
            if isinstance(sig, dict) and sig.get("if_context") == best_ctx:
                matched_signature = f"IF [{best_ctx}] -> THEN [{sig.get('then_behavior', '')}]"
                break
        if not matched_signature:
            matched_signature = (
                f"IF [{best_ctx}] -> THEN [Activate context-specific epistemic calibration and autonomy boundaries]"
            )

        return {
            "active_context": best_ctx,
            "context_marker_hits": scores.get(best_ctx, 0),
            "if_then_signature": matched_signature,
            "context_metrics": active_ctx_metrics,
            "contextual_plasticity_index": caps_matrix.get("contextual_plasticity_index", 0.15),
        }

    def _build_dual_layer_prediction(
        self,
        pref_data: Dict[str, Any],
        dominant_branch: str = "REJECT_AND_COUNTER",
        active_context: str = "STRATEGIC_NEGOTIATION",
    ) -> Dict[str, Any]:
        """
        Compute Samuelson's Dual-Layer Prediction separating stated reaction vs revealed action,
        adapting terminology naturally for interpersonal contexts vs strategic negotiations.
        """
        stated_pol = float(pref_data.get("stated_cooperation_polarity", 0.65))
        revealed_pol = float(pref_data.get("revealed_cooperation_polarity", 0.50))
        div_idx = float(pref_data.get("preference_divergence_index", round(abs(stated_pol - revealed_pol), 3)))
        verdict = pref_data.get("verdict", "CONGRUENT_ACTION_AND_RHETORIC")

        if active_context == "INTERPERSONAL_DIALOGUE":
            if stated_pol >= 0.55:
                stated_posture = "Measured Interpersonal Composure: Outwardly calm and conversational, avoiding hasty accusations."
            else:
                stated_posture = "Direct Interpersonal Candor: Expresses unease or sets a clear personal boundary."

            ip_action_map = {
                "REJECT_AND_COUNTER": "Quiet Boundary Calibration: Pulls back initiative and waits for clear communication before re-investing.",
                "STRATEGIC_CONCESSION": "Conditional Engagement: Stays approachable on routine plans while resetting expectations.",
                "SUBGAME_EQUILIBRIUM_ACCEPT": "Warm Continuity: Engages openly once clarity and reliability are restored.",
                "DEADLOCK_WALKAWAY": "Protective Distancing: Disengages to protect emotional energy and personal autonomy.",
            }
            revealed_action = ip_action_map.get(dominant_branch, ip_action_map["REJECT_AND_COUNTER"])
        else:
            if stated_pol >= 0.55:
                stated_posture = (
                    "Normative Diplomatic Openness: Target publicly frames response around institutional principles, "
                    "dialogue, and mutual governance standards."
                )
            else:
                stated_posture = (
                    "Principled Normative Critique: Target publicly articulates explicit reservations and methodological objections."
                )

            branch_action_map = {
                "REJECT_AND_COUNTER": (
                    "Autonomous Counter-Conditioning: Despite polite rhetoric, target operationally withholds sign-off "
                    "until asymmetric constraints are removed."
                ),
                "STRATEGIC_CONCESSION": (
                    "Tactical Conditional Concession: Target yields on secondary procedural items while locking in core autonomy."
                ),
                "SUBGAME_EQUILIBRIUM_ACCEPT": (
                    "Verified Structural Alignment: Target executes cooperative commitment once empirical guarantees are met."
                ),
                "DEADLOCK_WALKAWAY": (
                    "Unilateral Decoupling / Exit: Target exercises walkaway option to preserve institutional/personal independence."
                ),
            }
            revealed_action = branch_action_map.get(
                dominant_branch,
                branch_action_map["REJECT_AND_COUNTER"],
            )

        return {
            "stated_public_reaction": {
                "posture": stated_posture,
                "cooperation_probability": round(stated_pol, 3),
            },
            "revealed_strategic_action": {
                "operational_move": revealed_action,
                "executed_branch": dominant_branch,
                "cooperation_probability": round(revealed_pol, 3),
            },
            "preference_divergence_index": round(div_idx, 3),
            "divergence_verdict": verdict,
        }

    def _compute_calibrated_confidence(
        self,
        evaluator: ProfileEvaluator,
        features_data: Dict[str, Any],
        stylometric_fidelity: Optional[float],
        has_mindset: bool,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Compute empirically calibrated confidence score from:
        1. Out-of-sample Temporal Holdout Brier Score (1 - BS), or discounted prior when holdout=0
        2. Bayesian 95% Credible Interval precision (1 - uncertainty_margin)
        3. Stylometric Fidelity Score (0.0 when corpus insufficient for stylometric comparison)
        """
        backtest = evaluator.run_temporal_backtest(holdout_ratio=0.25)
        raw_emp = backtest.get("empirical_confidence_score")
        if raw_emp is None:
            brier_conf = float(backtest.get("prior_fallback_confidence", 0.68)) * 0.65
        else:
            brier_conf = float(raw_emp)

        loss_ci = features_data.get("loss_aversion_index", {})
        unc_margin = float(loss_ci.get("uncertainty_margin", 0.35 if not features_data else 0.18))
        bayesian_precision = max(0.20, min(0.95, 1.0 - (unc_margin * 0.8)))
        stylo_val = 0.0 if stylometric_fidelity is None else float(stylometric_fidelity)

        base_weight = (0.50 * brier_conf) + (0.30 * bayesian_precision) + (0.20 * stylo_val)
        if not has_mindset:
            base_weight *= 0.85

        calibrated_conf = round(max(0.15, min(0.96, base_weight)), 2)
        return calibrated_conf, backtest
