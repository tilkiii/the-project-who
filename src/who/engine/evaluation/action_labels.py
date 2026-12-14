"""Evaluation against action-labeled decisions and temporal causality checks."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from who.engine.evaluation.metrics import (
    compute_murphy_brier_decomposition,
    compute_split_conformal_prediction_set,
    validate_conformal_alpha,
)


def _perturb_value(key: str, val: Any, rng: Any) -> Any:
    """Return a different value of a similar type, used to scramble future turns."""
    if isinstance(val, bool):
        return not val
    if isinstance(val, (int, float)):
        return type(val)(rng.uniform(-1000.0, 1000.0)) + (1 if val == 0 else 0)
    if isinstance(val, str):
        return f"PERTURBED_{key}_{rng.randint(100000, 999999)}"
    if isinstance(val, (list, tuple)):
        return type(val)([f"PERTURBED_{key}_{rng.randint(100000, 999999)}"])
    if isinstance(val, dict):
        return {f"PERTURBED_{key}": rng.randint(100000, 999999)}
    return f"PERTURBED_{key}_{rng.randint(100000, 999999)}"

class ActionLabelEvaluationMixin:
    """Model-ladder evaluation on action-labeled decisions and temporal causality invariance."""

    @staticmethod
    def evaluate_action_labeled_decisions(
        decisions: List[Dict[str, Any]],
        holdout_ratio: float = 0.25,
        alpha: float = 0.10,
    ) -> Dict[str, Any]:
        """
        Evaluate true action-labeled behavioral decision records across the canonical 4-branch action space:
        - Canonical action labels:
          SUBGAME_EQUILIBRIUM_ACCEPT (aliases: 'Accept-Deal', 'ACCEPT', 'accept')
          REJECT_AND_COUNTER (aliases: 'Counter-Offer', 'COUNTER', 'counter')
          STRATEGIC_CONCESSION (aliases: 'Concession', 'CONCESSION', 'concession')
          DEADLOCK_WALKAWAY (aliases: 'Walk-Away', 'Reject-Deal', 'DEADLOCK', 'walkaway')
        - Evaluates cleanly separated model ladder fitted strictly on train_rows (zero test leakage):
          B0_TRAINING_BASE_RATE, B1_COVARIATES_ONLY_LOGIT, E1_CAPS_CLAUSE_LOGIT, M_T_SCALAR_TEMPERATURE,
          E2_BAL_COUNTERFACTUAL, E2_W_PERMUTED_CONTROL, E2a_JOINT_GIBBS_KAPPA_ONLY,
          E2b_REDLINE_GUARD_ONLY, E2_FULL_GIBBS_AND_REDLINE.
        - Reports Multiclass Log-Score, Multiclass Brier Score, Training-Prior Brier Skill Score (BSS),
          Murphy Brier Decomposition, per-class Brier scores, Split Conformal empirical coverage,
          mean conformal set size, and per-class conformal coverage.
        """
        eff_alpha = validate_conformal_alpha(alpha)
        actions = [
            "SUBGAME_EQUILIBRIUM_ACCEPT",
            "REJECT_AND_COUNTER",
            "STRATEGIC_CONCESSION",
            "DEADLOCK_WALKAWAY",
        ]
        alias_map = {
            "subgame_equilibrium_accept": "SUBGAME_EQUILIBRIUM_ACCEPT",
            "accept-deal": "SUBGAME_EQUILIBRIUM_ACCEPT",
            "accept": "SUBGAME_EQUILIBRIUM_ACCEPT",
            "reject_and_counter": "REJECT_AND_COUNTER",
            "counter-offer": "REJECT_AND_COUNTER",
            "counter": "REJECT_AND_COUNTER",
            "strategic_concession": "STRATEGIC_CONCESSION",
            "concession": "STRATEGIC_CONCESSION",
            "deadlock_walkaway": "DEADLOCK_WALKAWAY",
            "walk-away": "DEADLOCK_WALKAWAY",
            "reject-deal": "DEADLOCK_WALKAWAY",
            "deadlock": "DEADLOCK_WALKAWAY",
            "walkaway": "DEADLOCK_WALKAWAY",
        }

        normalized_rows: List[Dict[str, Any]] = []
        for row in decisions:
            raw_act = str(row.get("observed_action", "")).strip().lower()
            canon_act = alias_map.get(raw_act, row.get("observed_action", ""))
            if canon_act not in actions:
                continue
            rl_val = float(row.get("red_line_violation", 0.0))
            c_pol_val = float(row.get("clause_polarity", 0.0))
            default_frust = 1.0 if (rl_val > 0.25 or abs(c_pol_val) < 0.35) else 0.25
            normalized_rows.append({
                "leverage": float(row.get("counterparty_leverage", row.get("leverage", 0.50))),
                "asymmetry": float(row.get("information_asymmetry", row.get("asymmetry", 0.30))),
                "reputation_risk": float(row.get("reputation_risk", 0.35)),
                "deadline_days": float(row.get("deadline_days", 5.0)),
                "clause_polarity": c_pol_val,
                "red_line_violation": rl_val,
                "frustration_activation": float(row.get("frustration_activation", default_frust)),
                "observed_action": canon_act,
            })

        if len(normalized_rows) < 4:
            return {
                "status": "INSUFFICIENT_LABELED_DECISIONS",
                "total_decisions": len(normalized_rows),
                "multiclass_brier_score": None,
                "brier_skill_score_bss": None,
                "multiclass_log_loss": None,
                "conformal_empirical_coverage": None,
                "mean_conformal_set_size": None,
                "per_class_conformal_coverage": {},
                "per_class_brier_score": {},
            }

        split_idx = max(2, int(len(normalized_rows) * (1.0 - holdout_ratio)))
        if split_idx >= len(normalized_rows):
            split_idx = len(normalized_rows) - 1

        train_all = normalized_rows[:split_idx]
        test_rows = normalized_rows[split_idx:]

        # Independent 3-way split (train_fit / cal / test) when >= 6 non-test rows exist
        if len(train_all) >= 6:
            fit_idx = max(3, int(len(train_all) * 0.65))
            if fit_idx >= len(train_all):
                fit_idx = len(train_all) - 1
            train_fit_rows = train_all[:fit_idx]
            cal_rows = train_all[fit_idx:]
            calibration_fold_independent = True
        else:
            train_fit_rows = train_all
            cal_rows = train_all
            calibration_fold_independent = False

        act_to_idx = {a: idx for idx, a in enumerate(actions)}

        # B0: Training base-rate distribution fitted strictly on train_fit_rows
        train_counts = {a: 1.0 for a in actions}
        for r in train_fit_rows:
            train_counts[r["observed_action"]] += 1.0
        tot_tr = sum(train_counts.values())
        b0_probs = {a: train_counts[a] / tot_tr for a in actions}

        # B1: Ridge-regularized Multinomial Logit trained ONLY on train_fit_rows structural covariates
        def _cov_vec(r: Dict[str, Any]) -> List[float]:
            return [1.0, r["leverage"], r["asymmetry"], r["reputation_risk"], 1.0 / max(1.0, r["deadline_days"])]

        def _softmax_dict(u_map: Dict[str, float]) -> Dict[str, float]:
            m_u = max(u_map.values())
            exps = {a: math.exp(max(-700.0, u_map[a] - m_u)) for a in actions}
            z_u = sum(exps.values()) or 1.0
            return {a: exps[a] / z_u for a in actions}

        b1_weights = [[0.0] * 5 for _ in range(3)]
        ridge_l2 = 0.50
        lr_b1 = 0.25
        for _ in range(60):
            grads = [[0.0] * 5 for _ in range(3)]
            for r in train_fit_rows:
                x_c = _cov_vec(r)
                u_c = {actions[c]: sum(b1_weights[c][j] * x_c[j] for j in range(5)) for c in range(3)}
                u_c[actions[3]] = 0.0
                pr_c = _softmax_dict(u_c)
                y_idx = act_to_idx[r["observed_action"]]
                for c in range(3):
                    diff_c = (1.0 if y_idx == c else 0.0) - pr_c[actions[c]]
                    for j in range(5):
                        grads[c][j] += diff_c * x_c[j]
            step_scale = lr_b1 / max(1, len(train_fit_rows))
            for c in range(3):
                for j in range(5):
                    b1_weights[c][j] += step_scale * (grads[c][j] - ridge_l2 * b1_weights[c][j])

        def _predict_b1(r: Dict[str, Any]) -> Dict[str, float]:
            x_c = _cov_vec(r)
            u_c = {actions[c]: sum(b1_weights[c][j] * x_c[j] for j in range(5)) for c in range(3)}
            u_c[actions[3]] = 0.0
            return _softmax_dict(u_c)

        def _u_e1_map(r: Dict[str, Any], include_redline: bool = False) -> Dict[str, float]:
            lev = r["leverage"]
            asym = r["asymmetry"]
            rep = r["reputation_risk"]
            dl = max(1.0, r["deadline_days"])
            c_pol = r["clause_polarity"]
            rl_v = r["red_line_violation"] if include_redline else 0.0
            loss_av = 1.80
            mach = 0.40
            clos = 0.55
            return {
                "SUBGAME_EQUILIBRIUM_ACCEPT": (1.0 - lev) * (1.0 - rep) - (loss_av * asym) + 0.65 * c_pol - 1.25 * rl_v,
                "REJECT_AND_COUNTER": 0.60 * (1.0 - lev) + 0.35 * (1.0 - asym) + 0.25 * mach - 0.25 * c_pol + 0.55 * rl_v,
                "STRATEGIC_CONCESSION": 0.45 * lev * mach + (0.30 / dl) * clos - 0.25 * loss_av * rep + 0.25 * c_pol - 0.60 * rl_v,
                "DEADLOCK_WALKAWAY": 0.20 + 0.45 * loss_av * asym + 0.40 * rep - 0.35 * clos - 0.45 * c_pol + 0.95 * rl_v,
            }

        g_centered_loadings = {
            "SUBGAME_EQUILIBRIUM_ACCEPT": 0.65,
            "REJECT_AND_COUNTER": -0.55,
            "STRATEGIC_CONCESSION": 0.40,
            "DEADLOCK_WALKAWAY": 0.0,
        }
        g_permuted_loadings = {
            "SUBGAME_EQUILIBRIUM_ACCEPT": -0.40,
            "REJECT_AND_COUNTER": 0.65,
            "STRATEGIC_CONCESSION": -0.55,
            "DEADLOCK_WALKAWAY": 0.0,
        }
        beta_fixed = 3.2

        def _predict_u_map(
            u_map: Dict[str, float],
            beta_eff: float = beta_fixed,
            kappa_eff: float = 0.0,
            frust_act: float = 1.0,
            loadings: Optional[Dict[str, float]] = None,
        ) -> Dict[str, float]:
            if abs(kappa_eff) <= 1e-9:
                return _softmax_dict({a: beta_eff * u_map[a] for a in actions})
            ld = loadings or g_centered_loadings
            shift = kappa_eff * frust_act
            p_plus = _softmax_dict({a: beta_eff * (u_map[a] + shift * ld[a]) for a in actions})
            p_minus = _softmax_dict({a: beta_eff * (u_map[a] - shift * ld[a]) for a in actions})
            return {a: 0.5 * (p_plus[a] + p_minus[a]) for a in actions}

        # Tune tau for M_T strictly on train_fit_rows
        best_tau = 1.0
        best_mt_train_ll = float("inf")
        for tau_cand in [0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0, 2.5]:
            ll_sum = 0.0
            for r in train_fit_rows:
                pr = _predict_u_map(_u_e1_map(r, include_redline=False), beta_eff=beta_fixed / tau_cand)
                ll_sum += -math.log(max(pr[r["observed_action"]], 1e-9))
            if ll_sum < best_mt_train_ll:
                best_mt_train_ll = ll_sum
                best_tau = tau_cand

        # Tune kappa for E2a strictly on train_fit_rows
        best_kap = 0.0
        best_e2a_train_ll = float("inf")
        for kap_cand in [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25]:
            ll_sum = 0.0
            for r in train_fit_rows:
                pr = _predict_u_map(
                    _u_e1_map(r, include_redline=False),
                    beta_eff=beta_fixed,
                    kappa_eff=kap_cand,
                    frust_act=r["frustration_activation"],
                )
                ll_sum += -math.log(max(pr[r["observed_action"]], 1e-9))
            if ll_sum < best_e2a_train_ll:
                best_e2a_train_ll = ll_sum
                best_kap = kap_cand

        # Tune kappa for E2_BAL_COUNTERFACTUAL strictly on train_fit_rows (constant thermal dispersion, no scenario frustration contrast)
        mean_frust_fit = sum(r["frustration_activation"] for r in train_fit_rows) / max(1, len(train_fit_rows))
        best_kap_bal = 0.0
        best_bal_train_ll = float("inf")
        for kap_cand in [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25]:
            ll_sum = 0.0
            for r in train_fit_rows:
                pr = _predict_u_map(
                    _u_e1_map(r, include_redline=False),
                    beta_eff=beta_fixed,
                    kappa_eff=kap_cand,
                    frust_act=mean_frust_fit,
                )
                ll_sum += -math.log(max(pr[r["observed_action"]], 1e-9))
            if ll_sum < best_bal_train_ll:
                best_bal_train_ll = ll_sum
                best_kap_bal = kap_cand

        model_keys = [
            "B0_TRAINING_BASE_RATE",
            "B1_COVARIATES_ONLY_LOGIT",
            "E1_CAPS_CLAUSE_LOGIT",
            "M_T_SCALAR_TEMPERATURE",
            "E2_BAL_COUNTERFACTUAL",
            "E2_W_PERMUTED_CONTROL",
            "E2a_JOINT_GIBBS_KAPPA_ONLY",
            "E2b_REDLINE_GUARD_ONLY",
            "E2_FULL_GIBBS_AND_REDLINE",
        ]

        # Calibration nonconformity scores strictly from independent cal_rows
        cal_nonconf = [
            1.0 - _predict_u_map(
                _u_e1_map(r, include_redline=True),
                beta_eff=beta_fixed,
                kappa_eff=best_kap,
                frust_act=r["frustration_activation"],
            )[r["observed_action"]]
            for r in cal_rows
        ]

        brier_lists: Dict[str, List[float]] = {mk: [] for mk in model_keys}
        ll_lists: Dict[str, List[float]] = {mk: [] for mk in model_keys}
        per_class_brier_sums: Dict[str, float] = {a: 0.0 for a in actions}
        class_preds_ovr: Dict[str, List[float]] = {a: [] for a in actions}
        class_outcomes_ovr: Dict[str, List[float]] = {a: [] for a in actions}

        conformal_hits = 0
        set_sizes: List[int] = []
        class_counts: Dict[str, int] = {a: 0 for a in actions}
        class_conformal_hits: Dict[str, int] = {a: 0 for a in actions}
        top1_hits = 0
        top_class_preds: List[float] = []
        top_class_outcomes: List[float] = []

        for r in test_rows:
            y_act = r["observed_action"]
            u_e1 = _u_e1_map(r, include_redline=False)
            u_e2_rl = _u_e1_map(r, include_redline=True)

            preds_by_model = {
                "B0_TRAINING_BASE_RATE": b0_probs,
                "B1_COVARIATES_ONLY_LOGIT": _predict_b1(r),
                "E1_CAPS_CLAUSE_LOGIT": _predict_u_map(u_e1, beta_eff=beta_fixed, kappa_eff=0.0),
                "M_T_SCALAR_TEMPERATURE": _predict_u_map(u_e1, beta_eff=beta_fixed / best_tau, kappa_eff=0.0),
                "E2_BAL_COUNTERFACTUAL": _predict_u_map(u_e1, beta_eff=beta_fixed, kappa_eff=best_kap_bal, frust_act=mean_frust_fit),
                "E2_W_PERMUTED_CONTROL": _predict_u_map(u_e1, beta_eff=beta_fixed, kappa_eff=best_kap, frust_act=r["frustration_activation"], loadings=g_permuted_loadings),
                "E2a_JOINT_GIBBS_KAPPA_ONLY": _predict_u_map(u_e1, beta_eff=beta_fixed, kappa_eff=best_kap, frust_act=r["frustration_activation"]),
                "E2b_REDLINE_GUARD_ONLY": _predict_u_map(u_e2_rl, beta_eff=beta_fixed, kappa_eff=0.0),
                "E2_FULL_GIBBS_AND_REDLINE": _predict_u_map(u_e2_rl, beta_eff=beta_fixed, kappa_eff=best_kap, frust_act=r["frustration_activation"]),
            }

            for mk, p_map in preds_by_model.items():
                bs_m = sum((p_map[a] - (1.0 if a == y_act else 0.0)) ** 2 for a in actions) / len(actions)
                ll_m = -math.log(max(p_map[y_act], 1e-9))
                brier_lists[mk].append(bs_m)
                ll_lists[mk].append(ll_m)

            p_full = preds_by_model["E2_FULL_GIBBS_AND_REDLINE"]
            for a in actions:
                ind_a = 1.0 if a == y_act else 0.0
                per_class_brier_sums[a] += (p_full[a] - ind_a) ** 2
                class_preds_ovr[a].append(p_full[a])
                class_outcomes_ovr[a].append(ind_a)

            pred_top = max(p_full, key=p_full.get)
            if pred_top == y_act:
                top1_hits += 1
            top_class_preds.append(p_full[pred_top])
            top_class_outcomes.append(1.0 if pred_top == y_act else 0.0)

            conf_set = compute_split_conformal_prediction_set(p_full, cal_nonconf, alpha=eff_alpha)
            set_sizes.append(int(conf_set["set_cardinality"]))
            class_counts[y_act] += 1
            if y_act in conf_set["prediction_set"]:
                conformal_hits += 1
                class_conformal_hits[y_act] += 1

        n_te = len(test_rows)
        model_ladder: Dict[str, Dict[str, float]] = {}
        for mk in model_keys:
            model_ladder[mk] = {
                "brier_score": round(sum(brier_lists[mk]) / n_te, 4),
                "log_loss": round(sum(ll_lists[mk]) / n_te, 4),
            }
        # Preserve backward-compatible alias alongside separated ladder
        model_ladder["E2_JOINT_GIBBS_AND_REDLINE"] = dict(model_ladder["E2_FULL_GIBBS_AND_REDLINE"])

        mean_bs_e2 = model_ladder["E2_FULL_GIBBS_AND_REDLINE"]["brier_score"]
        mean_bs_b0 = max(1e-6, model_ladder["B0_TRAINING_BASE_RATE"]["brier_score"])
        bss_e2 = round((mean_bs_b0 - mean_bs_e2) / mean_bs_b0, 4)

        mean_ll_e2 = model_ladder["E2_FULL_GIBBS_AND_REDLINE"]["log_loss"]
        mean_ll_b0 = max(1e-6, model_ladder["B0_TRAINING_BASE_RATE"]["log_loss"])
        llss_e2 = round((mean_ll_b0 - mean_ll_e2) / mean_ll_b0, 4)

        per_class_conformal = {
            a: {
                "count": class_counts[a],
                "coverage": round(class_conformal_hits[a] / class_counts[a], 4),
            }
            for a in actions
            if class_counts[a] > 0
        }
        per_class_brier = {a: round(per_class_brier_sums[a] / n_te, 4) for a in actions}
        top1_murphy = compute_murphy_brier_decomposition(top_class_preds, top_class_outcomes)
        per_class_murphy = {
            a: compute_murphy_brier_decomposition(class_preds_ovr[a], class_outcomes_ovr[a], n_bins=5)
            for a in actions
        }

        return {
            "status": "COMPLETED",
            "total_decisions": len(normalized_rows),
            "training_decisions": len(train_all),
            "training_fit_decisions": len(train_fit_rows),
            "calibration_decisions": len(cal_rows),
            "calibration_fold_independent": calibration_fold_independent,
            "holdout_decisions": n_te,
            "multiclass_brier_score": mean_bs_e2,
            "reference_base_rate_brier": mean_bs_b0,
            "brier_skill_score_bss": bss_e2,
            "multiclass_log_loss": mean_ll_e2,
            "log_loss_skill_score_llss": llss_e2,
            "top1_action_accuracy_pct": round((top1_hits / n_te) * 100.0, 1),
            "conformal_alpha": round(eff_alpha, 4),
            "conformal_target_coverage": round(1.0 - eff_alpha, 4),
            "conformal_empirical_coverage": round(conformal_hits / n_te, 4),
            "mean_conformal_set_size": round(sum(set_sizes) / n_te, 4),
            "per_class_conformal_coverage": per_class_conformal,
            "per_class_brier_score": per_class_brier,
            "tuned_hyperparameters_train_only": {
                "M_T_tau": best_tau,
                "E2a_kappa": best_kap,
                "E2_BAL_kappa": best_kap_bal,
            },
            "top1_confidence_murphy_decomposition": top1_murphy,
            "murphy_brier_decomposition": top1_murphy,
            "per_class_murphy_decomposition": per_class_murphy,
            "model_ladder": model_ladder,
        }

    @staticmethod
    def verify_temporal_causality_invariance(
        turns: List[Dict[str, Any]],
        feature_extractor_fn: Any,
        check_indices: Optional[List[int]] = None,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Future-Perturbation Causal Invariance Gate (for sequential decision records):
        For each decision point t, randomly scrambles and alters all future turns (> t)
        (text, outcomes, final deal scores, post-survey ratings) and verifies that feature_extractor_fn(turns, t)
        returns the exact same value, detecting any temporal leakage immediately.
        """
        import random
        n_turns = len(turns)
        if n_turns < 2:
            return {"is_causally_invariant": True, "checked_turns": 0, "leakage_violations": []}

        indices = list(check_indices) if check_indices is not None else list(range(n_turns - 1))
        rng = random.Random(random_seed)
        violations: List[int] = []

        for t_idx in indices:
            if t_idx < 0 or t_idx >= n_turns - 1:
                continue
            orig_feat = feature_extractor_fn(turns, t_idx)

            # Perturb EVERY field of every future turn (observed_action, labels, scores, ...),
            # not a fixed list of keys, so no future field can leak unnoticed.
            mutated_future: List[Dict[str, Any]] = []
            for ft in reversed(turns[t_idx + 1:]):
                ft_copy = {key: _perturb_value(key, val, rng) for key, val in dict(ft).items()}
                mutated_future.append(ft_copy)

            perturbed_turns = list(turns[:t_idx + 1]) + mutated_future
            try:
                pert_feat = feature_extractor_fn(perturbed_turns, t_idx)
            except Exception:
                # Behaviour depends on future content (it broke when the future changed).
                violations.append(t_idx)
                continue
            if orig_feat != pert_feat:
                violations.append(t_idx)

        return {
            "is_causally_invariant": len(violations) == 0,
            "checked_turns": len(indices),
            "leakage_violations": violations,
        }
