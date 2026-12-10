"""Divergence, calibration and conformal-prediction metrics used by the evaluator."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


def _kl_divergence(p: List[float], q: List[float]) -> float:
    """Compute Kullback-Leibler divergence D_KL(P || Q) with Laplace smoothing."""
    eps = 1e-9
    total = 0.0
    for pi, qi in zip(p, q):
        pi_s = max(pi, eps)
        qi_s = max(qi, eps)
        total += pi_s * math.log2(pi_s / qi_s)
    return max(0.0, total)


def compute_jensen_shannon_divergence(p: List[float], q: List[float]) -> float:
    """
    Compute normalized Jensen-Shannon Divergence JSD(P || Q) in [0, 1] (base-2 log).
    JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M), where M = 0.5 * (P + Q).
    """
    if not p or not q or len(p) != len(q):
        return 0.0
    sum_p = sum(p) or 1.0
    sum_q = sum(q) or 1.0
    p_norm = [max(1e-9, x / sum_p) for x in p]
    q_norm = [max(1e-9, x / sum_q) for x in q]
    m = [0.5 * (pi + qi) for pi, qi in zip(p_norm, q_norm)]
    jsd = 0.5 * _kl_divergence(p_norm, m) + 0.5 * _kl_divergence(q_norm, m)
    return round(min(1.0, max(0.0, jsd)), 4)


def compute_murphy_brier_decomposition(
    predictions: List[float],
    outcomes: List[float],
    n_bins: int = 5,
) -> Dict[str, Any]:
    """
    Exact Within-Bin Corrected Murphy (1973) Brier Score Decomposition & Expected Calibration Error (ECE):
    BS = Reliability (REL) - Resolution (RES) + Uncertainty (UNC) + Within_Bin_Correction (WBC)
    Both exact_bs and bin terms are computed consistently on predictions clamped to [0, 1]
    so REL - RES + UNC + WBC == brier_score holds to machine precision even when inputs exceed [0, 1].
    """
    n_tot = len(predictions)
    if n_tot == 0 or len(outcomes) != n_tot:
        return {
            "brier_score": None,
            "raw_unclamped_brier_score": None,
            "clamped_predictions_count": 0,
            "reliability_rel": None,
            "resolution_res": None,
            "uncertainty_unc": None,
            "within_bin_correction_wbc": None,
            "reconstructed_brier_score": None,
            "decomposition_identity_error": 0.0,
            "expected_calibration_error_ece": None,
            "bins": [],
        }

    b_count = max(2, int(n_bins))
    bins_p: List[List[float]] = [[] for _ in range(b_count)]
    bins_y: List[List[float]] = [[] for _ in range(b_count)]
    clamped_preds: List[float] = []
    clamped_count = 0

    for p_val, y_val in zip(predictions, outcomes):
        p_raw = float(p_val)
        p_clamped = min(1.0, max(0.0, p_raw))
        if p_clamped != p_raw:
            clamped_count += 1
        clamped_preds.append(p_clamped)
        b_idx = min(b_count - 1, int(p_clamped * b_count))
        bins_p[b_idx].append(p_clamped)
        bins_y[b_idx].append(float(y_val))

    y_bar = sum(outcomes) / n_tot
    unc = y_bar * (1.0 - y_bar)
    rel = 0.0
    res = 0.0
    wbc = 0.0
    ece = 0.0
    bin_records: List[Dict[str, Any]] = []

    for b_idx in range(b_count):
        p_list = bins_p[b_idx]
        y_list = bins_y[b_idx]
        n_b = len(p_list)
        if n_b == 0:
            continue
        p_bar_b = sum(p_list) / n_b
        y_bar_b = sum(y_list) / n_b
        w_b = n_b / n_tot
        rel += w_b * ((p_bar_b - y_bar_b) ** 2)
        res += w_b * ((y_bar_b - y_bar) ** 2)
        ece += w_b * abs(p_bar_b - y_bar_b)
        for p_i, y_i in zip(p_list, y_list):
            wbc += ((p_i - p_bar_b) ** 2 - 2.0 * (p_i - p_bar_b) * (y_i - y_bar_b)) / n_tot
        bin_records.append({
            "bin_index": b_idx,
            "count": n_b,
            "mean_predicted": round(p_bar_b, 4),
            "empirical_frequency": round(y_bar_b, 4),
            "abs_calibration_gap": round(abs(p_bar_b - y_bar_b), 4),
        })

    exact_bs = sum((p_c - float(y)) ** 2 for p_c, y in zip(clamped_preds, outcomes)) / n_tot
    raw_bs = sum((float(p) - float(y)) ** 2 for p, y in zip(predictions, outcomes)) / n_tot
    reconstructed_bs = rel - res + unc + wbc

    return {
        "brier_score": round(exact_bs, 6),
        "raw_unclamped_brier_score": round(raw_bs, 6),
        "clamped_predictions_count": clamped_count,
        "reliability_rel": round(rel, 6),
        "resolution_res": round(res, 6),
        "uncertainty_unc": round(unc, 6),
        "within_bin_correction_wbc": round(wbc, 6),
        "reconstructed_brier_score": round(reconstructed_bs, 6),
        "decomposition_identity_error": round(abs(exact_bs - reconstructed_bs), 9),
        "expected_calibration_error_ece": round(ece, 4),
        "bins": bin_records,
    }


def validate_conformal_alpha(alpha: float) -> float:
    """Validate conformal miscoverage level alpha strictly in (0, 1)."""
    val = float(alpha)
    if not math.isfinite(val) or val <= 0.0 or val >= 1.0:
        raise ValueError(f"Conformal alpha must be finite and strictly in (0, 1), got {alpha!r}")
    return val


def compute_split_conformal_prediction_set(
    probabilities: Dict[str, float],
    calibration_nonconformity_scores: Optional[List[float]] = None,
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """
    Compute a finite-sample Split Conformal Prediction Set C_alpha(x) over discrete actions:
    - Nonconformity score: s(x, y) = 1 - P(y | x).
    - Finite-sample quantile rank: k = ceil((n_cal + 1) * (1 - alpha)).
    - When k > n_cal (insufficient calibration points for nominal 1 - alpha), q_hat = +inf
      and ALL actions are included so the finite-sample marginal coverage guarantee >= 1 - alpha holds strictly.
    """
    eff_alpha = validate_conformal_alpha(alpha)

    if not probabilities:
        return {
            "alpha": round(eff_alpha, 4),
            "target_coverage": round(1.0 - eff_alpha, 4),
            "q_hat_threshold": 1.0,
            "q_hat_is_infinite": False,
            "prediction_set": [],
            "set_cardinality": 0,
            "cumulative_probability_mass": 0.0,
        }

    sorted_acts = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    q_hat_is_infinite = False

    if calibration_nonconformity_scores and len(calibration_nonconformity_scores) >= 1:
        s_sorted = sorted(float(s) for s in calibration_nonconformity_scores)
        n_cal = len(s_sorted)
        k_order = math.ceil((n_cal + 1) * (1.0 - eff_alpha))
        if k_order > n_cal:
            q_hat_is_infinite = True
            q_hat_out: Optional[float] = None
            pred_set = [act for act, _ in sorted_acts]
        else:
            q_hat = s_sorted[max(0, k_order - 1)]
            q_hat_out = round(q_hat, 4)
            pred_set = [act for act, pr in sorted_acts if (1.0 - pr) <= q_hat + 1e-9]
    else:
        # Cumulative conformal mass fallback when no calibration scores are supplied
        q_hat_out = round(1.0 - eff_alpha, 4)
        pred_set = []
        cum = 0.0
        for act, pr in sorted_acts:
            pred_set.append(act)
            cum += pr
            if cum >= (1.0 - eff_alpha) - 1e-9:
                break

    if not pred_set:
        pred_set = [sorted_acts[0][0]]

    cum_mass = sum(probabilities.get(a, 0.0) for a in pred_set)
    return {
        "alpha": round(eff_alpha, 4),
        "target_coverage": round(1.0 - eff_alpha, 4),
        "q_hat_threshold": q_hat_out,
        "q_hat_is_infinite": q_hat_is_infinite,
        "prediction_set": pred_set,
        "set_cardinality": len(pred_set),
        "cumulative_probability_mass": round(cum_mass, 4),
    }
