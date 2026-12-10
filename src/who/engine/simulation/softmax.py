"""Softmax choice rule over heuristic action scores, and simplex rounding."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional


def _round_simplex(probs: Dict[str, float], decimals: int = 6) -> Dict[str, float]:
    """
    Round a discrete probability distribution to `decimals` decimal places while
    preserving exact sum == 1.0 via largest-remainder allocation.
    """
    if not probs:
        return {}
    keys = list(probs.keys())
    total = sum(max(0.0, float(v)) for v in probs.values())
    if total <= 0.0:
        normed = [1.0 / len(keys)] * len(keys)
    else:
        normed = [max(0.0, float(probs[k])) / total for k in keys]

    scale = 10 ** decimals
    scaled = [p * scale for p in normed]
    floors = [int(math.floor(x)) for x in scaled]
    rem = scale - sum(floors)
    order = sorted(range(len(keys)), key=lambda i: scaled[i] - floors[i], reverse=True)
    for idx_r in range(max(0, rem)):
        floors[order[idx_r % len(keys)]] += 1
    return {keys[i]: round(floors[i] / scale, decimals) for i in range(len(keys))}


def compute_softmax_action_distribution(
    utilities: Dict[str, float],
    beta: float = 3.5,
) -> Dict[str, Any]:
    """
    Temperature-scaled softmax over heuristic action scores (a logit choice rule).

    The scores come from hand-set heuristic weights, not from estimated utilities, so the output
    is a heuristic weighting rather than an equilibrium or a physical ensemble.
    - Normalizer (log-sum-exp): log Z(beta) = ln sum_i exp(beta * U_i)
    - Action probability: P(a_i) = exp(beta * U_i) / Z(beta)
    - Shannon entropy: S = - sum_i P(a_i) * ln(P(a_i))
    - Score sensitivity: C(beta) = beta^2 * Var_P(U)
    - Negative soft-max score: F = -(1 / beta) * ln(Z)
    - Soft-max score (smoothed maximum): V = +(1 / beta) * ln(Z) = -F

    Output keys keep their historical names (``partition_function_Z``,
    ``helmholtz_free_energy_F``, ``specific_heat_capacity_C``, ...) for backward compatibility.
    """
    beta_raw = float(beta)
    if not utilities:
        is_zero_beta = beta_raw <= 1e-9
        eff_b = 0.0 if is_zero_beta else min(25.0, beta_raw)
        return {
            "probabilities": {},
            "partition_function_Z": 1.0,
            "log_partition_function_logZ": 0.0,
            "expected_utility_U": 0.0,
            "utility_variance_VarU": 0.0,
            "specific_heat_capacity_C": 0.0,
            "shannon_entropy_S": 0.0,
            "normalized_entropy": 0.0,
            "helmholtz_free_energy_F": None if is_zero_beta else 0.0,
            "smoothed_max_utility_logZ": None if is_zero_beta else 0.0,
            "inverse_temperature_beta": 0.0 if is_zero_beta else round(eff_b, 3),
            "cognitive_temperature_T": None if is_zero_beta else round(1.0 / eff_b, 4),
        }

    if beta_raw <= 1e-9:
        # Exact infinite-temperature / zero-beta limit (T -> inf): exact uniform distribution
        k_len = len(utilities)
        inv_k = 1.0 / k_len
        probs_uniform = _round_simplex({k: inv_k for k in utilities}, decimals=6)
        expected_u = sum(utilities.values()) * inv_k
        expected_u2 = sum((u * u) for u in utilities.values()) * inv_k
        var_u = max(0.0, expected_u2 - (expected_u ** 2))
        entropy_s = math.log(k_len) if k_len > 1 else 0.0
        norm_entropy = 1.0 if k_len > 1 else 0.0
        return {
            "probabilities": probs_uniform,
            "partition_function_Z": float(k_len),
            "log_partition_function_logZ": round(entropy_s, 6),
            "expected_utility_U": round(expected_u, 4),
            "utility_variance_VarU": round(var_u, 5),
            "specific_heat_capacity_C": 0.0,
            "shannon_entropy_S": round(entropy_s, 4),
            "normalized_entropy": round(norm_entropy, 4),
            "helmholtz_free_energy_F": None,
            "smoothed_max_utility_logZ": None,
            "inverse_temperature_beta": 0.0,
            "cognitive_temperature_T": None,
        }

    eff_beta = min(25.0, beta_raw)
    temp_t = 1.0 / eff_beta

    max_u = max(utilities.values())
    shifted_exps = {k: math.exp(max(-745.0, eff_beta * (u - max_u))) for k, u in utilities.items()}
    sum_shifted = sum(shifted_exps.values()) or 1.0

    probs = {k: val / sum_shifted for k, val in shifted_exps.items()}
    log_z = (eff_beta * max_u) + math.log(sum_shifted)
    partition_z: Optional[float] = round(math.exp(log_z), 4) if -700.0 <= log_z <= 700.0 else None

    expected_u = sum(probs[k] * utilities[k] for k in utilities)
    expected_u2 = sum(probs[k] * (utilities[k] ** 2) for k in utilities)
    var_u = max(0.0, expected_u2 - (expected_u ** 2))
    specific_heat_c = (eff_beta ** 2) * var_u

    entropy_s = -sum(p * math.log(max(p, 1e-12)) for p in probs.values())
    max_entropy = math.log(len(utilities)) if len(utilities) > 1 else 1.0
    norm_entropy = entropy_s / max_entropy

    # Smoothed max score V = T * ln(Z); legacy key helmholtz_free_energy_F stores F = -V
    smoothed_max_u = max_u + temp_t * math.log(sum_shifted)
    free_energy_f = -smoothed_max_u

    return {
        "probabilities": _round_simplex(probs, decimals=6),
        "partition_function_Z": partition_z,
        "log_partition_function_logZ": round(log_z, 6),
        "expected_utility_U": round(expected_u, 4),
        "utility_variance_VarU": round(var_u, 5),
        "specific_heat_capacity_C": round(specific_heat_c, 4),
        "shannon_entropy_S": round(entropy_s, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "helmholtz_free_energy_F": round(free_energy_f, 4),
        "smoothed_max_utility_logZ": round(smoothed_max_u, 4),
        "inverse_temperature_beta": round(eff_beta, 3),
        "cognitive_temperature_T": round(temp_t, 4),
    }
