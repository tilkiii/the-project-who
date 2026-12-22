"""Divergence between word-frequency profiles, used by the chat gate's style check."""

from __future__ import annotations

import math
from typing import List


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
