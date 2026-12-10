"""Fisher z-transform helpers for correlation meta-analysis."""

from __future__ import annotations

import math


def fisher_z(r: float) -> float:
    """Fisher's r-to-z transformation for meta-analytic correlation pooling."""
    r_clamped = max(-0.995, min(0.995, float(r)))
    return 0.5 * math.log((1.0 + r_clamped) / (1.0 - r_clamped))


def inv_fisher_z(z: float) -> float:
    """Inverse Fisher z transformation (z to r)."""
    return math.tanh(z)
