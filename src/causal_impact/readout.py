"""Read out a finished randomised campaign: was the split fair, and what did the campaign change?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Effect:
    treated: float
    control: float
    difference: float
    lower: float
    upper: float
    p_value: float


def split_check(counts: list[int]) -> float:
    """P-value that the groups are equal in size by chance. A tiny value means the split went wrong."""
    return float(stats.chisquare(counts).pvalue)


def difference_in_means(treated, control, confidence: float = 0.95) -> Effect:
    """Treated minus control with a Welch interval. For a 0/1 outcome this is a difference in rates."""
    t, c = np.asarray(treated, dtype=float), np.asarray(control, dtype=float)
    if len(t) < 2 or len(c) < 2:
        raise ValueError("each group needs at least two people")
    vt, vc = t.var(ddof=1) / len(t), c.var(ddof=1) / len(c)
    se = float(np.sqrt(vt + vc))
    diff = float(t.mean() - c.mean())
    if se == 0:
        return Effect(float(t.mean()), float(c.mean()), diff, diff, diff, float("nan"))
    dof = (vt + vc) ** 2 / (vt**2 / (len(t) - 1) + vc**2 / (len(c) - 1))
    half = float(stats.t.ppf(0.5 + confidence / 2, dof)) * se
    p = float(2 * stats.t.sf(abs(diff / se), dof))
    return Effect(float(t.mean()), float(c.mean()), diff, diff - half, diff + half, p)


def holm(p_values: list[float]) -> list[float]:
    """Holm adjustment: testing several things at once makes a lucky result more likely."""
    order = np.argsort(p_values)
    out, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        out[i] = running
    return out
