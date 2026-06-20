"""Bias-mitigation experiments (SPEC FR9.2): post-processing threshold optimization and reweighting.

Post-processing group-specific thresholds can equalize true-positive rate (equal opportunity) across
groups. This is transparent and effective, but it is also disparate TREATMENT (different decision
rules by race), which is in legal and ethical tension with disparate-impact goals. The runner reports
that tradeoff explicitly; nothing here decides it.
"""

from __future__ import annotations

import numpy as np


def threshold_for_tpr(y: np.ndarray, p: np.ndarray, target_tpr: float) -> float:
    """Smallest score threshold whose true-positive rate is at least ``target_tpr``.

    Lower thresholds flag more cases and raise TPR, so we scan positives' scores from high to low and
    take the cutoff where the cumulative share of positives caught reaches the target.
    """
    pos = p[y == 1]
    if pos.size == 0:
        return 0.5
    cutoffs = np.sort(pos)[::-1]
    k = int(np.ceil(target_tpr * len(cutoffs))) - 1
    k = min(max(k, 0), len(cutoffs) - 1)
    return float(cutoffs[k])


def equal_opportunity_thresholds(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, *, target_tpr: float,
    min_positives: int = 50,
) -> dict[str, float]:
    """Per-group thresholds that each achieve ``target_tpr`` (equalized opportunity).

    Groups with too few positives fall back to the global threshold rather than fitting noise.
    """
    global_thr = threshold_for_tpr(y, p, target_tpr)
    out: dict[str, float] = {}
    for g in sorted({str(x) for x in groups if x is not None and str(x) != "nan"}):
        m = groups == g
        if int((y[m] == 1).sum()) < min_positives:
            out[g] = global_thr
        else:
            out[g] = threshold_for_tpr(y[m], p[m], target_tpr)
    return out


def apply_group_thresholds(p: np.ndarray, groups: np.ndarray, thresholds: dict[str, float],
                           default: float = 0.5) -> np.ndarray:
    """Binarize predictions using a per-group threshold map."""
    thr = np.array([thresholds.get(str(g), default) for g in groups])
    return (p >= thr).astype(int)


def reweight_sample_weights(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Pre-processing reweighting: weight so each group x outcome cell has equal total mass.

    Upweights underrepresented (group, outcome) combinations, e.g. preterm births in smaller groups,
    so the model "sees" them more. Returns a weight per row, mean-normalized to 1.
    """
    w = np.ones(len(y), dtype=float)
    labels = np.array([str(g) for g in groups])
    n = len(y)
    for g in np.unique(labels):
        for cls in (0, 1):
            cell = (labels == g) & (y == cls)
            c = int(cell.sum())
            if c:
                w[cell] = n / (len(np.unique(labels)) * 2 * c)
    return w / w.mean()
