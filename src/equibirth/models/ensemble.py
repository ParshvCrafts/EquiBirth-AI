"""Out-of-fold stacked logistic meta-learner over base-model probabilities (roadmap item 2).

Stacking discipline: the meta-learner must never see a base prediction that was produced by a
model trained on the same row (that is meta-leakage). Here the BASE probabilities arriving are
already out-of-sample for the rows they score (each base model was fit on dev_train and scored
on dev_val/dev_test/held_out), so the remaining risk is the META fit itself; we still fit the
logistic stack with internal K-fold cross-fitting and report the cross-fitted probabilities.
Logit-transformed inputs (standard for probability stacking) keep the meta-model linear in
log-odds space. The stack is deliberately simple: with base models this correlated and signal
this weak, anything fancier overfits.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _design(base: dict) -> tuple[list, np.ndarray]:
    names = sorted(base)
    return names, np.column_stack([_logit(base[k]) for k in names])


def oof_stack(base: dict, y: np.ndarray, *, n_folds: int = 5, seed: int = 42):
    """Cross-fitted logistic stack.

    ``base``: {model_name: probs} on a COMMON row set (e.g. dev_val). Returns
    ``(meta_model, oof_probs)`` where ``oof_probs[i]`` comes from the fold whose training
    excluded row i, and ``meta_model`` is refit on all rows for downstream scoring.
    """
    if len(base) < 2:
        raise ValueError("stacking needs at least two base models")
    y = np.asarray(y).astype(int)
    names, Z = _design(base)
    oof = np.zeros(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr_idx, te_idx in skf.split(Z, y):
        m = LogisticRegression(max_iter=2000, random_state=seed).fit(Z[tr_idx], y[tr_idx])
        oof[te_idx] = m.predict_proba(Z[te_idx])[:, 1]
    meta = LogisticRegression(max_iter=2000, random_state=seed).fit(Z, y)
    meta.feature_names_ = names  # so weights are reportable by name
    return meta, oof


def predict_stack(meta, base: dict) -> np.ndarray:
    """Score the fitted stack on a new partition's base probabilities."""
    names, Z = _design(base)
    if getattr(meta, "feature_names_", names) != names:
        raise ValueError(f"base model set mismatch: expected {meta.feature_names_}, got {names}")
    return meta.predict_proba(Z)[:, 1]
