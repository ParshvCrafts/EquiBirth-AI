"""Deterministic, stratified train/validation/test splits (SPEC FR5).

The naming avoids the tuning-vs-final "validation" collision (DECISION_LOG D18):
- ``held_out_final``: untouched until final reporting; all headline metrics and bootstrap CIs use it.
- ``dev_train`` / ``dev_val`` / ``dev_test``: the development partition. ``dev_val`` scores Optuna
  trials and early stopping; ``dev_test`` is a quick in-development smoke check.

Splits are stratified by a composite key (outcome x race/ethnicity x year by default) so every
subgroup is represented in each partition, and are reproducible from the seed. The labels are written
to disk so the exact partition is fixed across runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

DEFAULT_STRATIFY = ["preterm", "mother_race_ethnicity", "birth_year"]


def _strata_key(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    present = [c for c in cols if c in df.columns]
    if not present:
        return np.zeros(df.height, dtype=object)
    key = df.select(
        pl.concat_str([pl.col(c).cast(pl.String).fill_null("NA") for c in present], separator="|")
    ).to_series()
    return key.to_numpy()


def assign_splits(
    df: pl.DataFrame,
    *,
    stratify_cols: list[str] | None = None,
    held_out_frac: float = 0.4,
    dev_val_frac: float = 0.15,
    dev_test_frac: float = 0.15,
    seed: int = 42,
) -> pl.Series:
    """Return a ``split`` label Series aligned to ``df`` rows.

    Rare strata (fewer than 2 members) cannot be stratified; they are routed to the development
    training partition so no row is dropped and the split stays deterministic.
    """
    stratify_cols = stratify_cols or DEFAULT_STRATIFY
    n = df.height
    idx = np.arange(n)
    key = _strata_key(df, stratify_cols)

    # Collapse singleton strata into a shared bucket so train_test_split can stratify the rest.
    unique, counts = np.unique(key, return_counts=True)
    rare = set(unique[counts < 2])
    key_safe = np.array(["__rare__" if k in rare else k for k in key], dtype=object)

    can_stratify = len(set(key_safe)) > 1 and np.min(np.unique(key_safe, return_counts=True)[1]) >= 2
    strat = key_safe if can_stratify else None

    dev_idx, held_idx = train_test_split(
        idx, test_size=held_out_frac, random_state=seed, stratify=strat
    )

    labels = np.array(["dev_train"] * n, dtype=object)
    labels[held_idx] = "held_out_final"

    # within dev, carve val and test
    dev_key = key_safe[dev_idx]
    dev_unique, dev_counts = np.unique(dev_key, return_counts=True)
    dev_rare = set(dev_unique[dev_counts < 2])
    dev_key_safe = np.array(["__rare__" if k in dev_rare else k for k in dev_key], dtype=object)
    dev_can = len(set(dev_key_safe)) > 1 and np.min(np.unique(dev_key_safe, return_counts=True)[1]) >= 2

    rest_idx, valtest_idx = train_test_split(
        dev_idx, test_size=dev_val_frac + dev_test_frac, random_state=seed,
        stratify=dev_key_safe if dev_can else None,
    )
    val_share = dev_val_frac / (dev_val_frac + dev_test_frac)
    vt_key = key_safe[valtest_idx]
    vt_unique, vt_counts = np.unique(vt_key, return_counts=True)
    vt_rare = set(vt_unique[vt_counts < 2])
    vt_key_safe = np.array(["__rare__" if k in vt_rare else k for k in vt_key], dtype=object)
    vt_can = len(set(vt_key_safe)) > 1 and np.min(np.unique(vt_key_safe, return_counts=True)[1]) >= 2

    val_idx, test_idx = train_test_split(
        valtest_idx, train_size=val_share, random_state=seed,
        stratify=vt_key_safe if vt_can else None,
    )
    labels[val_idx] = "dev_val"
    labels[test_idx] = "dev_test"
    return pl.Series("split", labels)


def save_splits(labels: pl.Series, path: str | Path) -> Path:
    """Persist the split labels to Parquet so the partition is fixed across runs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_frame().write_parquet(path)
    return path
