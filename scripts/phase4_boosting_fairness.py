"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Phase 4: gradient boosting with Optuna, plus the start of the formal fairness audit.

Tunes XGBoost and LightGBM on dev_val (AUC-PR), isotonic-calibrates on dev_test, and reports held-out
metrics. Selects the better booster by dev_test AUC-PR (never the held-out set), sets a screening
threshold on dev_val for a target sensitivity, and runs the fairness audit on the held-out set at that
operating point: demographic parity, equal opportunity (with bootstrap CI and a stratified-permutation
p-value, BH corrected), and disparate impact, all versus the NH White reference.

Run: ./.venv/Scripts/python.exe scripts/phase4_boosting_fairness.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from equibirth.fairness import metrics as fm
from equibirth.models import boosting
from equibirth.models import evaluate as ev
from equibirth.utils.config import load_config
from equibirth.utils.seeds import set_seeds

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
DATA = ROOT / "data" / "processed" / "modeling_2019_2024.parquet"
TABLE = ROOT / "reports" / "phase4_boosting_fairness.md"
SEED = CFG.get("project.random_seed")
N_TRIALS = 25
TARGET_SENSITIVITY = 0.60
NON_FEATURES = {"preterm", "split", "mother_race_ethnicity", "meduc", "pay", "birth_year"}


def _threshold_for_sensitivity(y, p, target):
    """Largest threshold achieving at least ``target`` sensitivity (a screening operating point)."""
    order = np.argsort(-p)
    y_sorted = y[order]
    total_pos = y.sum()
    cum_tp = np.cumsum(y_sorted)
    need = target * total_pos
    k = int(np.searchsorted(cum_tp, need))
    k = min(k, len(p) - 1)
    return float(np.sort(p)[::-1][k])


def main() -> None:
    set_seeds(SEED)
    df = pl.read_parquet(DATA)
    feats = [c for c in df.columns if c not in NON_FEATURES]
    X = df.select(feats).to_numpy().astype(float)
    y = df["preterm"].fill_null(-1).to_numpy().astype(int)
    split = df["split"].to_numpy()
    valid = y >= 0
    tr = (split == "dev_train") & valid
    val = (split == "dev_val") & valid
    cal = (split == "dev_test") & valid
    ho = (split == "held_out_final") & valid

    results = {}
    for name in ["xgboost", "lightgbm"]:
        print(f"tuning {name} ({N_TRIALS} trials)...", flush=True)
        params = boosting.tune(name, X, y, tr, val, n_trials=N_TRIALS,
                               timeout=CFG.get("optuna_runtime.timeout_seconds"), seed=SEED)
        est = boosting.fit_calibrated(name, X, y, tr, cal, params, seed=SEED)
        p_ho = est.predict_proba(X[ho])[:, 1]
        p_cal = est.predict_proba(X[cal])[:, 1]
        sel = ev.auc_pr(y[cal], p_cal)   # selection metric on dev_test, not held-out
        results[name] = {"p_ho": p_ho, "p_val": est.predict_proba(X[val])[:, 1], "sel": sel,
                         "params": params}
        print(f"  {name}: dev_test AUC-PR={sel:.3f}  held-out AUC-PR={ev.auc_pr(y[ho], p_ho):.3f} "
              f"AUC-ROC={ev.auc_roc(y[ho], p_ho):.3f} ECE={ev.ece(y[ho], p_ho):.4f}", flush=True)

    best = max(results, key=lambda k: results[k]["sel"])
    p_ho = results[best]["p_ho"]
    yho = y[ho]
    thr = _threshold_for_sensitivity(y[val], results[best]["p_val"], TARGET_SENSITIVITY)
    sens, spec = ev.sensitivity_specificity(yho, p_ho, thr)
    print(f"\nbest by dev_test AUC-PR: {best}. Screening threshold {thr:.3f} "
          f"(target sens {TARGET_SENSITIVITY}); held-out sens={sens:.3f} spec={spec:.3f}")

    race = df["mother_race_ethnicity"].to_numpy()[ho]
    rows = fm.fairness_table(yho, p_ho, race, ref_group=CFG.get("fairness.reference_group"),
                             threshold=thr, suppress_floor=CFG.get("evaluation.cell_suppression_floor"),
                             n_boot=400, n_perm=600, seed=SEED)

    lines = ["# Phase 4: boosting + fairness audit (held-out)", "",
             f"Best booster (selected on dev_test AUC-PR): **{best}**. Held-out AUC-PR "
             f"{ev.auc_pr(yho, p_ho):.3f}, AUC-ROC {ev.auc_roc(yho, p_ho):.3f}, ECE {ev.ece(yho, p_ho):.4f}.",
             f"Operating point: screening threshold {thr:.3f} (target sensitivity {TARGET_SENSITIVITY}); "
             f"held-out sensitivity {sens:.3f}, specificity {spec:.3f}.", "",
             f"Fairness vs {CFG.get('fairness.reference_group')} (equal-opportunity = TPR gap; "
             "negative means the model misses more real preterm cases for that group):", "",
             "| group | n | pos | demographic parity diff | equal-opp diff [95% CI] | disparate impact | perm p | BH p |",
             "|---|---|---|---|---|---|---|---|"]
    print("\nfairness audit:")
    for r in rows:
        if r.note == "suppressed":
            lines.append(f"| {r.group} | {r.n:,} | {r.positives} | - | suppressed | - | - | - |")
            print(f"  {r.group:<15} suppressed (small cell)")
            continue
        ci = f"[{r.eo_ci[0]:+.3f}, {r.eo_ci[1]:+.3f}]"
        sig = "*" if (r.eo_pvalue_bh == r.eo_pvalue_bh and r.eo_pvalue_bh < 0.05) else ""
        lines.append(f"| {r.group} | {r.n:,} | {r.positives} | {r.demographic_parity_diff:+.3f} | "
                     f"{r.equal_opportunity_diff:+.3f} {ci} | {r.disparate_impact_ratio:.3f} | "
                     f"{r.eo_pvalue:.3f} | {r.eo_pvalue_bh:.3f}{sig} |")
        print(f"  {r.group:<15} EO diff={r.equal_opportunity_diff:+.3f} {ci} "
              f"DI={r.disparate_impact_ratio:.3f} BHp={r.eo_pvalue_bh:.3f}{sig}")

    lines += ["", "* BH-adjusted p < 0.05. Equal opportunity is the primary fairness metric; "
              "calibration-by-group (Phase 3) shows risk scores are trustworthy across groups. "
              "Race is a marker of exposure to racism, not a biological cause."]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nresults -> {TABLE}")


if __name__ == "__main__":
    main()
