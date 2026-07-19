"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Phase 3: baseline models with calibration-first, stratified evaluation.

Trains logistic regression (calibration reference), decision tree, and random forest on dev_train,
isotonic-recalibrates on dev_val, and evaluates on the untouched held_out_final partition. Reports
AUC-PR (primary), AUC-ROC, Brier, ECE, MCE with bootstrap CIs, plus race-stratified metrics with
tiered suppression and reliability curves overall and by race. Writes a markdown results table.

Run: ./.venv/Scripts/python.exe scripts/phase3_baselines.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from equibirth.models import baselines
from equibirth.models import evaluate as ev
from equibirth.utils.config import load_config
from equibirth.utils.seeds import set_seeds
from equibirth.viz import eda

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
DATA = ROOT / "data" / "processed" / "modeling_2019_2024.parquet"
FIG = ROOT / "reports" / "figures" / "phase3"
TABLE = ROOT / "reports" / "phase3_baseline_metrics.md"
SEED = CFG.get("project.random_seed")
N_BOOT = CFG.get("evaluation.bootstrap_iters")     # 2000 per SPEC FR8.1
NON_FEATURES = {"preterm", "split", "mother_race_ethnicity", "meduc", "pay", "birth_year"}


def main() -> None:
    set_seeds(SEED)
    df = pl.read_parquet(DATA)
    feats = [c for c in df.columns if c not in NON_FEATURES]
    X = df.select(feats).to_numpy().astype(float)
    y = df["preterm"].fill_null(-1).to_numpy().astype(int)
    split = df["split"].to_numpy()
    valid = y >= 0

    tr = (split == "dev_train") & valid
    cal = (split == "dev_test") & valid     # calibrate on dev_test (dev_val is reserved for tuning)
    ho = (split == "held_out_final") & valid
    cal_preds = baselines.fit_predict(X, y, tr, cal, ho, calibrate=True, seed=SEED)
    raw_preds = baselines.fit_predict(X, y, tr, cal, ho, calibrate=False, seed=SEED)

    yho = y[ho]
    base = yho.mean()
    race_ho = df["mother_race_ethnicity"].to_numpy()[ho]
    print(f"held-out n={ho.sum():,} prevalence={base:.4f}\n")

    lines = ["# Phase 3 baseline metrics (held-out)", "",
             f"Held-out n={int(ho.sum()):,}, prevalence={base:.4f}. "
             f"Bootstrap CIs: {N_BOOT} stratified resamples. Primary metric AUC-PR. "
             "Calibration trained on dev_test; raw vs calibrated ECE shown to quantify the "
             "recalibration effect. MCE uses a 30-row minimum bin. Quantile-bin ECE (equal mass per "
             "bin) is the stricter calibration summary.", "",
             "| model | AUC-PR [95% CI] | AUC-ROC | Brier | ECE raw | ECE cal | ECE quantile | MCE |",
             "|---|---|---|---|---|---|---|---|"]
    for name in cal_preds:
        p, praw = cal_preds[name], raw_preds[name]
        pr, pr_lo, pr_hi = ev.bootstrap_ci(ev.auc_pr, yho, p, n=N_BOOT, seed=SEED)
        roc, b = ev.auc_roc(yho, p), ev.brier(yho, p)
        e_raw, e_cal = ev.ece(yho, praw), ev.ece(yho, p)
        e_q, m = ev.ece_quantile(yho, p), ev.mce(yho, p)
        print(f"{name:<20} AUC-PR={pr:.3f} [{pr_lo:.3f},{pr_hi:.3f}]  AUC-ROC={roc:.3f}  "
              f"ECE raw={e_raw:.4f}->cal={e_cal:.4f}  ECEq={e_q:.4f}  MCE={m:.3f}")
        lines.append(f"| {name} | {pr:.3f} [{pr_lo:.3f}, {pr_hi:.3f}] | {roc:.3f} | "
                     f"{b:.4f} | {e_raw:.4f} | {e_cal:.4f} | {e_q:.4f} | {m:.3f} |")

    near = ev.fraction_near_base_rate(cal_preds["random_forest"], base)
    lines += ["", f"Risk-spread diagnostic: {near*100:.0f}% of random-forest predictions fall within "
              f"+/-5pp of the {base*100:.1f}% base rate, so low ECE reflects aggregate calibration, "
              "not individual risk stratification.", ""]
    preds = cal_preds

    # logistic regression is the calibration reference for the stratified + reliability views
    ref = "logistic_regression"
    pref = preds[ref]
    lines += ["", f"## Race-stratified ({ref}, held-out)", "",
              "| group | n | positives | rate | AUC-ROC | AUC-PR | ECE | status |",
              "|---|---|---|---|---|---|---|---|"]
    print(f"\nrace-stratified ({ref}):")
    for r in ev.stratified_report(yho, pref, race_ho,
                                  suppress_floor=CFG.get("evaluation.cell_suppression_floor"),
                                  full_ci_floor=CFG.get("evaluation.full_ci_floor")):
        if r.status == "suppressed":
            print(f"  {r.group:<15} n={r.n:>7,} pos={r.positives:>5}  suppressed")
            lines.append(f"| {r.group} | {r.n:,} | {r.positives} | {r.rate:.3f} | - | - | - | suppressed |")
        else:
            print(f"  {r.group:<15} n={r.n:>7,} pos={r.positives:>5} rate={r.rate:.3f} "
                  f"AUC-ROC={r.auc_roc:.3f} ECE={r.ece:.4f} [{r.status}]")
            lines.append(f"| {r.group} | {r.n:,} | {r.positives} | {r.rate:.3f} | "
                         f"{r.auc_roc:.3f} | {r.auc_pr:.3f} | {r.ece:.4f} | {r.status} |")

    # reliability curves: overall (all models) and by race (reference model)
    eda.plot_reliability(
        {n: ev.calibration_curve(yho, p) for n, p in preds.items()},
        FIG / "reliability_overall.png", title="Calibration: baseline models (held-out)")
    by_race = {}
    for g in CFG.get("data.race_ethnicity_harmonized_categories"):
        m = race_ho == g
        if m.sum() > 1000 and len(np.unique(yho[m])) > 1:
            by_race[g] = ev.calibration_curve(yho[m], pref[m])
    eda.plot_reliability(by_race, FIG / "reliability_by_race.png",
                         title=f"Calibration by race/ethnicity ({ref}, held-out)")

    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nresults table -> {TABLE}\nreliability plots -> {FIG}")


if __name__ == "__main__":
    main()
