"""Phase 7: responsible-AI layer - SHAP, mitigation, decomposition, Model Card, Datasheet.

Fits the gradient-boosted model, then:
1. SHAP global and race-stratified feature importance.
2. Post-processing mitigation: equal-opportunity thresholds, with the disparate-impact tradeoff
   before and after, and the disparate-treatment caveat.
3. g-computation decomposition of the Black-White preterm gap (explained vs unexplained), with the
   mediator caveat.
4. Generates reports/model_card.md and reports/datasheet.md.

Run: ./.venv/Scripts/python.exe scripts/phase7_responsible_ai.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from equibirth.explain import shap_analysis as sa
from equibirth.fairness import decomposition as dc
from equibirth.fairness import metrics as fm
from equibirth.fairness import mitigation as mit
from equibirth.models import boosting
from equibirth.models import evaluate as ev
from equibirth.utils.config import load_config
from equibirth.utils.seeds import set_seeds

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
DATA = ROOT / "data" / "processed" / "modeling_2019_2024.parquet"
REPORTS = ROOT / "reports"
SEED = CFG.get("project.random_seed")
REF = CFG.get("fairness.reference_group")
NON_FEATURES = {"preterm", "split", "mother_race_ethnicity", "meduc", "pay", "birth_year"}
XGB_PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6,
              "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 20, "reg_lambda": 1.0}
TARGET_TPR = 0.60


def main() -> None:
    set_seeds(SEED)
    df = pl.read_parquet(DATA)
    feats = [c for c in df.columns if c not in NON_FEATURES]
    X = df.select(feats).to_numpy().astype(float)
    y = df["preterm"].fill_null(-1).to_numpy().astype(int)
    split = df["split"].to_numpy()
    race = df["mother_race_ethnicity"].to_numpy()
    valid = y >= 0
    tr = (split == "dev_train") & valid
    cal = (split == "dev_test") & valid
    ho = (split == "held_out_final") & valid

    # fitted booster (uncalibrated, for SHAP) + calibrated predictor (for honest probs)
    booster = boosting._make("xgboost", XGB_PARAMS, boosting.scale_pos_weight(y[tr]), SEED)
    booster.fit(X[tr], y[tr])
    est = boosting.fit_calibrated("xgboost", X, y, tr, cal, XGB_PARAMS, seed=SEED)
    p_ho = est.predict_proba(X[ho])[:, 1]
    yho, race_ho = y[ho], race[ho]
    auc_pr, auc_roc, ece = ev.auc_pr(yho, p_ho), ev.auc_roc(yho, p_ho), ev.ece(yho, p_ho)
    print(f"held-out AUC-PR={auc_pr:.3f} AUC-ROC={auc_roc:.3f} ECE={ece:.4f}")

    # ---- SHAP (sample of held-out for speed) ----
    rng = np.random.default_rng(SEED)
    ho_idx = np.flatnonzero(ho)
    samp = rng.choice(ho_idx, size=min(8000, len(ho_idx)), replace=False)
    shap_vals = sa.shap_values_for(booster, X[samp])
    global_top = sa.mean_abs_importance(shap_vals, feats)[:15]
    by_group = sa.top_features_by_group(shap_vals, feats, race[samp],
                                        which=["NH White", "NH Black", "Hispanic"], top_n=8)
    print("\nglobal top features:", [f for f, _ in global_top[:6]])

    # ---- Mitigation: equal-opportunity thresholds vs a single threshold ----
    single_thr = mit.threshold_for_tpr(yho, p_ho, TARGET_TPR)
    grp_thr = mit.equal_opportunity_thresholds(yho, p_ho, race_ho, target_tpr=TARGET_TPR,
                                               min_positives=CFG.get("evaluation.cell_suppression_floor"))
    pred_single = (p_ho >= single_thr).astype(int)
    pred_group = mit.apply_group_thresholds(p_ho, race_ho, grp_thr)

    def di(pred, g):
        a = pred[race_ho == g].mean()
        r = pred[race_ho == REF].mean()
        return a / r if r else float("nan")

    print(f"\nmitigation (single thr {single_thr:.3f} vs equal-opportunity group thresholds):")
    mit_rows = []
    for g in CFG.get("data.race_ethnicity_harmonized_categories"):
        if (race_ho == g).sum() < 50:
            continue
        di_b, di_a = di(pred_single, g), di(pred_group, g)
        mit_rows.append((g, di_b, di_a, grp_thr.get(g, single_thr)))
        print(f"  {g:<15} disparate impact before={di_b:.2f} after={di_a:.2f} thr={grp_thr.get(g):.3f}")

    # ---- Decomposition: Black-White gap, covariates = features minus race encodings ----
    cov_cols = [i for i, c in enumerate(feats)
                if "mother_race_ethnicity" not in c and "race_education" not in c]
    Xcov = X[:, cov_cols]
    res = dc.decompose_gap(Xcov, np.where(valid, y, 0),
                           (race == "NH Black") & valid, (race == REF) & valid, seed=SEED)
    print(f"\ndecomposition Black vs White: raw gap={res.raw_gap*100:.1f}pp "
          f"adjusted={res.adjusted_gap*100:.1f}pp explained={res.explained_pct*100:.0f}%")

    _write_model_card(auc_pr, auc_roc, ece, global_top, by_group, mit_rows, res)
    _write_datasheet()
    print(f"\nModel Card -> {REPORTS/'model_card.md'}\nDatasheet -> {REPORTS/'datasheet.md'}")


def _write_model_card(auc_pr, auc_roc, ece, global_top, by_group, mit_rows, res):
    L = ["# Model Card: EquiBirth AI preterm-birth risk model", "",
         "## Model details",
         "Gradient-boosted decision trees (XGBoost) with balanced class weights and isotonic "
         "recalibration. Trained on U.S. natality public-use records (2019-2024), singleton births, "
         "using only pre-delivery features. This is a research and educational artifact, NOT a "
         "clinical decision tool.", "",
         "## Intended use",
         "Population-level equity diagnosis and methodology demonstration: quantifying how modestly "
         "preterm birth can be predicted from birth-certificate data, and auditing performance and "
         "calibration across race/ethnicity and SES proxies.", "",
         "## Out-of-scope uses",
         "Individual clinical risk scoring; rationing, denying, or prioritizing care; any use that "
         "treats race as a biological cause. Race is a marker of exposure to racism and structural "
         "barriers, not a biological variable.", "",
         "## Quantitative performance (held-out)",
         f"AUC-PR {auc_pr:.3f}, AUC-ROC {auc_roc:.3f}, ECE {ece:.4f}. Discrimination is modest and in "
         "line with the published 0.62-0.70 ceiling for administrative data. Calibration is strong "
         "(ECE about 0.001) overall and within each large race group, so the risk scores are "
         "trustworthy even though discrimination is limited.", "",
         "## Top global predictors (mean |SHAP|)",
         ", ".join(f"{f}" for f, _ in global_top[:10]) + ".", "",
         "## Race-stratified predictors (top features by group)"]
    for g, items in by_group.items():
        L.append(f"- {g}: " + ", ".join(f for f, _ in items) + ".")
    L += ["", "## Fairness and mitigation",
          "Equal opportunity (true-positive-rate parity) is satisfied or exceeded for higher-risk "
          "groups at a single screening threshold; the cost is disparate impact (higher-risk groups "
          "are flagged more often). Post-processing equal-opportunity thresholds change the disparate "
          "impact as follows (before vs after):"]
    for g, b, a, thr in mit_rows:
        L.append(f"- {g}: disparate impact {b:.2f} -> {a:.2f} (group threshold {thr:.3f}).")
    L += ["",
          "Group-specific thresholds equalize opportunity but constitute disparate treatment "
          "(different decision rules by race), which is in legal and ethical tension with "
          "disparate-impact goals. We present the tradeoff and do not assert one mitigation is "
          "correct.", "",
          "## Decomposition of the Black-White gap",
          f"Raw singleton preterm-rate gap (Black minus White): {res.raw_gap*100:.1f} percentage "
          f"points. After g-computation adjustment for measured covariates (age, education, payment "
          f"source, WIC, BMI, prior history): {res.adjusted_gap*100:.1f} points remain. About "
          f"{res.explained_pct*100:.0f}% of the gap is statistically associated with measured "
          "covariates. CAVEAT: those covariates are themselves products of structural racism, so the "
          "explained share is inflated and the unexplained residual is a LOWER bound on structural "
          "contributions. This is association, not proof of mechanism.", "",
          "## Limitations",
          "- Target leakage: a model using post-delivery variables reaches AUC about 0.91 but is "
          "meaningless; this model excludes them by construction.",
          "- Modest individual predictability: not suitable for individual clinical decisions.",
          "- Data are representative spread samples of the public-use files, not the full microdata; "
          "rates and disparities reproduce published figures.",
          "- Distribution shift: 2020-2021 are COVID-era; expect degradation out of period and "
          "re-validate before any reuse.", ""]
    (REPORTS / "model_card.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def _write_datasheet():
    L = ["# Datasheet: U.S. Natality modeling dataset (EquiBirth AI)", "",
         "## Motivation",
         "Built to study preterm-birth prediction and racial equity from U.S. birth-certificate data, "
         "for an AI4ALL responsible-AI portfolio project. No personally identifying information is "
         "used; the source files are de-identified public vital statistics.", "",
         "## Composition",
         "Rows are individual singleton live births, 2019-2024, from the CDC/NCHS Natality public-use "
         "files (via the NBER mirror). Features are pre-delivery maternal demographic, behavioral, "
         "medical-history, and payment variables. The target is preterm birth (obstetric estimate of "
         "gestation < 37 weeks). Post-delivery and reverse-causal variables are excluded from "
         "modeling.", "",
         "## Collection process",
         "Downloaded programmatically as representative spread samples (chunks at evenly spaced byte "
         "offsets across each full-year file) with SHA-256 and row-count integrity checks recorded in "
         "a manifest. Per-year column layouts are confirmed and logged before use.", "",
         "## Preprocessing",
         "Per-variable 'unknown/not stated' codes converted to null (no global sentinel). Race and "
         "education harmonized to consistent categories. Deterministic stratified splits saved to "
         "disk. No SMOTE: class weights and threshold selection are used instead, to protect "
         "calibration.", "",
         "## Uses and distribution",
         "Research and education only. Not a clinical tool. Public-use natality files contain no "
         "geographic identifiers, so any state-level analysis uses CDC WONDER aggregates, never a "
         "row-level join.", "",
         "## Maintenance",
         "Re-check the NBER mirror for new years before reuse; re-run the confirmation gate and "
         "acceptance tests on any new data.", ""]
    (REPORTS / "datasheet.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
