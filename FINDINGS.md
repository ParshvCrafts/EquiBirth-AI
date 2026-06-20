# FINDINGS.md

Live record of what the data actually reveals, and the evolving research-question list.
Updated at the end of every phase. Nothing here is a finding until code on real data
produced it. Statistics carried from `plan.md` are scaffolding, not findings.

---

## Research questions (live; EDA may add, prune, or flag)

1. How well can preterm birth be predicted from birth-record features, and what is the realistic ceiling? (status: answered at single-year level, F5: AUC-ROC ~0.67; multi-year confirmation pending)
2. Which features are strongest predictors, and do they differ across racial/ethnic groups? (status: open)
3. Do models perform equitably across race and SES proxies (education, payment source, WIC) on equal opportunity, calibration, disparate impact? (status: open)
4. How much of the racial gap is associated with measured SES/access vs unexplained after adjustment? (status: answered, F11: ~33% explained (SES/demographic only), ~67% unexplained lower bound; up to ~44% if over-adjusting for clinical-history mediators)
5. What actionable, policy-relevant levers does the analysis point to (stated with causal humility)? (status: partial, F11: measured SES/access closes <half the gap; majority is structural)
6. Is individual-level prediction from administrative birth records even adequate for clinical use, or do these data support population-level equity diagnosis only? (status: open, added from literature)

Note: "income" is never used; birth certificates have no income field. Use "SES proxy" (D15).

## Pre-registered comparison family (fix BEFORE first data touch; FR9.1)

This list freezes the confirmatory vs exploratory split for the Benjamini-Hochberg family. Add any
later comparison only with a "post-hoc (date)" label.

- CONFIRMATORY (primary): equal-opportunity difference, NH Black vs NH White, best model, on held_out_final.
- Planned exploratory (BH-corrected): demographic parity difference and disparate-impact ratio per
  race/ethnicity group vs NH White; calibration-by-group (ECE) per race/ethnicity group; the same
  metrics stratified by education level and by payment source; race-stratified top-feature comparison.
- Hypothesized directions (registered post-hoc 2026-06-20, AFTER the EDA in F1-F8; therefore the
  fairness results F10/F11 are treated as EXPLORATORY, not confirmatory, and are BH corrected):
  given the literature, we expected, before fitting, that disadvantaged groups (NH Black, NH AIAN)
  would show worse equal opportunity (lower TPR) than NH White at a fixed threshold. The data
  contradicted that naive expectation at the low screening threshold (TPR was higher for those
  groups, with the cost appearing as disparate impact); this reversal is itself reported as a
  finding. Because the directions were set after EDA, no result here is labeled confirmatory.

## Confirmed findings

- [2026-06-17] F1 (Phase 1, development sample, NOT nationally representative): On a 68,419-row head
  slice of the NBER 2023 natality CSV, the racial ordering of preterm rates reproduces the published
  pattern. Rates (obstetric estimate < 37 wks): NH Black 16.5%, NH AIAN 16.1%, NH NHOPI 13.2%, NH
  Multiracial 12.2%, NH White 11.3%, NH Asian 10.9%, Hispanic 10.2%. Black/White ratio 1.46 (national
  2024 published ratio ~1.55: 14.7% vs 9.5%). Absolute rates are inflated (sample overall 12.5% vs
  national ~10.4%) because the CSV is not randomly ordered, so the head slice over-samples some
  region/group. CAVEAT: directional validation only; headline national rates require the full data or
  a random sample. This confirms (a) the target/loader are correct and (b) the Black-White disparity
  is visible in the raw data, motivating the equity analysis. Source: scripts/phase1_sample_eda.py.

- [2026-06-18] F2 (Phase 1, REPRESENTATIVE spread sample, n=293,250 with valid target): national
  preterm rate from a spread sample (10 chunks at even byte offsets across the full 2.23 GB 2024 CSV)
  is 10.65% for all births, inside the FR4.1 sanity band [9.5%, 11.5%] and close to the published 2024
  figure of 10.41%. The head slice (F1) was biased high (12.5%) because the CSV is sorted; the spread
  sample is representative. Race breakdown matches published 2024 figures closely: NH White 9.5%
  (published 9.5%, exact), Hispanic 10.1% (published 10.1%, exact), NH Black 15.4% (published 14.7%),
  NH AIAN 14.9% (published 12.5%, small n=2,395). This validates the target construction
  (oegest_comb < 37) on representative data. Source: scripts/phase1_national_eda.py.
- [2026-06-18] F3 (Phase 1, leakage demonstration): a classifier trained on the EXCLUDED post-delivery
  variables alone (birthweight, Apgar, labor interventions, etc.) reaches AUC 0.913 on the 2024 spread
  sample. This is exactly the leakage the project guards against: a "preterm predictor" built from
  variables recorded at or after delivery looks excellent but is meaningless. The FR6.1 detector fires
  correctly (0.913 >> 0.55 gate); these variables are barred from the primary feature matrix.
- [2026-06-18] F4 (Phase 1, D17 singleton-bias check): restricting to singletons lowers absolute
  preterm rates (all 10.65% -> singleton 8.98%) because multiples are almost always preterm, but it
  does NOT erase the Black-White disparity. Black/White ratio is 1.62 for all births and 1.69 for
  singletons (relative shift +4%, under the 10% flag threshold). Singleton-only analysis is therefore
  not biased away from the racial disparity the project measures.

- [2026-06-18] F5 (Phase 2, CENTRAL FINDING, 2024 spread sample, 284,246 singleton births, 106
  primary features): a model built from legitimate pre-delivery birth-certificate features predicts
  preterm birth only modestly. Logistic regression AUC-ROC 0.668 (AUC-PR 0.193); HistGradientBoosting
  AUC-ROC 0.679 (AUC-PR 0.200), at a test prevalence of 0.090. This sits squarely in the published
  0.62-0.70 ceiling for administrative/birth-certificate data (Correction 1), so the honest thesis
  holds: individual prediction from these records is modest. By contrast, a model built from the
  EXCLUDED post-delivery variables reaches AUC 0.913, quantifying the leakage trap (Correction 2): the
  gap between the leaky and clean models (0.91 vs 0.67) is the teaching result. RQ1 is now answered at
  the single-year level (ceiling ~0.67); multi-year confirmation pending. Source: scripts/phase2_ceiling_check.py.

- [2026-06-18] F6 (Phase 2, MULTI-YEAR, 2019-2024, 1,986,314 singleton births, 106 features, metrics
  on a 794,040-row untouched held-out partition): the modest performance ceiling holds across all six
  years. Logistic regression AUC-ROC 0.670 (AUC-PR 0.198); HistGradientBoosting AUC-ROC 0.684 (AUC-PR
  0.207) at prevalence 0.089. This confirms F5 at scale and answers RQ1: individual prediction from
  birth-certificate features is modest (about 0.67-0.68), squarely in the published administrative-data
  range. Per-year national rates were all inside the FR4.1 band (2019 10.6%, 2020 10.5%, 2021 10.7%,
  2022 10.8%, 2023 10.9%, 2024 10.7%). The deterministic stratified splits give matched prevalence
  across partitions (0.0892 in every split). Source: scripts/phase2_build_dataset.py.

- [2026-06-18] F7 (review correction to F5/F6, supersedes the AUC figures there): after an independent
  data/stats review, three reverse-causally entangled pregnancy-complication flags (eclampsia,
  gestational hypertension, gestational diabetes) were removed from the primary model (D26). The honest
  leakage-free multi-year ceiling is therefore lower: HistGBM held-out AUC-ROC 0.654 (AUC-PR 0.183),
  Logistic 0.634 (AUC-PR 0.172), on 794,036 held-out singleton births at prevalence 0.089. Including
  those complication flags raises HistGBM to 0.684, so they contribute about 3 AUC points; that gain is
  not claimed in the conservative model because the conditions often cause preterm via induction. Both
  figures sit within or just below the published 0.62-0.70 administrative-data ceiling, so RQ1's answer
  (modest predictability) is unchanged and now more conservative.
- [2026-06-18] F8 (near-duplicate audit, D28): 12.2% of held-out rows share an identical feature
  fingerprint with a training row (no birth identifier exists in the public file; collisions are
  expected with 103 mostly-categorical features). This does NOT inflate the metric: held-out AUC is
  0.6528 on all rows vs 0.6529 on rows with no train-identical fingerprint (delta -0.0001). Identical
  coarse features map to either outcome, so the model cannot memorize individuals. Disclosed as a
  known property of administrative microdata.

- [2026-06-19] F9 (Phase 3 baselines, calibrated, 794,036 held-out singleton births, prevalence
  0.089): logistic regression (the calibration reference), decision tree, and random forest, each with
  balanced class weights and isotonic recalibration on dev_val. Random forest is best (AUC-PR 0.175,
  95% CI [0.173, 0.177]; AUC-ROC 0.651); logistic 0.167 / 0.633; decision tree 0.158 / 0.623. The
  CALIBRATION (stated honestly after the judge pass; calibration now trained on dev_test, not dev_val):
  after isotonic recalibration every model has a low uniform-bin ECE (~0.001) AND a low quantile-bin
  ECE (~0.001-0.002); MCE is ~0.06 once a 30-row minimum-bin guard removes sparse-bin noise (the
  earlier ~0.20 was a binning artifact). IMPORTANT QUALIFICATION: about 85% of predictions fall within
  plus or minus 5 percentage points of the ~9% base rate, so the low ECE means the scores are
  well-calibrated IN AGGREGATE, NOT that the model provides reliable individual risk stratification.
  Calibration holds across large race groups (ECE below 0.003). Discrimination is modestly lower for
  Hispanic and NH Asian (AUC-ROC ~0.60) than NH White (~0.63); measured with tiered suppression and
  treated as a hypothesis until the equal-opportunity, permutation, and BH-corrected analysis in Phase
  4/7. The calibration-first design is validated only in the aggregate-calibration sense, not as a
  substitute for discriminative power.
  Source: scripts/phase3_baselines.py; reports/phase3_baseline_metrics.md.

- [2026-06-19] F10 (Phase 4, boosting + first formal fairness audit, held-out 794K): XGBoost (Optuna,
  25 trials) is the best model so far at held-out AUC-PR 0.182, AUC-ROC 0.657, ECE 0.001; LightGBM is
  essentially tied (0.180 / 0.656). Gradient-boosted trees edge out the random forest (0.651) and the
  linear baseline, consistent with Correction 4 (trees lead on tabular data; deep learning not yet
  tested). The improvement over baselines is small, reinforcing the modest-ceiling thesis.
  FAIRNESS (XGBoost, screening threshold 0.086 set on dev_val for ~60% sensitivity; held-out sens 0.61,
  spec 0.61; equal opportunity = TPR gap vs NH White, BH-corrected): the result is nuanced and the
  opposite of the naive worry. Equal-opportunity differences are POSITIVE for most groups (NH Black
  +0.420, NH AIAN +0.266, NH NHOPI +0.226, NH Multiracial +0.088, Hispanic +0.039), with NH Asian
  slightly negative (-0.044); all BH p = 0.002. That is, at a single threshold the model has HIGHER
  sensitivity for higher-baseline-risk groups, not lower, so it does not miss more real preterm cases
  for Black mothers. The cost shows up as DISPARATE IMPACT: positive-prediction ratios are large (NH
  Black 2.86, NH AIAN 2.07, NH NHOPI 1.79), i.e. Black mothers are flagged about 2.9 times as often as
  White mothers. The honest reading: this reflects genuinely higher preterm prevalence (12.9% vs 7.8%),
  so a single threshold trades higher detection in high-risk groups against over-flagging them. Whether
  that is desirable is a value judgment, examined with threshold optimization and the disparate-treatment
  vs disparate-impact tradeoff in Phase 7. This is one model at one operating point; not a final claim.
  Source: scripts/phase4_boosting_fairness.py; reports/phase4_boosting_fairness.md.

- [2026-06-19; CORRECTED 2026-06-20 after the judge pass] F11 (Phase 7, HEADLINE POLICY FINDING,
  answers RQ4 and RQ5): g-computation decomposition of the Black-White singleton preterm gap (held-out
  partition). Raw gap (NH Black minus NH White) = 5.1 percentage points. PRIMARY decomposition adjusts
  only for demographic and SES/access covariates (age, education, payment source, WIC, BMI, marital
  status, tobacco) and EXCLUDES clinical-history mediators: 3.4 points remain, so about 33% of the gap
  is associated with measured SES/demographic factors and about 67% is unexplained. (The earlier 43%
  figure was the optimistic endpoint because it adjusted for clinical-history mediators such as prior
  preterm birth and the medical-risk composite; a sensitivity that adds them gives 44% explained but
  over-adjusts and must not be read causally. The honest explained share is a range of roughly 33-44%
  depending on specification, with 33% the defensible primary.) CRITICAL CAVEAT: the adjusting
  covariates (education, payment, WIC) are themselves products of structural racism, so even the 33%
  explained share is an overstatement and the 67% unexplained residual is a LOWER bound on the
  structural contribution. Association, not proof of mechanism. Policy reading: targeting only the
  measured SES/access factors would close at most a third to a half of the gap; the majority points to
  structural drivers not captured on the birth certificate.
  MITIGATION (RQ3 follow-up): post-processing equal-opportunity thresholds reduce disparate impact
  substantially (NH Black positive-flag ratio 2.69 -> 1.11, NH AIAN 1.96 -> 1.20, NH NHOPI 1.72 ->
  1.05) by using higher thresholds for higher-risk groups. This equalizes opportunity but is disparate
  TREATMENT (race-specific decision rules), in tension with disparate-impact law; presented as a
  tradeoff, not a recommendation.
  SHAP: global top predictors are prior live births, the medical-risk composite, BMI, maternal age,
  prior preterm birth, and marital status, all legitimate pre-delivery features; no leakage feature
  dominates, supporting the integrity of the primary model. Source: scripts/phase7_responsible_ai.py;
  reports/model_card.md; reports/datasheet.md.

## Open questions raised during work

- [2026-06-18] PRELIMINARY (not yet a finding; figures from the conservative leakage-free model, F7):
  HistGBM held-out AUC-ROC differs by group: NH White 0.653, NH Black 0.644, Hispanic 0.622, NH Asian
  0.614, NH AIAN 0.654, NH NHOPI 0.657 (wide CI), NH Multiracial 0.648. The
  model appears to discriminate somewhat WORSE for Hispanic and Asian mothers. This is raw AUC-ROC only,
  with no confidence intervals, no equal-opportunity or calibration analysis, and no multiple-comparison
  control. Treat strictly as a hypothesis for the Phase 4/7 fairness audit (FR8.1, FR9), which will add
  bootstrap CIs, stratified permutation tests, BH correction, and calibration-by-group before any claim.

- Full multi-year (2019-2024) microdata ingestion is pending: each year is ~2.2 GB and the link
  throttles to ~0.8 MB/s, so a full pull times out. The ingestion pipeline is year-agnostic and tested;
  the representative spread-sample method validates 2024. Decide whether to (a) babysit full downloads
  for modeling-grade data or (b) use larger spread samples per year. Logged for Phase 2 planning.
