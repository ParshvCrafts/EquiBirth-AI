# Model Card: EquiBirth AI preterm-birth risk model

## Model details
Gradient-boosted decision trees (XGBoost) with balanced class weights and isotonic recalibration. Trained on U.S. natality public-use records (2019-2024), singleton births, using only pre-delivery features. This is a research and educational artifact, NOT a clinical decision tool.

## Intended use
Population-level equity diagnosis and methodology demonstration: quantifying how modestly preterm birth can be predicted from birth-certificate data, and auditing performance and calibration across race/ethnicity and SES proxies.

## Out-of-scope uses
Individual clinical risk scoring; rationing, denying, or prioritizing care; any use that treats race as a biological cause. Race is a marker of exposure to racism and structural barriers, not a biological variable.

## Quantitative performance (held-out)
AUC-PR 0.180, AUC-ROC 0.656, ECE 0.0009. Discrimination is modest and in line with the published 0.62-0.70 ceiling for administrative data. Calibration is strong (ECE about 0.001) overall and within each large race group, so the risk scores are trustworthy even though discrimination is limited.

## Top global predictors (mean |SHAP|)
priorlive, medical_risk_count, bmi, mager, rf_ppterm, married, mother_race_ethnicity_NH Black, pay_1, race_education_NH White_edu6, mother_race_ethnicity_NH White.

## Race-stratified predictors (top features by group)
- NH White: priorlive, medical_risk_count, bmi, mager, rf_ppterm, married, race_education_NH White_edu6, pay_1.
- NH Black: mother_race_ethnicity_NH Black, priorlive, medical_risk_count, mager, rf_ppterm, married, bmi, wic.
- Hispanic: priorlive, medical_risk_count, mager, bmi, rf_ppterm, married, wic, mother_race_ethnicity_NH Black.

## Fairness and mitigation
Equal opportunity (true-positive-rate parity) is satisfied or exceeded for higher-risk groups at a single screening threshold; the cost is disparate impact (higher-risk groups are flagged more often). Post-processing equal-opportunity thresholds change the disparate impact as follows (before vs after):
- NH White: disparate impact 1.00 -> 1.00 (group threshold 0.073).
- NH Black: disparate impact 2.69 -> 1.11 (group threshold 0.109).
- Hispanic: disparate impact 1.28 -> 1.15 (group threshold 0.074).
- NH AIAN: disparate impact 1.96 -> 1.20 (group threshold 0.097).
- NH Asian: disparate impact 1.01 -> 1.19 (group threshold 0.067).
- NH NHOPI: disparate impact 1.72 -> 1.05 (group threshold 0.097).
- NH Multiracial: disparate impact 1.37 -> 1.08 (group threshold 0.085).

Group-specific thresholds equalize opportunity but constitute disparate treatment (different decision rules by race), which is in legal and ethical tension with disparate-impact goals. We present the tradeoff and do not assert one mitigation is correct.

## Decomposition of the Black-White gap
Raw singleton preterm-rate gap (Black minus White): 5.1 percentage points. After g-computation adjustment for measured covariates (age, education, payment source, WIC, BMI, prior history): 2.9 points remain. About 43% of the gap is statistically associated with measured covariates. CAVEAT: those covariates are themselves products of structural racism, so the explained share is inflated and the unexplained residual is a LOWER bound on structural contributions. This is association, not proof of mechanism.

## Limitations
- Target leakage: a model using post-delivery variables reaches AUC about 0.91 but is meaningless; this model excludes them by construction.
- Modest individual predictability: not suitable for individual clinical decisions.
- Data are representative spread samples of the public-use files, not the full microdata; rates and disparities reproduce published figures.
- Distribution shift: 2020-2021 are COVID-era; expect degradation out of period and re-validate before any reuse.

