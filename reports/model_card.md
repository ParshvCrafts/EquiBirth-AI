# Model Card: EquiBirth AI preterm-birth risk model

## Model details
Gradient-boosted decision trees (XGBoost) with balanced class weights and isotonic recalibration. Trained on U.S. natality public-use records (2019-2024), singleton births, using only pre-delivery features. This is a research and educational artifact, NOT a clinical decision tool.

## Intended use
Population-level equity diagnosis and methodology demonstration: quantifying how modestly preterm birth can be predicted from birth-certificate data, and auditing performance and calibration across race/ethnicity and SES proxies.

## Out-of-scope uses
Individual clinical risk scoring; rationing, denying, or prioritizing care; any use that treats race as a biological cause. Race is a marker of exposure to racism and structural barriers, not a biological variable.

## Quantitative performance (held-out, XGBoost calibrated)
AUC-PR 0.180, AUC-ROC 0.656. Discrimination is modest and consistent with the published ceiling for birth-certificate prediction (AUC about 0.62-0.70; see Mercer et al. 1996, and the review in Goldenberg et al., Lancet 2008; recent administrative-data studies report similar values).

## Calibration (reported honestly, not oversold)
Uniform-bin ECE 0.0009; quantile-bin ECE 0.0011; MCE 0.063 (min 30 rows/bin). The model does not systematically over- or under-predict in the dense low-risk region, but its risk scores have a narrow spread: about 85% of predictions fall within plus or minus 5 percentage points of the 8.9% base rate. So the low ECE means the scores are well-calibrated in aggregate, NOT that the model provides reliable individual risk stratification. Calibration holds across large race groups (Phase 3).

## Top global predictors (mean |SHAP|)
priorlive, medical_risk_count, bmi, mager, rf_ppterm, married, mother_race_ethnicity_NH Black, pay_1, race_education_NH White_edu6, mother_race_ethnicity_NH White.
Partial dependence plots for the top features are in reports/figures/phase7 (associational, not causal).

## Race-stratified predictors (top features by group)
- NH White: priorlive, medical_risk_count, bmi, mager, rf_ppterm, married, race_education_NH White_edu6, pay_1.
- NH Black: mother_race_ethnicity_NH Black, priorlive, medical_risk_count, mager, rf_ppterm, married, bmi, wic.
- Hispanic: priorlive, medical_risk_count, mager, bmi, rf_ppterm, married, wic, mother_race_ethnicity_NH Black.

## Fairness and mitigation
Equal opportunity (true-positive-rate parity) is satisfied or exceeded for higher-risk groups AT A SINGLE LOW SCREENING THRESHOLD; this is a threshold effect (higher-prevalence groups cross a low threshold more readily) and reverses at higher thresholds, so it is not evidence of equity on its own. The cost is disparate impact (higher-risk groups flagged more often). Post-processing equal-opportunity thresholds change disparate impact as follows (thresholds derived on dev_test, evaluated on held-out):
- NH White: disparate impact 1.00 -> 1.00 (group threshold 0.073).
- NH Black: disparate impact 2.69 -> 1.11 (group threshold 0.109).
- Hispanic: disparate impact 1.28 -> 1.15 (group threshold 0.074).
- NH AIAN: disparate impact 1.96 -> 1.20 (group threshold 0.097).
- NH Asian: disparate impact 1.01 -> 1.11 (group threshold 0.070).
- NH NHOPI: disparate impact 1.72 -> 1.05 (group threshold 0.097).
- NH Multiracial: disparate impact 1.37 -> 0.97 (group threshold 0.087).

Group-specific thresholds equalize opportunity but constitute disparate treatment (different decision rules by race), in legal and ethical tension with disparate-impact goals. We present the tradeoff and do not assert one mitigation is correct.

## Decomposition of the Black-White gap (g-computation)
Raw singleton preterm-rate gap (Black minus White): 5.1 percentage points. PRIMARY decomposition, adjusting only for demographic and SES/access covariates (age, education, payment source, WIC, BMI, marital status, tobacco) and EXCLUDING clinical history: 3.4 points remain, so about 33% is associated with measured SES/demographic factors and about 67% is unexplained. A SENSITIVITY that also adjusts for clinical history (prior preterm, the medical-risk composite) raises the explained share to about 44%, but those variables are mediators or colliders of the race-to-preterm path, so that figure over-adjusts and should not be read causally. CAVEAT: the adjusting covariates are themselves products of structural racism, so even the primary explained share is an overstatement and the unexplained residual is a LOWER bound on the structural contribution. This is association, not proof of mechanism. Policy reading: targeting only the measured SES/access factors would close at most a third to a half of the gap; the majority points to structural drivers not captured on the birth certificate.

## Supporting evidence (Phase 8 exploration, FINDINGS F12-F16)
- Intersectional confirmation of the decomposition: the Black-White singleton preterm gap is flat to widening across all eight education levels (+3.7 pp at under-8th-grade to +4.8 pp at a doctorate). College-educated NH Black mothers (10.66%) exceed HS-or-less NH White mothers (9.30%). Since SES would shrink the gap within education strata and does not, this is independent support that the unexplained residual is structural.
- Ceiling probe (layered logistic, held-out AUC-ROC): race-only 0.551, +demographics 0.576, +SES proxies 0.590, +clinical history 0.634. Race alone carries almost no individual predictive signal; recorded clinical history carries the most, and even all of it lands at the administrative-data ceiling.
- Unsupervised structure: KMeans clusters span a 4x range in preterm rate but are organized by clinical and behavioral profiles (prior preterm, BMI, medical-risk count); every high-risk cluster is NH-White-plurality, and weak separation (silhouette ~0.25) shows risk is a continuum, not crisp subpopulations.
- COVID-era: no meaningful national shift in the singleton preterm rate (every large race group within +/-0.1 pp pre-COVID to COVID), unlike some localized hospital studies, a reminder that scale and selection matter.
- Model field: CatBoost, a random forest, and a stacked logistic ensemble all cluster at the modest ceiling; gradient-boosted trees lead and the ensemble adds little, so deep learning is deferred as an expected non-winner.

## Limitations
- Target leakage: a model using post-delivery variables reaches AUC about 0.91 but is meaningless; this model excludes them by construction.
- Modest individual predictability and narrow risk spread: not suitable for individual clinical decisions.
- Decomposition is associational and sensitive to the covariate set (explained share ranges roughly 30-40% across specifications); reported as a range, not a point claim.
- Data are representative spread samples of the public-use files, not the full microdata; rates and disparities reproduce published figures.
- Distribution shift: 2020-2021 are COVID-era; expect degradation out of period and re-validate before any reuse.

