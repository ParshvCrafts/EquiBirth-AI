# DECISION_LOG.md

Append-only record of decisions, each with evidence and date. The five methodological
corrections from `plan.md` Section 3 are seeded here as OPEN decisions to be confirmed or
overturned against the real data. No status should move to CONFIRMED or OVERTURNED without
code or a fetched primary source as evidence.

Format: `[YYYY-MM-DD] <id> <STATUS>: <decision>. Evidence: <what>.`

---

## Seeded corrections (OPEN until verified against real data)

- [2026-06-17] D1 OPEN: Realistic AUC ceiling for birth-certificate-only models is ~0.62 to 0.70 (not "clinically useful high accuracy"). Higher published AUCs use EHR/biomarkers. Action: set expectations; treat AUC 0.90+ as a leakage alarm. Evidence to gather: recompute on real data; refetch MDPI review, MARS, Frontiers CatBoost study.
- [2026-06-17] D2 OPEN: Prenatal-care features (visit count, APNCU/Kotelchuck) are outcome-entangled (visits capped by gestation; APNCU uses gestational age as input; U-shaped). Action: build leakage taxonomy; primary model excludes them; leaky model is a demo only. Evidence to gather: confirm variable definitions in User Guide; reproduce U-shape in EDA.
- [2026-06-17] D3 OPEN: Do not use SMOTE by default. ~10% event rate is mild imbalance; SMOTE harms calibration without improving AUC (van den Goorbergh 2022). Action: class weights + threshold tuning; SMOTE only as recalibrated ablation. Config default set to `class_weights`.
- [2026-06-17] D4 OPEN: Gradient-boosted trees expected to beat deep learning on this tabular data (Grinsztajn 2022). Action: DL is an honest benchmark, not assumed winner; optionally try TabPFN-2.5 on a size-appropriate subsample. Report whichever wins.
- [2026-06-17] D5 PARTIALLY OVERTURNED (FR1.1 evidence): The geographic-identifier half STANDS (no state/county in public-use microdata; "by state" only via CDC WONDER aggregates; no row-merge with County Health Rankings). The format half is OVERTURNED: NBER DOES serve analysis-ready per-year CSV at https://data.nber.org/nvss/natality/csv/{year}/natality{year}us.csv (HTTP 200, text/csv, 237 columns, lowercase standardized headers, confirmed for 2023 and 2024). No fixed-width parser is needed; use the CSV (integrity-checked via SHA-256 + row count). Raw fixed-width zip (~229MB) and Stata .dta (~905MB) also exist as fallbacks. Target variable confirmed: oegest_comb (obstetric estimate); LMP-based combgest excluded. All leakage vars confirmed by real name (ld_ster, ld_antb, dbwt, apgar5/10, attend, bfacil, dplural, previs, precare). Evidence: curl HEAD + 200KB header sample, 2026-06-17.

## Data year range

- [2026-06-17] D6 CONFIRMED: Use natality public-use microdata years 2019 through 2024. 2024 is the latest available (NBER page "Last Updated September 2025", note "September 2025: 2024 Data added"; "Births: Final Data for 2024" released 2026-06-09). 2025 is EXCLUDED with justification: no public-use microdata file exists yet for 2025; only provisional 2025 data exists as aggregates via CDC WONDER (VSRR No. 43, "Births: Provisional Data for 2025"). Row-level 2025 microdata cannot be obtained, so it cannot enter the model. Re-check NBER for a 2025 file before final submission; if released, add it after a layout-harmonization check. Evidence: https://www.nber.org/research/data/vital-statistics-natality-birth-data ; https://www.cdc.gov/nchs/data/vsrr/vsrr043.pdf
- [2026-06-17] D6a OPEN: Final lower bound (2019) is provisional. Confirm 2019-2024 layout consistency via the User Guides before pooling; if harmonization is costly, a shorter consistent window (e.g. 2022-2024) is acceptable, documented. The earlier-vs-recent tradeoff is recency and COVID-era effects (2020-2021 births may be atypical; flag and possibly analyze separately).

## Spec review cycle 1 (applied 2026-06-17)

- [2026-06-17] D7 DONE: Hard-coded leakage exclusion list added to SPEC Section 6 (DBWT/birthweight, Apgar, ICU, AB_*, CA_*, labor interventions LD_STER/LD_ANTB/LD_INDL/LD_AUGM/LD_CHOR/LD_PROM, DMETH_REC, ATTEND, BFACIL, DPLURAL, COMBGEST). LD_STER flagged single highest-risk leak. FR6 adds an automated leakage detector (classifier on excluded vars; fail if AUC>0.55). Source: critic BLOCKER-1/3.
- [2026-06-17] D8 DONE: Global na_sentinels removed from config; replaced with per-variable sentinel map built from User Guide (9 visits, parity 9, plurality 5 must survive). Source: both reviewers HIGH.
- [2026-06-17] D9 DONE: gestational_age_var pinned per year (obstetric estimate, not LMP COMBGEST) via config gestational_age_var_by_year; added target sanity tests (rate 9.5-11.5%, range 20-45, <1% null).
- [2026-06-17] D10 DONE: Leakage AUC alarm lowered from 0.90 to 0.75 for birth-certificate-only models (published ceiling ~0.70-0.77). Source: critic HIGH-4.
- [2026-06-17] D11 DONE: Eclampsia + pregnancy-associated hypertension reclassified outcome-entangled/timing-conditional; gestational diabetes excluded for extreme/very preterm models.
- [2026-06-17] D12 DONE: Statistical rigor added: bootstrap on held-out validation (2000 iters), subgroup positive floor 1000 for perf metrics, cell suppression n<50, Benjamini-Hochberg for multiple comparisons, permutation tests + CIs on disparity metrics, ECE/MCE calibration on raw probabilities.
- [2026-06-17] D13 DONE: COVID-era (2020-2021) flagged; birth_year added to stratification and as feature; temporal sensitivity analysis required.
- [2026-06-17] D14 DONE: Phase 1 acceptance criteria defined (SPEC Section 8). Format-confirmation gate (FR1.1) blocks parser. Polars primary engine, per-year parse, 8GB RSS budget. manifest.json data versioning. CDC WONDER acquired manually (ToS). Decomposition: linear Oaxaca-Blinder excluded; Fairlie/g-computation only, with mediator caveat.
- [2026-06-17] D15 OPEN: "Income" stratification flagged: birth certificates have no direct income. Likely relabel to "SES proxy" (education + payment source + WIC). Decide in Cycle 2.

## Spec review cycle 2 (applied 2026-06-17)

- [2026-06-17] D15 RESOLVED: "income" relabeled "SES proxy" (education + payment source + WIC) everywhere. Birth certificates have no income field. Updated SPEC, config, FINDINGS.
- [2026-06-17] D16 DONE: Decomposition uses Fairlie nonlinear (primary) / g-computation (secondary); linear Oaxaca-Blinder excluded (invalid for logistic outcome). Working DAG in SPEC FR10.1. SES covariates are mediators; included in predictive model for prediction not causation.
- [2026-06-17] D17 DONE: Singleton-only bias check is a Phase 1 deliverable: race-stratified preterm rates before/after the filter; flag in FINDINGS if Black-White gap shifts >10% relative (multiples skew higher-SES/White via ART).
- [2026-06-17] D18 DONE: Split naming collision fixed (tuning leakage risk). dev_internal_val (Optuna) vs held_out_final (remainder, final metrics). Bootstrap CIs on held_out_final only.
- [2026-06-17] D19 DONE: Two distinct leakage gates named: excluded_vars_leakage_gate=0.55 (build fail) vs full_model_auc_alarm=0.75 (SHAP audit). Plus univariate_leakage_gate=0.60 for timing-conditional features.
- [2026-06-17] D20 DONE: DPLURAL moved from "encodes target" to structural_exclusion_vars (NOT in the FR6 detector; its gestation link is biology, would cause false-positive CI fail). Two lists: leakage_detector_vars vs structural_exclusion_vars.
- [2026-06-17] D21 DONE: Composite-feature leakage bypass closed. Every engineered feature declares `components`; FR6.2 asserts no component is excluded. Medical-risk composite enumerated explicitly (diabetes + hypertension + prior preterm + prior C-section); RF_GDIAB removed from composite for all preterm models. Exact column names added (UPREVIS, DOREVIS, PRECARE/first-trimester recode, IP_GON/IP_SYPH/NO_INFEC).
- [2026-06-17] D22 DONE: Subgroup suppression tiered (<50 suppress, 50-999 cautious point estimate, >=1000 full CI) so AIAN/NHOPI are not silenced. Outcome equity audit (full population) separated from model-performance audit. Permutation null stratified within y=1/y=0 classes (Ojala & Garriga 2010). BH family pre-registered in FINDINGS before first data touch.
- [2026-06-17] D23 DONE: Thesis made falsifiable (anti-confirmation-bias). residual_honesty_floor=0.10; report honestly if unexplained residual < 10% of raw gap or disparity not significant after adjustment. SES-as-racism-product framed as theoretical commitment, not result.
- [2026-06-17] D24 DONE: Phase 1 criteria tiered (A must-complete / B wired-stubbed / human-review) to avoid the circular dependency (coverage floor cannot precede the parser). Deliverable contracts + named tests added (SPEC 8.1, 8.2). Optuna timeout 3600s, n_trials_ci 5.

## Phase 1 data acquisition

- [2026-06-18] D25 DONE: Full-year CSV is 2.23 GB and the NBER link throttles to ~0.8 MB/s, so a single
  download times out (curl exit 28). For representative national statistics without a 50-minute pull,
  use a "spread sample": concatenate N chunks downloaded at evenly spaced byte offsets across the full
  file (the CSV is sorted, so a head slice is biased; a spread sample is representative). Validated: a
  10-chunk, 293K-row spread sample reproduces the published 2024 national rate (10.65% vs 10.41%) and
  matches per-race published figures (White 9.5% and Hispanic 10.1% exact). Full multi-year download
  deferred to Phase 2 modeling; the ingestion pipeline is year-agnostic and tested. See FINDINGS F2-F4.

## Phase 0 engineering decisions

- [2026-06-17] E1 DONE: Project uses an isolated `.venv` (Python 3.11.9) for reproducibility, not the global interpreter. Phase 0 installs only pytest + pyyaml; heavier deps deferred per phase.
- [2026-06-17] E2 DONE: Single `config.yaml` is the only source of runtime settings, read via `equibirth.utils.config.load_config`. No hardcoded paths/seeds/params elsewhere.
- [2026-06-17] E3 DONE: `.gitignore` excludes sensitive/private files (CLAUDE.md, RTK.md, .claude/, docs/), all data dirs, and model artifacts (operator requirement: no sensitive pushes, no Claude attribution).
