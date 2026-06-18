# FINDINGS.md

Live record of what the data actually reveals, and the evolving research-question list.
Updated at the end of every phase. Nothing here is a finding until code on real data
produced it. Statistics carried from `plan.md` are scaffolding, not findings.

---

## Research questions (live; EDA may add, prune, or flag)

1. How well can preterm birth be predicted from birth-record features, and what is the realistic ceiling? (status: open)
2. Which features are strongest predictors, and do they differ across racial/ethnic groups? (status: open)
3. Do models perform equitably across race and SES proxies (education, payment source, WIC) on equal opportunity, calibration, disparate impact? (status: open)
4. How much of the racial gap is associated with measured SES/access vs unexplained after adjustment? (status: open)
5. What actionable, policy-relevant levers does the analysis point to (stated with causal humility)? (status: open)
6. Is individual-level prediction from administrative birth records even adequate for clinical use, or do these data support population-level equity diagnosis only? (status: open, added from literature)

Note: "income" is never used; birth certificates have no income field. Use "SES proxy" (D15).

## Pre-registered comparison family (fix BEFORE first data touch; FR9.1)

This list freezes the confirmatory vs exploratory split for the Benjamini-Hochberg family. Add any
later comparison only with a "post-hoc (date)" label.

- CONFIRMATORY (primary): equal-opportunity difference, NH Black vs NH White, best model, on held_out_final.
- Planned exploratory (BH-corrected): demographic parity difference and disparate-impact ratio per
  race/ethnicity group vs NH White; calibration-by-group (ECE) per race/ethnicity group; the same
  metrics stratified by education level and by payment source; race-stratified top-feature comparison.
- Hypothesized directions (to be filled at registration, before EDA): __TODO before Phase 2 modeling__.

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

## Open questions raised during work

(none yet)
