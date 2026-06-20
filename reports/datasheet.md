# Datasheet: U.S. Natality modeling dataset (EquiBirth AI)

## Motivation
Built to study preterm-birth prediction and racial equity from U.S. birth-certificate data, for an AI4ALL responsible-AI portfolio project. No personally identifying information is used; the source files are de-identified public vital statistics.

## Composition
Rows are individual singleton live births, 2019-2024, from the CDC/NCHS Natality public-use files (via the NBER mirror). Features are pre-delivery maternal demographic, behavioral, medical-history, and payment variables. The target is preterm birth (obstetric estimate of gestation < 37 weeks). Post-delivery and reverse-causal variables are excluded from modeling.

## Collection process
Downloaded programmatically as representative spread samples (chunks at evenly spaced byte offsets across each full-year file) with SHA-256 and row-count integrity checks recorded in a manifest. Per-year column layouts are confirmed and logged before use.

## Preprocessing
Per-variable 'unknown/not stated' codes converted to null (no global sentinel). Race and education harmonized to consistent categories. Deterministic stratified splits saved to disk. No SMOTE: class weights and threshold selection are used instead, to protect calibration.

## Uses and distribution
Research and education only. Not a clinical tool. Public-use natality files contain no geographic identifiers, so any state-level analysis uses CDC WONDER aggregates, never a row-level join.

## Maintenance
Re-check the NBER mirror for new years before reuse; re-run the confirmation gate and acceptance tests on any new data.

