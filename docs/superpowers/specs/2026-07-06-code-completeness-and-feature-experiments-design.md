# Code Completeness + Feature Reasoning + Dual-Track Experiments — Design Spec

**Date:** 2026-07-06
**Branch:** phase-0-1-bootstrap-ingest
**Author:** Parshv Patel
**Status:** Approved (user said "Continue" after design presentation)

---

## 1. Motivation

Two gaps remain in the six canonical full-data notebooks after the 2026-07-06 publication-grade pass:

1. **Not all code is present.** The notebooks import ~900 lines of tested logic from `src/equibirth/`
   (`features/build.py`, `features/leakage.py`, `ingest/schema.py`, `models/{evaluate,baselines,boosting}.py`,
   `features/splits.py`, `features/full_dataset.py`) and inline the rest in per-notebook SETUP blocks. A reader
   cannot see the logic that actually produces the results. The user wants all utility/referenced code in ONE
   place, with the same what/how/why depth and analysis as the notebooks.

2. **Feature reasoning is partial, and there is no empirical feature exploration.** `week2_01` explains encoding,
   the medical-risk composite, and the timing taxonomy, but never systematically walks every feature's in/out
   decision with evidence, and there is no contribution / correlation / mutual-information / PCA / clustering
   exploration, nor a dual-track (leakage-vs-clean) accuracy comparison. The user wants publication-grade
   exploration and experimentation that justifies the feature choices.

## 2. Scope (decided with user)

Three deliverables:

- **D1 — Reference notebook** `notebooks/week1_00_project_code_reference.ipynb`: an annotated, standalone
  reference that surfaces AND explains every referenced function in one place. The six notebooks keep importing
  from `src/` (so the test suite still guards them) and gain a one-line cross-link to this reference. Chosen form:
  "Annotated reference" (NOT notebook-imports-notebook), so reproducibility and test coverage are preserved.

- **D2 — Enhance `week2_01`**: add a "Why these features, one by one" decision-table section narrating the
  selection thought process, cross-linking to D1 (for code) and D3 (for empirical evidence).

- **D3 — Experiments notebook** `notebooks/week2_02_feature_experiments.ipynb`: the empirical lab that JUSTIFIES
  week-2's feature choices — dual-track leakage-vs-clean model comparison, per-feature contribution, correlation
  and mutual-information ranking, PCA, clustering. Real calibrated model SELECTION stays week-3+ (PLANNED); this
  notebook is framed as the leakage demonstration and feature exploration, so the weekly PLANNED framing holds.

**Out of scope:** notebooks 00-10 (sample-era, superseded), the dashboards, and the weeks-5+ `src` modules
(`explain/shap_analysis`, `fairness/mitigation`, `fairness/decomposition`) — the reference notebook covers ONLY
the weeks-1-4 code so it does not reveal planned phases.

## 3. Compute strategy — genuinely full 24.9M rows (user's explicit choice)

The population is 24,941,021 singletons × 83 raw columns; the machine has 18 GB RAM. A dense 24.9M×~100 float32
feature matrix is ~10 GB, and a naive fit copies it (LightGBM binning, RandomForest per-worker) → OOM. This is
the exact failure `week2` already hit. Full-data is therefore achieved with STREAMING / HISTOGRAM variants, not
subsampling. Verified available in the venv: `lightgbm 4.6.0` (`lgb.Sequence` out-of-core Dataset), `IncrementalPCA`,
`MiniBatchKMeans`, `mutual_info_classif`, `scipy`.

- **Dual-track supervised models → LightGBM** via `lgb.Sequence` out-of-core Dataset construction (bins each
  feature to ~1 byte internally, ~2.5 GB, not ~10 GB). NOT RandomForest (dense, per-worker copies → OOM).
  Clean track = `build_modeling_frame` features. Leakage track = clean features PLUS the barred post-delivery
  columns (`schema.LEAKAGE_DETECTOR_VARS`), to make the "leakage looks amazing and is worthless" lesson
  quantitative end to end. Both on a fixed held-out partition via `features.splits.assign_splits` so no row is
  scored that the model trained on.
- **PCA → `IncrementalPCA`** with `partial_fit` over Polars batches (never materializes the dense matrix).
- **Clustering → `MiniBatchKMeans`** (streaming `partial_fit`).
- **Correlation / univariate AUC / group rates → Polars aggregations** on full data (cheap). Univariate AUC via
  the Mann-Whitney rank-sum identity (AUC = (U / (n_pos * n_neg))), fully vectorized, exact on full data.
- **Mutual information → `mutual_info_classif`** on a stratified working subsample (MI estimation is O(n log n)
  per feature with a kNN density estimate; running it on 24.9M rows is not tractable and the estimate is stable
  by ~1M rows). The notebook DISCLOSES this explicitly: MI is the one statistic estimated on a large stratified
  subsample, everything else (rates, correlations, univariate AUC, PCA, clustering, both models) is full-data.

Discipline throughout (from `full-data-run-mechanics` memory): `float32`; `del` + `gc.collect()` between heavy
sections; `POLARS_MAX_THREADS` / `OMP_NUM_THREADS` / `OMP_NUM_THREADS` caps; generator-first; executed
FOREGROUND (background python children get killed). The memory-safe streaming choice is itself a teachable moment
documented in the notebook (why dense variants can't scale here and incremental ones can).

## 4. Architecture — generator-first, matches the existing project pattern

Following the established pattern (heavy compute → tracked JSON in `reports/`; a `*_build_notebook.py` generator
compiles the notebook via `nbformat`; edit generator → regenerate → execute → error/em-dash scan):

- `scripts/week1_build_reference.py` — compiles D1. Pure/light: it uses `inspect.getsource(...)` on the installed
  `equibirth` modules to embed the tested source verbatim as read-only display, plus markdown what/how/why and
  small LIVE worked examples (each runs on a small slice, e.g. 200K rows, so execution is fast and memory-safe).
- `scripts/week2_experiments.py` — the HEAVY full-data compute for D3. Foreground. Writes
  `reports/week2_experiments.json` (TRACKED) and `reports/week2_experiments.md` (TRACKED summary). Contains:
  dual-track held-out AUC-PR/AUC-ROC (clean vs leakage), per-feature univariate AUC and gain importance
  (clean model), Pearson correlation with target (full data), MI ranking (subsample, disclosed), IncrementalPCA
  explained-variance ratios + top loadings, MiniBatchKMeans cluster profiles (size, preterm rate, race mix, mean
  of key features per cluster).
- `scripts/week2_build_experiments_notebook.py` — compiles D3 from the JSON, live-recomputing the CHEAP
  descriptive stats (rates, correlations, univariate AUC) and displaying the heavy results from JSON with exact
  values printed for every chart.
- `scripts/week2_build_notebook.py` — MODIFIED for D2 (new decision-table section + cross-links).
- The five other canonical generators — MODIFIED only to add a one-line cross-link to D1 at the top.

## 5. Reference notebook (D1) — content

Title: "Project Code Reference: the tested foundation the weekly notebooks build on". Sorts first as `week1_00`.
Framed as: "The weekly notebooks import this logic from `src/equibirth/` so the test suite guards it against
drift; this notebook shows and explains every piece in one place." Sections, each with what/how/why markdown +
`inspect.getsource` display + a small live example:

1. **How to read this notebook** — the import-not-reimplement principle; that shown code is the LIVE installed
   source (via `inspect.getsource`), so it cannot drift from what the tests cover; that this is weeks-1-4 code.
2. **The schema and leakage classification** (`ingest/schema.py`) — `COLUMN_MAP`, `LEAKAGE_DETECTOR_VARS`,
   `STRUCTURAL_EXCLUSION_VARS`, `IATROGENIC_ENTANGLED_VARS`, `TIMING_CONDITIONAL_VARS`,
   `MEDICAL_RISK_COMPOSITE_COMPONENTS`, `SENTINEL_MAP`, `AGE_BRACKET_BREAKS`, the helper functions. Why the
   classification lives in code as sets of column names (enumerable, testable) not prose.
3. **The leakage-safe feature builder** (`features/build.py`) — `build_modeling_frame` and helpers; the component
   map and FR6.2 guard. Live example: build on a 200K slice, show shape/columns/components.
4. **The leakage guards** (`features/leakage.py`) — `excluded_vars_detector_auc`, `univariate_auc`,
   `assert_no_excluded_leakage`, `assert_no_component_is_excluded`. Live example: run the detector and one
   univariate AUC on a slice.
5. **Deterministic splits** (`features/splits.py`) — `assign_splits`, `stratified_subsample`, the dev/held-out
   naming rationale (D18). Live example: assign splits on a slice, print partition sizes and per-partition rate.
6. **Full-population assembly** (`features/full_dataset.py`) — `load_full_frame`, `outcome_audit`,
   `assemble_modeling`; the outcome-audit vs modeling-sample separation (FR5/FR8.1).
7. **Calibration-first evaluation** (`models/evaluate.py`) — every metric fn with why-this-metric notes;
   `stratified_report` tiered suppression. Live example: compute AUC-PR/ROC/ECE on toy arrays.
8. **Baseline models** (`models/baselines.py`) — the three pipelines, class-weights-not-SMOTE, isotonic on a
   separate fold. NOTE: display source only; do NOT run heavy fits here.
9. **Gradient boosting** (`models/boosting.py`) — booster construction, `scale_pos_weight`, Optuna `tune`,
   `fit_calibrated`. Display source only.
10. **The inlined notebook helpers** — `load_years`, `risk_ratio_ci` (with derivation), `rate_by`, `style`,
    the Okabe-Ito `PALETTE`, `RACE_ORDER`, house-style `rcParams`. These live in SETUP blocks across the weekly
    notebooks; documented here in one place.
11. **How it all fits + the test map** — a diagram-in-prose of the call graph and which test file covers each
    module, so a skeptic can verify the chain.

## 6. week2_01 enhancement (D2) — content

Insert a new section "Why these features, one by one" (after the existing "matrix" section, before "guards"):

- A decision table rendered from a LIVE-built list (feature → raw source(s) → IN/OUT → one-line reasoning),
  covering every feature `build_modeling_frame` emits and the notable exclusions (`combgest`, `dbwt`, `previs`,
  `rf_gdiab`/`rf_ghype`/`rf_ehype`, `dplural`). Built by introspecting `components` + `schema` so it cannot drift.
- Narrative of the non-obvious calls: why age is ALSO bracketed (U-shape) not just linear; why the target is
  `oegest_comb` but `combgest` (LMP gestation) is barred as target-encoding; why gestational diabetes is
  excluded from the medical-risk composite despite being a clinical risk factor (mid-pregnancy dx, iatrogenic
  reverse-causal, D26); why race×education is kept as an interaction.
- Cross-links: "the code that builds these is in [the code reference](week1_00_project_code_reference.ipynb);
  the empirical contribution/PCA/clustering evidence is in
  [the feature experiments](week2_02_feature_experiments.ipynb)."

## 7. Experiments notebook (D3) — content

Title: "Feature Experiments: what the pre-delivery signals can and cannot do". Self-contained (own load + a
`df.sample()` early). Framed as the leakage demonstration and feature exploration that justifies week-2 choices;
real model selection is week-3+ (PLANNED). Sections:

1. **Setup + self-contained load + sample** — own imports, `load_years`, palette; `mdf.sample(5, seed=RNG)`.
2. **The dual-track experiment** — clean vs leakage-included LightGBM on the fixed held-out partition; report
   AUC-PR and AUC-ROC for both, the gap, and the interpretation (the leakage track looks near-perfect and is
   worthless). Print exact numbers; a barh comparing the two tracks with values annotated. Note that the clean
   number is a forward-looking floor, not the project's final model result (that is week-3+).
3. **Per-feature contribution** — univariate AUC ranking (full data, rank-sum) and LightGBM gain importance from
   the clean track. A ranked barh; exact values printed. Interpretation: how weak the strongest signal is.
4. **Correlation + mutual information** — Pearson correlation with the target (full data) and MI ranking
   (subsample, DISCLOSED). Compare the two rankings; note where linear correlation misses a nonlinear signal MI
   catches. Print the top rows of both.
5. **PCA** — IncrementalPCA explained-variance ratios (scree), cumulative variance to reach 80/90%, and the top
   loadings of PC1-PC3. Interpretation: the pre-delivery features are largely NOT redundant (weak signals don't
   collapse into a few components), which is itself informative.
6. **Clustering** — MiniBatchKMeans on standardized features; per-cluster preterm rate, size, race mix, and mean
   of a few key features. Interpretation: whether natural risk subpopulations exist and how they map to the
   disparity. Strictly associational; race-as-exposure caveat.
7. **What this means for modeling (PLANNED)** — a forward-looking synthesis: the honest ceiling looks modest, the
   features are non-redundant, leakage is the real danger, and the coming weeks will do the calibrated model
   selection and fairness audit. No week-3+ result stated as done.

Every chart prints its exact values (compute-in-code, never read from an image). No em dashes. Associational
language only. Race is a marker of exposure to racism, not a biological cause. Prominent "not a clinical tool".

## 8. Reproducibility, testing, honesty (invariants — same as prior pass)

- Generator-first: never hand-edit a compiled notebook; edit the generator, regenerate, execute, scan.
- `scripts/week2_experiments.py` runs FOREGROUND and its headline numbers are reproduced live at least once and
  written to a TRACKED JSON; the notebook displays those numbers and live-recomputes the cheap ones.
- Test suite stays green (baseline 122 passed / 4 skipped). D1 shows code via `inspect.getsource`, so the shown
  code is exactly what the existing tests cover — no new drift surface.
- No em dashes anywhere. Parshv-only authorship; NO Claude attribution/co-author. Later weeks read PLANNED.
- Do NOT commit CLAUDE.md, RTK.md, `.claude/`, `docs/superpowers/`, secrets, or large/data files (all gitignored).
  New TRACKED artifacts: the two new notebooks, the three new/modified generator scripts, `reports/week2_experiments.json`,
  `reports/week2_experiments.md`, and the cross-link edits to the five other generators + their regenerated notebooks.
- Commit only clean, reviewed units on `phase-0-1-bootstrap-ingest`. Not pushed unless the user asks.

## 9. Execution

Subagent-driven-development: fresh implementer + spec-compliance reviewer + code-quality reviewer per task; a
final judge over the whole set. Least-capable-sufficient model per task.

## 10. Risks and mitigations

- **OOM on full-data model / PCA.** Mitigated by out-of-core `lgb.Sequence`, `IncrementalPCA`/`MiniBatchKMeans`
  `partial_fit`, float32, thread caps, `del`+`gc`. The heavy compute lives in a script run foreground, not in the
  nbconvert kernel; the notebook only loads the resulting JSON plus cheap live recomputes.
- **MI on full data intractable.** Mitigated by running MI on a disclosed stratified subsample; every other stat
  is full-data. The subsample and its size are stated in prose so the notebook does not overclaim.
- **Notebook reads as if later phases are done.** Mitigated by PLANNED framing in D3 section 7 and by scoping D1
  to weeks-1-4 modules only.
- **`inspect.getsource` drift.** It reads the INSTALLED module source; the package is installed editable
  (`PYTHONPATH=src`), so it reflects the working tree. Verified working for all eight modules.
