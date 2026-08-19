# Design: Publication-Grade Enhancement of the 6 Canonical EquiBirth Notebooks

Date: 2026-07-05
Author: Parshv Patel
Branch: phase-0-1-bootstrap-ingest
Status: design, pending user approval

---

## 0. One-paragraph summary

Turn the 6 canonical full-data notebooks (`week1_01`, `week1_02`, `week1_03`,
`week2_01`, `week3_01`, `week4_01`) into self-contained, publication-grade data-science
storytelling that a non-specialist can follow end to end, and that later phases can build on
without re-deriving context. Work is additive: enhance the generator scripts, regenerate,
re-execute, error-scan, then route each notebook through the full fresh-context review cycle.
Every number stays computed live on the complete 2018-2024 data. No sample-era number (F1-F16,
notebooks 00-10) enters anything. Later phases stay written as PLANNED so teammates do not see
that they are already done. A comprehensive FUTURE WORK note (Section 9) captures everything the
later notebooks should implement, including the neural-network decision, while I still hold full
project context.

---

## 1. Scope

**In scope (this pass):** the 6 notebooks listed above, edited via their generator scripts
(`scripts/week1_build_notebooks.py`, `scripts/week2_build_notebook.py`,
`scripts/week3_build_notebook.py`, `scripts/week4_build_notebook.py`).

**Explicit non-goals this pass:**
- The two HTML dashboards (`reports/week1_dashboard.html`, `reports/week2to4_dashboard.html`):
  their exact chart values will be compute-verified as a validation step, but they are not
  restructured now.
- Notebooks 00-10 and `FINDINGS` F1-F16 and the old `scripts/phase*.py`: treated as SUPERSEDED,
  untouched, never cited. Flagging them stale is deferred; ask the user first.
- No new modeling. No monthly COVID curve (the data cannot support it, Section 4.6). No new heavy
  training runs unless a headline number fails validation and must be recomputed.

**Depth (user decision):** heavy publication-grade expansion, roughly 1.5-2x current content per
notebook, with substantial NEW analyses that fit each week's honest scope.

---

## 2. Inherited hard constraints (non-negotiable; verified against the codebase)

1. **Data track:** ONLY the complete 2018-2024 full-data track. Canonical files:
   - `data/interim/natality_exploration_2019_2024.parquet` (17 pre-delivery fields, 24,941,021
     singleton rows) for week 1.
   - `data/interim/natality{2018..2024}_clean.parquet` (83-col full raw schema, has `preterm` +
     `mother_race_ethnicity`) for week 2's leakage work.
   - `data/processed/modeling_full_2018_2024.parquet` (108 cols: 103 leakage-safe features +
     `preterm` + `split` + meta `birth_year`/`mother_race_ethnicity`/`pay`) for weeks 3-4.
   - Verified headline numbers to reproduce (recompute live, do not paste): overall preterm 8.57%;
     per-race NH White 7.54, NH Asian 7.58, Hispanic 8.64, NH Multiracial 8.95, NH AIAN 10.68,
     NH NHOPI 10.80, NH Black 12.28 percent; NH Black-White gap 4.74 pp; leakage-detector AUC
     ~0.917 vs 0.55 gate; 103 leakage-safe features; RF held-out AUC-ROC 0.651 / AUC-PR 0.166;
     logistic 0.634; tree 0.626; calibrated ECE ~0.001; 82% of predictions within +/-5pp of the
     base rate; LightGBM/XGBoost AUC-ROC 0.657 / AUC-PR 0.174; EO diffs POSITIVE for higher-risk
     groups (NH Black +0.393), disparate impact ~2.74x, NH Asian -0.022 ns. Live max |corr| with
     the target among key numerics is 0.131 (prior preterm). Working-set prevalence 0.0857.
2. **Voice / house style:** short first-person leads, simple section titles, "we"/"I" mix, digits
   not words, plain honest modest English. Takeaway-as-title charts. Footer
   `Author: [Parshv Patel](https://www.linkedin.com/in/parshv-patel-65a90326b/)` then `Edit Logs:`.
3. **NO em dashes anywhere.** Use commas, colons, semicolons, parentheses.
4. **Ethics:** race is a social construct and a marker of exposure to racism and structural
   barriers, never a biological cause, stated wherever race is used. Prominent "not a clinical
   tool" / educational-research framing. Associational language only (associated with, consistent
   with); no causal claims.
5. **Weekly framing:** later phases read as PLANNED. Week 1 does not know week 2's results as
   "done"; each notebook ends with a plan, not a spoiler of later weeks.
6. **Repo hygiene:** no Claude attribution; never commit data/large files, `.claude/`, `plan.md`,
   `vision.md`, `docs/` (all gitignored, verified). Commit clean reviewed units on
   `phase-0-1-bootstrap-ingest`; author is Parshv Patel.
7. **Everything additive:** the 120-passed / 4-skipped test suite stays green; the week1_01 hand
   edits are never blind-overwritten.

---

## 3. Editing methodology and reproducibility

- **Generator-first.** All content lives in the `scripts/week*_build*.py` generators. I edit the
  generator, run it, then execute the notebook with:
  `./.venv/bin/jupyter nbconvert --execute --to notebook --inplace
  --ExecutePreprocessor.timeout=300 notebooks/<nb>.ipynb`, then run an nbformat error-scan
  (0 error outputs required) and print stream text to confirm live numbers match the verified
  full-data values.
- **week1_01 hand-edit safety.** The current uncommitted diff on `week1_01` is cosmetic only:
  (a) markdown `source` re-serialized from a single string into a JSON string-array by execution,
  and (b) kernel `display_name` set to `.venv`. No prose of Parshv's was changed. Action: set the
  generator's notebook metadata kernel `display_name` to `.venv` (matching the hand edit) so
  regeneration does not revert it, then diff the regenerated notebook against the committed one to
  prove no content is lost before committing. If any genuine hand-authored content is ever found,
  fold it into the generator or edit that notebook directly with NotebookEdit; never blind
  overwrite.
- **Self-containment fix (real gap found).** `reports/figures/` is gitignored, so wk3's
  `display(Image(...))` of `reliability_overall.png` / `reliability_by_race.png` is not
  reproducible on a clean clone. Replace those with reliability curves rendered INLINE in the
  notebook from live-computed calibration-curve values (bin mean-predicted vs observed rate), so
  the notebook is self-contained and every plotted value is printed.
- **Environment:** `PYTHONPATH=src ./.venv/bin/python` (Python 3.9.6). Heavy/long jobs run in the
  FOREGROUND with a long Bash timeout (background python children get killed here). Memory
  discipline per the full-data-run-mechanics memory if any recompute is needed.

---

## 4. Cross-cutting enhancements (applied to all 6 notebooks)

4.1 **Self-contained load + `df.sample()` early in every notebook.** Weeks 1 and 2 already do
this; weeks 3 and 4 currently read only the report JSON and never touch the microdata. Add a live
load of the relevant parquet plus an early `df.sample(5)` of the actual feature/label rows so each
notebook stands alone and shows its raw material.

4.2 **Compute-behind-every-chart.** For each figure, a companion cell prints the exact values that
the chart draws (bar heights, line points, bin centers). Analysis is written from those printed
numbers, not from reading rendered images. This is the token-efficient, trend-accurate method the
user asked for.

4.3 **Effect size beside every p-value.** Wherever a hypothesis test appears, report the effect
size and a confidence interval next to it (risk ratio with a Wald or log CI, Cohen's d, Cramer's V,
absolute percentage-point gap), and state plainly that at tens of millions of rows significance is
cheap and effect size is the real quantity. This is a project theme; make it explicit and
quantitative, not just narrated.

4.4 **Feature/variable context.** A compact table or inline note giving, for each field used, its
certificate provenance, meaning, valid range, sentinel codes, missingness, and pre-delivery
timing class. This is the context later notebooks must be able to rely on.

4.5 **Pedagogical spine + cross-links.** Each notebook opens by recapping the prior week's
established facts (as facts, not spoilers of future weeks) and closes with a plan. Prev/next links
already exist; keep them. A one-line "where this sits in the data-science lifecycle" marker per
notebook (Section 7 map).

4.6 **Curiosity / root-causing, honestly bounded.** Investigate outliers and unusual patterns to a
candidate cause and cite it. Concretely:
- COVID (2020-2021): the cleaned files have NO birth-month column (verified: 83 cols, no
  `dob_mm`). So a sub-annual curve is impossible and will NOT be fabricated. The COVID section
  computes per-race annual deltas live, cites the AAP Pediatrics national-null and CDC data-brief
  rebound findings and the localized San-Francisco-hospital decrease, and sharpens the temporal
  granularity lesson (a real local effect can vanish in a national annual aggregate). This matches
  finding F13 without over-claiming.
- Small-group volatility (NH NHOPI, NH AIAN): quantify with cell sizes and the misclassification
  caveat; do not read their year-to-year wiggles as signal.
- Sentinels/outliers: count them, decide drop (sentinel) vs keep (rare-but-real), and say which.

4.7 **Interactivity:** 1 to 3 marquee interactive Plotly figures per notebook on the headline
charts (disparity, dose-response, calibration reliability, fairness gaps); matplotlib for the
rest. Keeps committed notebook size reasonable.

4.8 **Data-science-lifecycle map** (Section 7) placed in wk1_01, with per-notebook one-liners
marking which stages each week covers.

---

## 5. Per-notebook enhancement detail

### 5.1 `week1_01` - Problem and acquisition
- Web-researched, live-cited background: preterm epidemiology and the ACOG/WHO 37-week definition;
  why preterm is the leading driver of neonatal death and lifelong sequelae; the NVSS provenance
  (states -> NCHS, hospital worksheet + facility record), near-census nature, 2003-revision
  adoption completed by 2016; the maternal-health equity stakes (KFF, March of Dimes, CDC).
- A short "data governance and provenance" subsection: how the data is collected, de-identified,
  IRB-exempt public-use status, coverage, and the no-geography constraint (post-2005).
- Interactive coverage-vs-published chart with the exact values printed.
- The data-science-lifecycle map (Section 7).
- Sharpen the research-question framing so the equity questions are primary and the prediction
  question is secondary and honestly bounded.

### 5.2 `week1_02` - Exploration: provenance, shape, quality
- Missingness MECHANISM analysis: compute marital-status missingness BY YEAR and note the
  reporting-area MNAR story (some jurisdictions historically collected it differently), so the
  reader sees WHY it is missing not at random, not just that it is missing.
- Per-field certificate-provenance dictionary expanded with valid ranges and sentinel codes
  (source: `schema.SENTINEL_MAP`), timing class, and why each field is or is not a fair predictor.
- Representativeness cross-check: per-race preterm rates reproduce the published NVSS ordering and
  magnitude, framed as the external validation of the ingest pipeline.
- Honest note on the absence of a birth identifier (no UID) and what that means for de-duplication.
- Group-size table (smallest first) with the misclassification caveat, quantified.

### 5.3 `week1_03` - EDA and visualization (richest expansion)
- Keep the existing arc (outcome, univariate, sentinels, bivariate, disparity, education
  falsification, COVID, correlation) and DEEPEN each:
  - Effect sizes with CIs: risk ratios with CIs for prior preterm, smoking, and the medical-risk
    dose-response; Cohen's d for the BMI difference; Cramer's V for race vs preterm. Print each
    beside its p-value with the significance-vs-effect-size lesson.
  - Age U-shape: compute preterm rate by age bracket and plot it, showing the non-linear (U-shaped)
    relationship the modeling weeks rely on.
  - A SECOND falsification alongside education: race gradient within payment source (or within age
    bracket), reinforcing that a single SES proxy does not close the gap. Computed live.
  - COVID: per-race annual deltas live + citations + the granularity caveat (no fabricated months).
  - Correlation preview: the weak-signal correlation bar chart (max ~0.13) as the honest preview of
    the modest modeling ceiling, with the values printed.
  - Interactive disparity and dose-response charts.
- End with the plan, now grounded in what the EDA established.

### 5.4 `week2_01` - Feature engineering and the leakage audit
- Live per-variable univariate-AUC table for the top leaky fields (`ld_ster`, `dbwt`, `apgar5`,
  `ab_nicu`, `previs`, etc.) showing how strong each is ALONE and why each is barred, next to the
  combined 0.917 detector AUC. This makes the leakage argument concrete field by field.
- The birthweight-vs-gestation mechanical link computed live (why `dbwt` is a near-perfect but
  useless predictor), and the prenatal-visit-count-capped-by-gestation reverse-causation point.
- Encoding rationale made explicit: ordinal (education) vs one-hot (race, payment, marital) vs
  kept-numeric, and why; sentinel-to-null and missing-value handling in the pipeline.
- Medical-risk dose-response recomputed on the full data (the composite the feature pipeline
  builds), tying back to wk1_03's exploratory version.
- Full-population equity audit (every row) with the exact per-race rates printed; the reliable
  small-group rates because it is a census.
- Keep the three tested guards narrative (detector, composite guard, univariate gate).

### 5.5 `week3_01` - Calibration-first baselines
- Add self-contained load of `modeling_full_2018_2024.parquet` + an early `df.sample()` of the
  actual feature matrix (the notebook currently only reads the JSON).
- Replace the gitignored-PNG `display(Image(...))` with reliability curves rendered inline from
  live-computed calibration-curve values (bin values printed).
- Confusion matrix / operating-point intuition and why AUC-PR is the primary metric under
  imbalance (compute both AUC-PR and AUC-ROC plus the prevalence baseline).
- Per-race discrimination framed as a hypothesis with CIs, carried to the fairness week.
- Keep and sharpen the aggregate-calibration-vs-individual-stratification honesty (the 82% near
  base-rate diagnostic).

### 5.6 `week4_01` - Gradient boosting and the first fairness audit
- Add self-contained load + early `df.sample()`.
- Confusion-matrix definitions of equal opportunity, demographic parity, and disparate impact so a
  non-specialist can read the fairness table.
- Live group base rates showing WHY disparate impact arises mechanically at a single threshold
  (higher true prevalence -> more flags), tying to wk2's 4.74 pp gap.
- Threshold-sensitivity intuition (moving the operating point moves the EO/DI tradeoff).
- BH multiple-comparison correction explained; expanded disparate-impact-vs-disparate-treatment
  ethics discussion.
- Keep the counter-intuitive positive-EO result front and center, with CIs and permutation p.

---

## 6. New-analysis catalog (the exploration/experimentation the user wants), each grounded

Every item below is computable on the existing full data with the existing tested modules, adds
genuine insight, and stays within the week's honest scope. None introduces a later-phase result.

| # | Notebook | Analysis | Why it adds value | Grounding |
|---|---|---|---|---|
| 1 | wk1_02 | Marital-status missingness by year | Exposes MNAR reporting-area mechanism | live on exploration parquet |
| 2 | wk1_03 | Risk ratios + CIs (prior preterm, smoking) | Effect size beside significance | live |
| 3 | wk1_03 | Cohen's d for BMI; Cramer's V for race | Quantifies "small effects" claim | live + scipy |
| 4 | wk1_03 | Age U-shape by bracket | Justifies bracketing over linear age | live |
| 5 | wk1_03 | Second falsification (race within payment/age) | Strengthens the structural reading | live |
| 6 | wk1_03 | Per-race COVID annual deltas + citations | Honest temporal-granularity lesson | live + web |
| 7 | wk2 | Per-variable leaky-field univariate AUC table | Makes leakage concrete field by field | `univariate_auc` |
| 8 | wk2 | Birthweight-vs-gestation mechanical link | Shows why `dbwt` leaks | live |
| 9 | wk3 | AUC-PR vs AUC-ROC + prevalence baseline | Metric-choice rationale | `evaluate` |
| 10 | wk3 | Inline reliability curves from computed bins | Self-containment + printed values | `calibration_curve` |
| 11 | wk4 | Live group base rates vs disparate impact | Mechanistic reading of DI | live |
| 12 | all | Compute-behind-chart value prints | Real trend analysis, token-light | live |

If any item turns out to need a reusable helper in `src/`, it is added TDD-first (failing test,
prove red, make green) before use. The default is inline notebook computation calling existing
tested modules, so no new `src/` logic and no new tests are expected.

---

## 7. Data-science lifecycle coverage map (weeks 1-4 vs planned)

Placed in wk1_01, referenced per notebook. Marks each stage of the DS lifecycle as covered now,
partially covered, or planned for a later week. This is the honest audit the user asked for.

**Covered in weeks 1-4:** business/problem understanding; success-metric and KPI framing (calibrated
rate metrics, equity metrics); data-governance and regulatory context (public-use, IRB-exempt);
data requirements, source ID, acquisition, ingestion (batch CSV), validation and schema checks,
data-quality assessment, cleaning, outlier handling, missing-value treatment, de-duplication note,
data versioning (splits/manifest); EDA, descriptive stats, distribution analysis, correlation
analysis, hypothesis formulation, significance testing, p-value interpretation, confidence
intervals, effect sizes; feature definition/construction/transformation/scaling/encoding,
interaction features, binning, temporal-leakage handling, data-leakage prevention,
train/val/test/held-out split, stratified splitting; supervised baselines (logistic, tree, RF) and
gradient boosting (XGBoost, LightGBM), hyperparameter search (Optuna), class-weight imbalance
handling, probability calibration (isotonic), threshold tuning; evaluation metrics (AUC-ROC,
AUC-PR, Brier, ECE/MCE), calibration curves, subgroup performance; the first fairness evaluation
(equal opportunity, demographic parity, disparate impact), bias metrics, stratified permutation
significance, BH multiple-comparison control; result interpretation, narrative, visualization,
storytelling.

**Planned for later weeks (kept as PLANNED in the notebooks; captured in Section 9):** deep-learning
benchmark and interpretability; ensemble/stacking and final model selection; full fairness
mitigation experiments and tradeoff tables; race-stratified SHAP and global/local interpretability;
the Kitagawa-Oaxaca-Blinder / Fairlie / g-computation decomposition of the gap; uncertainty
quantification beyond bootstrap; model card and datasheet; drift/robustness/sensitivity;
deployment (Streamlit demo), monitoring, feedback loops, retirement planning; CDC WONDER aggregate
state context and NHANES external sanity-check.

**Genuinely out of scope for this project (noted, not planned):** streaming ingestion, A/B tests and
RCTs (observational administrative data), row-level geographic joins (no geography in public-use
files), causal RCT-grade inference (only caveated decomposition), real-time serving at scale.

---

## 8. Neural-network decision (user asked; decided against project evidence)

**Decision: do NOT build a custom neural network, and do NOT implement any neural network in this
pass.** The deep-learning component is a PLANNED later-week benchmark (Section 9), and when it is
built it should use EXISTING, proven implementations, not a hand-rolled network.

**Evidence (from this project's own data and the plan's cited literature):**
- The signal is weak: live max |correlation| with the target among key numerics is 0.131 (prior
  preterm); prevalence 8.57%. Most variance in preterm birth lives outside the birth certificate.
- The honest ceiling is ~0.62-0.70 AUC-ROC for administrative/birth-certificate data (plan
  Correction 1, multiple cited studies). Full-data tuned XGBoost/LightGBM reach 0.657 (F19); the
  entire tree field plus ensembles cluster within 0.008 AUC (F16). There is no headroom a network
  could plausibly claim.
- Grinsztajn et al. (NeurIPS 2022, in the plan) show gradient-boosted trees remain
  state-of-the-art on tabular data and that neural nets struggle with uninformative features and
  irregular targets, which is exactly this dataset.

**Therefore, when the deep-learning week arrives (later, kept PLANNED now):**
- Use FT-Transformer via `rtdl` and/or TabNet via `pytorch-tabnet` purely as an honest benchmark,
  expected to NOT beat the boosters, with attention/feature-mask interpretability as the real
  deliverable.
- Optionally try TabPFN-2.5 on a size-appropriate stratified subsample, clearly labeled
  experimental (its sweet spot is well below our row count).
- A custom hand-rolled neural network is explicitly rejected: more untested code, higher leakage
  and calibration risk, and no expected accuracy gain. Report whichever model wins honestly; the
  expectation and the finding is that trees lead.

This decision is recorded here and in the FUTURE WORK note so the later notebooks inherit it
instead of re-litigating it.

---

## 9. FUTURE WORK note (comprehensive, captured now while context is fresh)

These are for LATER notebooks/weeks. NOT implemented now. Kept as PLANNED in the current notebooks.
This list exists so the strong foundation carries forward without re-derivation.

**Where this note persists (decided, to remove ambiguity):** `docs/` is gitignored, so a future
session cannot rely on this spec file. The durable homes are therefore both of:
1. A persistent MEMORY file under the project memory dir (survives across sessions; a future
   session recalls the roadmap and the neural-network decision instead of re-deriving them). Written
   during execution, indexed in `MEMORY.md`.
2. A forward-phrased PLANNED roadmap section in the tracked `FINDINGS.md` (teammate-safe because it
   reads as the project plan, exactly matching the weekly-deliverable framing where later phases are
   planned). The neural-network decision extends the existing deferral logged as `DECISION_LOG` D34,
   phrased as a design decision, not a completed result.

1. **Deep-learning benchmark (week 5-ish):** FT-Transformer (`rtdl`), TabNet (`pytorch-tabnet`),
   optional TabPFN-2.5 experimental; attention interpretability; honest DL-vs-GBT comparison; no
   custom NN (Section 8).
2. **Ensemble and final model selection:** out-of-fold stacked logistic meta-learner over the best
   base models; recalibrate; select the primary model on validation, report on held-out.
3. **Full fairness mitigation:** reweighting, Fairlearn reductions (ExponentiatedGradient),
   ThresholdOptimizer for equalized odds/opportunity; accuracy/fairness/calibration tradeoff tables;
   the disparate-treatment vs disparate-impact tension of race-specific thresholds discussed, not
   resolved.
4. **Explainability:** global SHAP for the best model; race-stratified SHAP beeswarms; SHAP
   dependence and PDPs stated associationally; check any "adequate care helps group X more" finding
   for leakage/reverse-causation before reporting.
5. **Decomposition of the Black-White gap:** Fairlie nonlinear (primary) or g-computation
   (secondary) with the stated DAG; report the explained share as a range with the mandatory caveat
   that SES covariates are themselves products of structural racism, so the unexplained residual is
   a lower bound.
6. **Race-stratified models:** separate models per major group (>=10K training rows) comparing top
   predictors; treat differences as hypotheses, check against the leakage taxonomy.
7. **Uncertainty and robustness:** beyond bootstrap CIs, add out-of-time validation (train
   pre-COVID, test 2020-2021), sensitivity analysis, and a drift/degradation discussion.
8. **Transparency artifacts:** Model Card (Google template) and Datasheet (Gebru et al.),
   documenting intended/out-of-scope use, stratified evaluation, the leakage caveat, the modest
   ceiling, timing-conditional-unavailable-prospectively, and re-validation schedule.
9. **Deployment and storytelling:** Streamlit educational demo with the hard guardrails (no
   race-specific thresholds exposed, no race as a modifiable what-if input, prominent
   not-a-clinical-tool disclaimer); poster; demo script.
10. **External context (aggregate only):** CDC WONDER state-level rates and racial gaps (the only
    legitimate "by state" route given no geography in the microdata); NHANES as a non-linkable
    external sanity check on disparity patterns with survey weights.
11. **Multiclass severity target (optional secondary):** extreme (<28), very (28-31),
    moderate/late (32-36), term (37+), only after the binary pipeline is solid, with
    timing-conditional features excluded from the extreme/very models.
12. **Notebooks 00-10 disposition:** decide whether to mark the superseded sample-era notebooks
    stale/archived; requires user sign-off before any change.

---

## 10. Process (non-negotiable full cycle, per notebook)

For each of the 6 notebooks, in order:
1. Plan the specific edits (this spec is the master plan).
2. Read the current generator and the data it touches.
3. Implement one notebook's enhancements in its generator.
4. Web research FIRST for any citation added (firecrawl/WebSearch), verify links resolve, before
   writing the research prose.
5. Regenerate, execute (`nbconvert --execute`, timeout 300), error-scan (0 errors), print stream
   text.
6. Self-review, then dispatch FRESH-CONTEXT subagents (reviewer != writer):
   - independent code/notebook reviewer,
   - critic / red-teamer (leakage, over-claiming, forward-leak of later-phase results, em dashes,
     causal language, voice/style, sample-era contamination),
   - data/stats validator that INDEPENDENTLY recomputes every headline number from the real data
     and confirms it matches what the notebook prints,
   - responsible-AI reviewer (race framing, not-a-clinical-tool, associational language),
   - judge for merge-readiness.
7. Fix everything raised; re-run; re-verify.
8. Confirm the full test suite is still green and nothing sensitive is staged
   (`git check-ignore` before commit).
9. Commit a clean per-notebook (or per-generator) unit on `phase-0-1-bootstrap-ingest`, authored by
   Parshv Patel, no Claude attribution.

Never report done with red tests or unverified numbers. Show real command output before any success
claim.

---

## 11. Risks and mitigations

- **Notebook size growth from Plotly.** Mitigation: cap at 1-3 interactive figures per notebook.
- **Execution time.** Weeks 3-4 read JSON + light live computation; adding a `df.sample()` and a
  few live aggregates on the modeling parquet is cheap. No retraining. If a live cell is heavy,
  bound it to a stratified subsample and say so.
- **Accidental forward-leak of later-phase results into an earlier week.** Mitigation: the critic
  subagent explicitly checks each notebook only claims its own week's scope as done.
- **Sample-era contamination.** Mitigation: data/stats validator recomputes from the full-data
  files; any number not reproducible from them is removed.
- **week1_01 hand-edit loss.** Mitigation: kernel-name folded into the generator; diff before
  commit.
- **COVID over-claiming.** Mitigation: no monthly curve (no month column); annual + citations +
  granularity caveat only.

---

## 12. Definition of done

1. All 6 notebooks regenerate from their scripts and execute with 0 error outputs.
2. Every headline number printed in a notebook is reproduced live from the full-data files and
   independently confirmed by the data/stats validator.
3. Every external claim has a working, fetched citation.
4. Each notebook is self-contained (loads its own data, shows a `df.sample()`), splits long cells
   with a short what/how/why markdown above each, and prints the values behind every chart.
5. No em dashes; race-as-social-construct framing present; not-a-clinical-tool framing present;
   associational language only; later phases read as PLANNED.
6. Voice and house style match; footer present.
7. Full test suite green (120 passed, 4 skipped or better); nothing sensitive staged; no Claude
   attribution.
8. The neural-network decision (Section 8) and FUTURE WORK note (Section 9) are recorded.
9. Fresh-context judge confirms 1-8 per notebook.
