# Weeks 5-9 End-to-End Delivery: Design Spec

Date: 2026-07-19
Author: Parshv Patel
Branch: `weeks-5plus-modeling-fairness-delivery` (cut from `phase-0-1-bootstrap-ingest`)
Status: proposed (awaiting user review)

## 1. Purpose and scope

Weeks 1-4 of the EquiBirth AI project are complete and publication-grade: the problem framing,
data acquisition, exploration, EDA, feature engineering with a leakage taxonomy, calibrated
baselines, and the first formal fairness audit, all computed live on the canonical full-data track
(the 3M-row working sample drawn from the complete 2018-2024 U.S. natality census, with a 1.5M-row
untouched held-out partition). This spec covers **the rest of the project, weeks 5 through 9**, taking
the 12-item weeks-5+ roadmap in `FINDINGS.md` to publication-grade completion in the same house style.

Each week is one deliverable triple, identical in shape to weeks 1-4:

1. a **run script** in `scripts/` that computes everything live and serializes tracked JSON/Markdown
   into `reports/`;
2. a **notebook generator** in `scripts/` that compiles a self-contained `.ipynb` via `nbformat`;
3. the **executed notebook** in `notebooks/`, checked to have zero execution errors and zero em dashes.

This spec is a single cohesive delivery, but it decomposes cleanly into five weekly sub-deliverables
that are built and committed in order. Weeks 6-9 read as PLANNED from earlier weeks until built.

## 2. Non-negotiable project rules (inherited, restated so the implementer cannot miss them)

- **Canonical data only.** Use `data/processed/modeling_full_2018_2024.parquet` (3M-row working sample:
  dev_train 1.05M, dev_val 225K, dev_test 225K, held_out_final 1.5M; overall preterm prevalence 8.57%).
  Never use any sample-era number, finding, or conclusion (notebooks 00-10, F1-F16, `scripts/phase*.py`).
- **Leakage discipline.** No post-delivery variable enters any model. The leakage taxonomy in
  `src/equibirth/features/leakage.py` is authoritative; every new group-specific finding is checked
  against it before being reported.
- **Race is a social construct**, a marker of exposure to structural racism, never a biological cause.
  Associational language only. No causal claims. Race is never a modifiable what-if input anywhere.
- **Calibration-first, honest ceiling.** The administrative-data ceiling is ~0.62-0.70 AUC-ROC; tuned
  boosters already reach 0.657. Deep learning is an honest benchmark expected to lose (DECISION_LOG D41).
  No custom neural network. Report AUC-PR as primary given 8.57% prevalence.
- **Prominent "not a clinical tool"** disclaimer on every user-facing artifact (notebooks, Streamlit app,
  Model Card).
- **House style.** Rich what/how/why markdown with real cited sources; analyze visualizations by
  computing exact values in code (print bar values, never read images); self-contained notebooks that
  load their own data and show a `df.sample()` early; split long cells; every number computed live.
- **No em dashes anywhere.** Footer on each notebook: `Author: Parshv Patel` plus an Edit Logs line.
- **No Claude attribution or co-authorship anywhere.** Never commit `CLAUDE.md`, `RTK.md`, `.claude/`,
  `plan.md`, `vision.md`, `initial_plan.md`, secrets, or large data files (all gitignored). Git identity
  is Parshv Patel. Commit only clean, reviewed units.
- **Heavy jobs run FOREGROUND** (background python children get killed). Memory hygiene: float32,
  `del df; gc.collect()`, thread caps (`POLARS_MAX_THREADS=4`, booster `n_jobs`/`num_threads` bounded),
  out-of-core where feasible, disclosed training subsample where a full fit will not fit ~18GB.

## 3. Compute strategy (decided)

**Hybrid, matching the week-2 precedent.** Train on a **disclosed stratified subsample** where a
full-data fit does not fit memory (deep nets, SHAP background/evaluation sets, Optuna search), but
**always score and report headline metrics on the untouched `held_out_final` partition (1.5M rows)**.
Out-of-core LightGBM stays full working-sample. Every cap is printed in the notebook via a `train_note`
string, e.g. "trained on 1.05M dev_train rows, evaluated on the 1.5M held-out partition". Deterministic
seeds so every serialized JSON is reproducible.

## 4. Git strategy (decided)

- Cut `weeks-5plus-modeling-fairness-delivery` from `phase-0-1-bootstrap-ingest`. Weeks 1-4 stay intact
  and separable.
- Add a short **STALE / superseded** banner (one leading markdown cell for notebooks; a module docstring
  note for scripts) to sample-era notebooks `00-10` and `scripts/phase*.py`, pointing readers to the
  canonical weekN track. This resolves roadmap item 12 without deleting history.
- Clean, per-deliverable commits authored as Parshv Patel, no attribution. Unpushed until the user asks.
  A dedicated commit for the branch cut + stale banners precedes the weekly work.

## 5. Shared infrastructure to build first (before Week 5)

To keep weekly scripts thin and testable, add small, well-bounded, unit-tested modules under `src/`.
Each has one clear purpose, a typed interface, and its own test file. TDD: test first, then implement.

- `src/equibirth/models/deep.py` — thin wrappers around `pytorch-tabnet` and `rtdl` FT-Transformer that
  expose the same `fit_predict(name, X, y, tr, val, ...) -> (model, probs)` contract as `boosting.py`,
  returning calibrated probabilities. Honest, small, CPU-friendly configs (the point is a fair benchmark,
  not a tuned winner). Deterministic. Test: fits on a tiny synthetic frame, returns probs in [0,1].
- `src/equibirth/models/ensemble.py` — out-of-fold stacked logistic meta-learner over base-model
  out-of-fold predictions, with isotonic recalibration of the stack. Interface:
  `oof_stack(base_oof: dict[str, np.ndarray], y, ...) -> (meta_model, stacked_probs)`. Test: recovers a
  known linear combination on synthetic data; stacked probs calibrated.
- `src/equibirth/eval/robustness.py` — out-of-time split helper (train pre-COVID 2018-2019, test
  2020-2021, plus a 2022-2024 recent-era test) keyed on `birth_year`, and a small drift summary
  (per-year prevalence and per-year held-out AUC). Test: split masks are disjoint and cover the intended
  years.
- Extend `src/equibirth/fairness/mitigation.py` with a `fairlearn`-backed `ExponentiatedGradient`
  reductions wrapper and a `ThresholdOptimizer` wrapper, each returning predictions plus the
  accuracy/fairness/calibration deltas versus the unmitigated model. Reweighting already exists. Tests
  assert the mitigated model changes the equal-opportunity gap in the expected direction on synthetic data.
- Extend `src/equibirth/explain/shap_analysis.py` only if needed (global + race-stratified helpers exist;
  add a `partial_dependence` helper if the notebook needs it, tested on synthetic data).
- `src/equibirth/fairness/decomposition.py` already has `decompose_gap`; confirm it supports a Fairlie-style
  nonlinear decomposition reporting an explained share as a range. Add a test if coverage is thin.

Definition of done for the infra step: `pytest` green (current baseline 122 passed / 4 skipped; new tests
add to passed count), every new module has a test, no module exceeds a single clear responsibility.

## 6. Weekly deliverables

### Week 5 - Deep-learning benchmark, stacking, and final model selection

- **Notebook:** `notebooks/week5_01_deep_learning_and_selection.ipynb`
  (generator `scripts/week5_build_notebook.py`, run script `scripts/week5_deep_and_ensemble.py`,
  output `reports/week5_models.json` + `.md`).
- **Content:** Fit FT-Transformer (rtdl) and TabNet on the dev_train partition (disclosed subsample if
  needed), isotonic-calibrated, scored on held_out_final. Compare against the Week-4 LightGBM and XGBoost
  champions on identical partitions: AUC-PR, AUC-ROC, ECE, Brier, all with bootstrap CIs, in one table
  computed live. Build an out-of-fold stacked logistic meta-learner over the base models, recalibrate,
  and select the primary model on dev_val, reporting final numbers on held_out_final. **Expectation,
  stated up front and then tested:** trees lead; the deep nets and the stack are within noise (D41,
  Grinsztajn NeurIPS 2022). The real deliverable is the honest benchmark and the selection rationale,
  not a leaderboard win. Interpretability teaser: TabNet feature masks / FT-Transformer attention as an
  associational hint, leakage-checked.
- **Why it matters narrative:** why deep learning underperforms on weak-signal tabular administrative data;
  why calibration and AUC-PR matter more than a fractional AUC-ROC gain at 8.57% prevalence.

### Week 6 - Fairness mitigation with tradeoff tables

- **Notebook:** `notebooks/week6_01_fairness_mitigation.ipynb` (+ generator + `scripts/week6_mitigation.py`,
  `reports/week6_mitigation.json` + `.md`).
- **Content:** Start from the selected model and the Week-4 audit (equal-opportunity gaps vs NH White for
  6 groups). Apply three mitigations, each reported with its accuracy/fairness/calibration tradeoff in one
  live table: (1) sample reweighting; (2) Fairlearn `ExponentiatedGradient` reductions under
  equalized-odds/equal-opportunity constraints; (3) `ThresholdOptimizer` group-aware thresholds. Show the
  Pareto view: fairness gain vs AUC/AUC-PR cost vs calibration drift. **Ethics core:** the
  disparate-treatment vs disparate-impact tension of race-specific thresholds is discussed, not presented
  as solved; group-specific thresholds are shown analytically but flagged as legally and ethically fraught
  and never exposed in the deployed app.
- **Why it matters narrative:** no mitigation is free; document the price of each fairness definition.

### Week 7 - Explainability and decomposition of the Black-White gap

- **Notebook:** `notebooks/week7_01_explainability_and_decomposition.ipynb` (+ generator +
  `scripts/week7_explain_decompose.py`, `reports/week7_explain.json` + `.md`).
- **Content:** Global SHAP for the selected model (TreeSHAP on a disclosed background sample), mean-abs
  importance bars with exact printed values, and dependence plots stated associationally. Race-stratified
  SHAP: top predictors per major group, each checked against the leakage taxonomy before reporting. Then a
  Fairlie-style nonlinear decomposition (primary) of the NH Black minus NH White preterm-rate gap, with a
  stated DAG and the explained share reported as a **range**, plus the mandatory caveat that the SES
  covariates are themselves products of structural racism, so the unexplained residual is a **lower bound**
  on the contribution of racism. g-computation as a secondary cross-check.
- **Why it matters narrative:** what the model uses, and why "explained variance" is not "cause".

### Week 8 - Robustness, out-of-time validation, and race-stratified models

- **Notebook:** `notebooks/week8_01_robustness_and_stratified.ipynb` (+ generator +
  `scripts/week8_robustness.py`, `reports/week8_robustness.json` + `.md`).
- **Content:** Out-of-time validation: train on 2018-2019, test on 2020-2021 (the COVID shock) and on
  2022-2024, comparing held-out AUC/AUC-PR/calibration across eras; a drift/degradation discussion tied
  back to the Week-1 COVID findings. Per-group race-stratified models (each with >=10K training rows)
  comparing top predictors, treated explicitly as hypotheses and leakage-checked. Sensitivity analysis on
  the operating threshold and on the training-subsample cap.
- **Why it matters narrative:** a model that was fair and calibrated in 2019 may not be in 2021; monitoring
  and re-validation are part of responsible deployment.

### Week 9 - Transparency artifacts, deployment, and external context

- **Notebook:** `notebooks/week9_01_transparency_and_deployment.ipynb` (+ generator +
  `scripts/week9_transparency.py`, refreshed `reports/model_card.md`, `reports/datasheet.md`,
  `reports/week9_external_context.json` + `.md`).
- **Content:**
  - **Model Card** (Google template) and **Datasheet** (Gebru et al.) regenerated on the full-data
    numbers: intended and out-of-scope use, stratified evaluation, the leakage caveat, the modest ceiling,
    the fact that timing-conditional variables are unavailable prospectively, and a re-validation schedule.
    These overwrite the sample-era `reports/model_card.md` / `reports/datasheet.md` (which are stale).
  - **Streamlit educational demo** (`src/equibirth/app/`, extending the existing `dashboard.py` pattern):
    hard guardrails - no race-specific thresholds exposed, race never a modifiable what-if input, prominent
    not-a-clinical-tool disclaimer, all numbers sourced from tracked `reports/*.json`. A tracked
    `scripts/build_weeks5to9_dashboard_data.py` assembles the app's data bundle. A short demo script in the
    notebook explains how to run it (`streamlit run ...`).
  - **External context (aggregate only):** CDC WONDER state-level preterm rates and racial gaps as the only
    legitimate by-state route (no geography in the microdata), and NHANES as a non-linkable external sanity
    check on the disparity direction, using survey weights. **Dependency note:** these external datasets are
    not present locally. The implementer will (a) attempt an aggregate pull/citation from the published
    CDC WONDER natality tables and NHANES documentation via web tools, compute gaps from the published
    aggregate table, and cite exact figures; and (b) if a reproducible programmatic pull is not feasible in
    the run window, present the published aggregate figures with full citations and clearly label the
    section as externally-sourced context rather than a live computation. This section never links records.
  - **Optional multiclass severity target** as a clearly-labeled appendix: extreme (<28), very (28-31),
    moderate/late (32-36), term (37+), with timing-conditional features excluded from the extreme/very
    models. Built only after the binary narrative is complete; explicitly framed as exploratory.

## 7. Cross-linking and framing

- Each new notebook carries the one-line `<sub>` cross-link to `week1_00_project_code_reference.ipynb`, and
  the reference notebook gains sections for the new `deep`, `ensemble`, `robustness`, extended `mitigation`,
  `shap_analysis`, and `decomposition` modules (shown via `inspect.getsource`, weeks-5-9 now "Covered",
  later-than-9 items, if any, still PLANNED).
- `FINDINGS.md` moves each completed roadmap item from "Planned work" into a findings section with the live
  numbers (F-numbered continuing the existing sequence). The "Planned work" section shrinks as items land.
- `DECISION_LOG.md` records any new decisions (e.g. final model selection rationale, mitigation choice,
  external-context sourcing approach).

## 8. Error handling, validation, and risk mitigation

- **Data validation** at the top of every run script: assert row counts, split partitions, prevalence, and
  no-leakage-column presence before training; fail loudly if the parquet drifts.
- **Reproducibility:** deterministic seeds, `deterministic=True` boosters, seeded torch, serialized JSON is
  the source of truth for notebook display (notebooks read JSON, they do not retrain).
- **Memory risk:** disclosed subsample caps, out-of-core where feasible, `del`+`gc.collect()`, thread caps,
  foreground execution. Each heavy script prints peak-intent and cap in its `train_note`.
- **Overclaim risk:** every group-specific or decomposition finding is leakage-checked and stated
  associationally with the structural-racism caveat; explained shares are ranges with a stated lower bound.
- **External-data risk:** Week-9 external context degrades gracefully to cited published aggregates if a
  reproducible pull is infeasible, and is labeled as such.
- **Notebook integrity gate:** after each notebook is executed, scan for `output_type==error` (must be 0)
  and em dashes (must be 0), matching the weeks-1-4 gate.

## 9. Testing and verification

- **Unit tests** for every new `src/` module (deep, ensemble, robustness, mitigation extensions),
  TDD-first. Suite must stay green.
- **Per-week review cycle** (subagent-driven-development): a fresh-context implementer writes each week, a
  spec-compliance reviewer and a code-quality reviewer (reviewer != writer) check it, findings are
  addressed before commit.
- **Numbers validation:** a data/stats validator independently re-derives each week's headline numbers from
  the serialized JSON and the parquet.
- **Final gate:** full `pytest` green; all week notebooks 0 errors / 0 em dashes; working tree clean; a
  final judge confirms merge-readiness against this spec's definition of done.

## 10. Definition of done

1. Weeks 5-9 notebooks exist, are self-contained, executed, 0 errors, 0 em dashes, in Parshv's voice.
2. Every headline number computed live on canonical data; every chart's values printed in code.
3. New `src/` modules built TDD, unit-tested, suite green.
4. Model Card + Datasheet regenerated on full data; Streamlit demo runs with hard guardrails.
5. External context present (live or cited-aggregate, labeled honestly).
6. Reference notebook + FINDINGS.md + DECISION_LOG.md updated; stale banners on 00-10 and phase*.py.
7. Clean per-deliverable commits on the new branch, authored Parshv Patel, no attribution, unpushed.

## 11. Out of scope

- Record linkage of any external dataset to the microdata (privacy; not legitimate).
- Any clinical or prospective-deployment claim.
- Retuning weeks 1-4 (they are frozen and canonical).
- Pushing or merging the branch (left to the user).
