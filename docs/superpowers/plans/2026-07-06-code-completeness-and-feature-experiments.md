# Code Completeness + Feature Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this
> plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add (D1) an annotated code-reference notebook surfacing all tested logic the weekly notebooks import,
(D2) a feature-selection reasoning section in week2_01, and (D3) a full-data dual-track / contribution / PCA /
clustering experiments notebook — all publication-grade, generator-first, reproducible, honest.

**Architecture:** Generators compile notebooks via `nbformat`. D1 embeds live `inspect.getsource` of the installed
`equibirth` modules. D3's heavy compute is a foreground script writing tracked JSON; the D3 notebook loads that
JSON and live-recomputes only cheap stats. Full 24.9M rows via out-of-core LightGBM (`lgb.Sequence`),
`IncrementalPCA`, `MiniBatchKMeans`.

**Tech Stack:** Python 3, Polars, pandas, LightGBM 4.6, scikit-learn 1.6 (IncrementalPCA/MiniBatchKMeans/
mutual_info_classif), scipy, matplotlib, nbformat, nbconvert.

**Invariants (apply to EVERY task):** no em dashes anywhere; Parshv-only authorship, NO Claude attribution;
later weeks read PLANNED; associational language only; race = marker of exposure to racism, not biological cause;
"not a clinical tool" where models appear; generator-first (never hand-edit compiled notebooks); heavy jobs
FOREGROUND; float32 + `del`+`gc.collect()` + thread caps for heavy compute; every chart prints exact values;
do NOT commit `.claude/`, `docs/superpowers/`, CLAUDE.md, RTK.md, data, or large files. Commit clean reviewed
units on `phase-0-1-bootstrap-ingest`; do not push.

**Shared facts (verified live):** population = 24,941,021 singletons, 2018-2024, 83 raw cols; overall preterm
~8.6%; NH Black 12.28% vs NH White 7.54% (gap ~4.7pp); strongest single |corr| ~0.13 (prior preterm);
`inspect.getsource` works on all eight modules; `lgb.Sequence`, `IncrementalPCA`, `MiniBatchKMeans`,
`mutual_info_classif` all importable. Data at `data/interim/natality{year}_clean.parquet`. Run env:
`PYTHONPATH=src ./.venv/bin/python`. Baseline suite: `122 passed, 4 skipped`.

**House-style helpers (reused verbatim from existing generators):**
```python
AUTHOR = ("\n\n---\n\nAuthor: [Parshv Patel](https://www.linkedin.com/in/parshv-patel-65a90326b/)  \n"
          "\n--- \n\nEdit Logs:\n")
PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
           "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#999999", "ink": "#1a1a2e"}
RACE_ORDER = ["NH White", "NH Asian", "Hispanic", "NH Multiracial", "NH NHOPI", "NH AIAN", "NH Black"]
```

---

### Task 0: Baseline verification

**Files:** none (verification only).

- [ ] **Step 1: Confirm clean tree + green suite + libs**

Run:
```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git status --short
PYTHONPATH=src ./.venv/bin/python -m pytest -q 2>&1 | tail -3
PYTHONPATH=src ./.venv/bin/python -c "import lightgbm,sklearn; from sklearn.decomposition import IncrementalPCA; from sklearn.cluster import MiniBatchKMeans; from sklearn.feature_selection import mutual_info_classif; print('libs ok')"
```
Expected: only `notebooks/week1_01_problem_and_acquisition.ipynb` possibly modified (pre-existing); suite
`122 passed, 4 skipped`; `libs ok`. If the suite is not green, STOP and report.

---

### Task 1: Reference notebook generator (D1)

**Files:**
- Create: `scripts/week1_build_reference.py`
- Create (generated): `notebooks/week1_00_project_code_reference.ipynb`

- [ ] **Step 1: Write the generator**

Create `scripts/week1_build_reference.py`. It must:
- Use `nbformat` (`md`/`code` helpers as in other generators).
- Set kernelspec `display_name` to `.venv`, name `python3` (match the other week notebooks).
- Embed tested source via a SETUP cell that imports the modules and a helper that displays source read-only.

Key mechanism — the SETUP cell embeds this (so the shown code is the LIVE installed source, cannot drift):
```python
SETUP = '''\
import sys, inspect, gc, warnings
from pathlib import Path
sys.path.insert(0, str(Path("..") / "src"))
import numpy as np, polars as pl
warnings.filterwarnings("ignore")

from equibirth.ingest import schema
from equibirth.features import build as fbuild, leakage as fleak, splits as fsplits, full_dataset as ffull
from equibirth.models import evaluate as mev, baselines as mbase, boosting as mboost

def show(obj):
    """Print the LIVE source of a function/class so this notebook cannot drift from the tested code."""
    print(inspect.getsource(obj))

INTERIM = Path("..") / "data" / "interim"
def load_slice(n=200_000, year=2024):
    """A small single-year slice for fast, memory-safe live examples."""
    return pl.scan_parquet(INTERIM / f"natality{year}_clean.parquet").head(n).collect()
'''
```
Each section: a markdown what/how/why cell, then a `code` cell calling `show(...)` on the specific
functions/constants, then (where the spec lists one) a small live-example `code` cell on `load_slice()`.

Section coverage (spec Section 5): (1) how-to-read; (2) schema — `show(schema.COLUMN_MAP)` won't work (it's a
dict, not a func), so for module-level constants print them directly, e.g.
`print(inspect.getsource(schema))` for the whole module OR
`import equibirth.ingest.schema as s; print(len(s.LEAKAGE_DETECTOR_VARS)); print(sorted(s.LEAKAGE_DETECTOR_VARS))`
and `show(schema.needed_raw_columns)`, `show(schema.all_excluded_vars)`, `show(schema.harmonized_name)`. Prefer
`print(inspect.getsource(schema))` once to show the whole classification module, then narrate the key sets in
markdown. (3) `show(fbuild.build_modeling_frame)`, `show(fbuild._yn_to_int)`; live: build on `load_slice()` and
print shape/columns/`components['medical_risk_count']`. (4) `show(fleak.excluded_vars_detector_auc)`,
`show(fleak.univariate_auc)`, `show(fleak.assert_no_component_is_excluded)`; live: run detector + one univariate
AUC on the slice. (5) `show(fsplits.assign_splits)`, `show(fsplits.stratified_subsample)`; live: assign splits on
the slice, print partition counts + per-partition preterm rate. (6) `show(ffull.load_full_frame)`,
`show(ffull.outcome_audit)`, `show(ffull.assemble_modeling)` (display only; do NOT call on full data). (7) show
each `mev` metric fn; live: compute `auc_roc/auc_pr/ece` on toy arrays
`y=np.array([0,0,1,0,1,1]); p=np.array([.1,.2,.7,.3,.6,.9])`. (8) `show(mbase._make_estimators)`,
`show(mbase.fit_predict_raw_and_calibrated)` (display only, NO fit). (9) `show(mboost._make_estimator)`,
`show(mboost.tune)`, `show(mboost.fit_calibrated)` (display only). (10) inlined helpers — embed the actual
text of `load_years`, `risk_ratio_ci` (with the SE derivation in markdown), `rate_by`, `style`, `PALETTE`,
`RACE_ORDER`, `rcParams` as read-only `code` cells (they are NOT importable, so paste them, and say so). (11)
the call-graph-in-prose + a test map table (module -> test file): map each module to its test in `tests/`
(e.g. `features/build.py` -> `tests/test_features_build.py`, `features/leakage.py` ->
`tests/test_features_leakage.py`, `ingest/schema.py` -> `tests/test_ingest_schema.py`, `models/evaluate.py` ->
`tests/test_models_evaluate.py`, `models/baselines.py` -> `tests/test_models_baselines.py`, `models/boosting.py`
-> `tests/test_models_boosting.py`, `features/splits.py` -> `tests/test_features_splits.py`,
`features/full_dataset.py` -> `tests/test_features_full_dataset.py`). Verify these test files exist (they do).

Title cell: `# Project Code Reference: the tested foundation the weekly notebooks build on` with the framing from
spec Section 5.1 and a note that this covers weeks-1-4 code. End with the `AUTHOR` footer. Add a Contents TOC.

- [ ] **Step 2: Generate the notebook**

Run: `cd /Users/parshvmp/Personal/EquiBirth-AI && PYTHONPATH=src ./.venv/bin/python scripts/week1_build_reference.py`
Expected: `wrote notebooks/week1_00_project_code_reference.ipynb (N cells)`.

- [ ] **Step 3: Execute the notebook**

Run:
```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
PYTHONPATH=src ./.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 notebooks/week1_00_project_code_reference.ipynb
```
Expected: completes with no error. If a cell errors, fix the GENERATOR (not the notebook), regenerate, re-execute.

- [ ] **Step 4: Error + em-dash scan**

Run:
```bash
PYTHONPATH=src ./.venv/bin/python - <<'PY'
import nbformat
nb = nbformat.read("notebooks/week1_00_project_code_reference.ipynb", as_version=4)
errs = sum(1 for c in nb.cells if c.get("cell_type")=="code"
           for o in c.get("outputs",[]) if o.get("output_type")=="error")
src = "\n".join(c.source for c in nb.cells)
print("errors=", errs, "em_dashes=", src.count("—"))
PY
```
Expected: `errors= 0 em_dashes= 0`.

- [ ] **Step 5: Commit**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git add scripts/week1_build_reference.py notebooks/week1_00_project_code_reference.ipynb
git commit -m "Add the project code-reference notebook: all tested logic the weekly notebooks import, in one place"
```

---

### Task 2: Full-data experiments compute script (D3 compute)

**Files:**
- Create: `scripts/week2_experiments.py`
- Create (generated): `reports/week2_experiments.json`, `reports/week2_experiments.md`

- [ ] **Step 1: Write the compute script**

Create `scripts/week2_experiments.py`. Runs FOREGROUND. Caps threads at the TOP before importing polars:
```python
import os
os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
```
Then the pipeline (all full-data unless noted):

1. **Load** via `equibirth.features.full_dataset.load_full_frame(INTERIM, YEARS)`; filter `preterm` not null.
   Capture `n_singletons`.

2. **Splits** on the full frame via `equibirth.features.splits.assign_splits(valid, held_out_frac=0.4, seed=42)`.
   Build the clean matrix once via `equibirth.features.build.build_modeling_frame(valid)` -> `X_clean` (Polars),
   `y`. Also build the LEAKAGE matrix: `X_leak = X_clean` horizontally concatenated with the barred columns
   coerced to numeric (Y/N->1/0, else numeric; reuse the `_to_numeric` idea) for
   `sorted(schema.LEAKAGE_DETECTOR_VARS)` present in `valid`. Cast both to float32.

3. **Dual-track LightGBM, out-of-core** to avoid the dense OOM. Use `lgb.Dataset` from a `lgb.Sequence`
   subclass that yields row-batches from the Polars frame (bins to ~1 byte/feature). Train on the `dev_train`
   rows, score the `held_out_final` rows. Parameters memory-safe:
```python
import lightgbm as lgb
def spw(y):  # scale_pos_weight
    import numpy as np
    y = np.asarray(y); pos=(y==1).sum(); neg=(y==0).sum()
    return float(neg/pos) if pos else 1.0
PARAMS = dict(objective="binary", metric="average_precision", learning_rate=0.05,
              num_leaves=31, min_child_samples=200, max_bin=255, feature_pre_filter=False,
              n_jobs=4, verbosity=-1, force_row_wise=True)
```
For memory safety prefer materializing ONLY the two partitions actually needed as float32 numpy (train rows +
held-out rows), NOT the whole 24.9M dense matrix at once. Concretely: use the boolean split masks to select
`dev_train` and `held_out_final` row-blocks per track, convert those blocks to float32 numpy via
`X.filter(mask).to_numpy().astype("float32")`, `del` each after building the `lgb.Dataset`, `gc.collect()`.
dev_train is ~60% of 24.9M x ~100 float32 ~= 6GB; if that peaks memory, fall back to `lgb.Sequence` streaming
Dataset (documented below) OR cap dev_train via `stratified_subsample` to 3-5M rows and DISCLOSE it. The
implementer should MEASURE peak with `/usr/bin/time -l` and choose; the JSON must record `train_rows_used` and a
`train_note` string stating whether full dev_train or a disclosed cap was used. Held-out scoring is always the
full held_out_final partition.
   For each track compute held-out `auc_pr` and `auc_roc` via `equibirth.models.evaluate.auc_pr/auc_roc`.

4. **Per-feature univariate AUC on FULL data via rank-sum** (exact, vectorized, no model):
```python
def rank_auc(x, y):
    # AUC = (sum_ranks_pos - n_pos*(n_pos+1)/2) / (n_pos*n_neg); ties -> average ranks
    import numpy as np
    x = np.asarray(x, float); y = np.asarray(y)
    ok = ~np.isnan(x); x, y = x[ok], y[ok]
    order = np.argsort(x, kind="mergesort"); ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x)+1)
    # average ranks for ties
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - (cnt-1)/2.0)  # last rank of group minus half-span
    ranks = avg[inv]
    npos = int((y==1).sum()); nneg = int((y==0).sum())
    if npos==0 or nneg==0: return 0.5
    s = ranks[y==1].sum()
    return float((s - npos*(npos+1)/2.0) / (npos*nneg))
```
Compute for each clean feature; store sorted desc. (Implementer: sanity-check `rank_auc` against
`sklearn.metrics.roc_auc_score` on a 50K slice; assert abs diff < 1e-6.)

5. **LightGBM gain importance** from the clean track (`booster.feature_importance(importance_type="gain")`),
   paired with feature names; store sorted desc.

6. **Pearson correlation with target on FULL data** via Polars:
   `valid.select([pl.corr(col, "preterm") for col in feature_cols])` (numeric features only; for one-hot use the
   0/1 column). Store sorted by |corr|.

7. **Mutual information on a DISCLOSED stratified subsample** (~1M rows via
   `splits.stratified_subsample(valid, 1_000_000, seed=42)`): `mutual_info_classif(Xsub_imputed, ysub,
   discrete_features='auto', random_state=42)`. Median-impute NaNs first. Store sorted desc and record
   `mi_subsample_rows`.

8. **IncrementalPCA over batches** on standardized clean features (full data). First pass: compute per-feature
   mean/std with Polars (or `partial_fit` a `StandardScaler`); then `IncrementalPCA(n_components=10)` with
   `partial_fit` over row-batches (e.g. 500K) of the standardized float32 matrix; `del` each batch. Store
   `explained_variance_ratio_` (10), cumulative, and top-8 loadings of PC1-PC3 with feature names.

9. **MiniBatchKMeans** (k=6, `batch_size=100_000`, `random_state=42`, `n_init=3`) on the same standardized
   batches via `partial_fit`; then a single streaming pass to assign labels and aggregate per-cluster: size,
   preterm rate, race mix (top races), and mean of a few key features (`mager`, `bmi`, `medical_risk_count`,
   `prior_preterm` if present). Store per-cluster profile.

10. **Write** `reports/week2_experiments.json` (all of the above; floats cast to `float`, ints to `int`) and a
    short `reports/week2_experiments.md` summary. Print headline numbers to stdout.

Docstring header must state: run foreground; full-data via out-of-core; MI on disclosed subsample. Model the
file structure on `scripts/week3_baselines.py`.

- [ ] **Step 2: Run it FOREGROUND and capture peak memory**

Run:
```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
/usr/bin/time -l env PYTHONPATH=src ./.venv/bin/python scripts/week2_experiments.py 2>&1 | tail -40
```
Expected: prints headline numbers (dual-track AUCs, top features, PCA variance, cluster rates); writes the two
report files; `maximum resident set size` well under 18 GB. If it OOMs or is killed, apply the disclosed
train-rows cap (Step 1.3) and record it in the JSON `train_note`; re-run. Do NOT background it.

- [ ] **Step 3: Sanity-check the JSON**

Run:
```bash
PYTHONPATH=src ./.venv/bin/python - <<'PY'
import json
d = json.load(open("reports/week2_experiments.json"))
print("keys:", sorted(d))
print("n_singletons:", d["n_singletons"])
print("clean AUC-PR/ROC:", d["dual_track"]["clean"])
print("leak  AUC-PR/ROC:", d["dual_track"]["leakage"])
print("train_note:", d.get("train_note"))
print("MI subsample rows:", d.get("mi_subsample_rows"))
assert d["dual_track"]["leakage"]["auc_roc"] > d["dual_track"]["clean"]["auc_roc"], "leakage should win on AUC"
assert d["n_singletons"] > 24_000_000
print("OK")
PY
```
Expected: `OK`, leakage AUC-ROC clearly higher than clean (the whole point), n_singletons ~24.9M.

- [ ] **Step 4: Commit**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git add scripts/week2_experiments.py reports/week2_experiments.json reports/week2_experiments.md
git commit -m "Full-data feature experiments: dual-track leakage-vs-clean, contribution, correlation, MI, PCA, clustering"
```

---

### Task 3: Experiments notebook generator (D3 notebook)

**Files:**
- Create: `scripts/week2_build_experiments_notebook.py`
- Create (generated): `notebooks/week2_02_feature_experiments.ipynb`

- [ ] **Step 1: Write the generator**

Create `scripts/week2_build_experiments_notebook.py` modeled on `scripts/week3_build_notebook.py`
(self-contained slim load + `df.sample()` cell; loads `reports/week2_experiments.json`; displays heavy results
from JSON and live-recomputes cheap stats). Kernelspec `display_name` `.venv`. Sections per spec Section 7:

- Title `# Week 2 (companion): Feature Experiments — what the pre-delivery signals can and cannot do`, framed as
  the leakage demonstration + feature exploration that JUSTIFIES the week-2 feature choices; real model selection
  is week-3+ (PLANNED). Cross-link back to `week2_01_features_and_leakage.ipynb` and to
  `week1_00_project_code_reference.ipynb`.
- SETUP: imports, `load_years`, `PALETTE`, `RACE_ORDER`, `style`, and
  `EXP = json.load(open(Path("..")/"reports"/"week2_experiments.json"))`.
- Self-contained load + `mdf = <slim load>; mdf.sample(5, seed=RNG)`.
- **Dual-track**: read `EXP["dual_track"]`, print clean vs leakage AUC-PR and AUC-ROC and the gap; barh of the
  two tracks with values annotated; markdown interpretation (leakage near-perfect and worthless; clean number is
  a forward-looking floor, not the final result). Note `EXP["train_note"]` verbatim so the compute basis is
  disclosed.
- **Contribution**: ranked barh of top univariate AUCs (from JSON) + a second barh of LightGBM gain importance;
  print exact values; interpretation (strongest signal is weak).
- **Correlation + MI**: print top rows of Pearson |corr| (JSON) and MI (JSON); markdown comparing the two
  rankings and DISCLOSING that MI used `EXP["mi_subsample_rows"]` rows while correlation is full-data.
- **PCA**: scree (explained-variance-ratio bars from JSON), cumulative-variance line, print components to reach
  80/90%; table of top loadings PC1-PC3; interpretation (features largely non-redundant).
- **Clustering**: per-cluster table (size, preterm rate, race mix, key-feature means from JSON); a barh of
  per-cluster preterm rate with values; interpretation; race-as-exposure caveat.
- **What this means for modeling (PLANNED)**: forward-looking synthesis, no week-3+ result stated as done.
- End with `AUTHOR` footer.

Every chart cell must ALSO print the exact numeric values it plots. No em dashes. Associational language.
"Not a clinical tool" near the model discussion.

- [ ] **Step 2: Generate**

Run: `cd /Users/parshvmp/Personal/EquiBirth-AI && PYTHONPATH=src ./.venv/bin/python scripts/week2_build_experiments_notebook.py`
Expected: `wrote notebooks/week2_02_feature_experiments.ipynb (N cells)`.

- [ ] **Step 3: Execute**

Run:
```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
PYTHONPATH=src ./.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 notebooks/week2_02_feature_experiments.ipynb
```
Expected: no error. The load + `df.sample` + cheap live recomputes run on a slim frame; heavy numbers come from
JSON. If a cell OOMs, ensure the live load uses only needed columns / a `stratified_subsample`, and that no heavy
model/PCA is recomputed in the notebook (must read JSON). Fix the GENERATOR, regenerate, re-execute.

- [ ] **Step 4: Error + em-dash scan** (same snippet as Task 1 Step 4, on `week2_02_feature_experiments.ipynb`)

Expected: `errors= 0 em_dashes= 0`.

- [ ] **Step 5: Commit**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git add scripts/week2_build_experiments_notebook.py notebooks/week2_02_feature_experiments.ipynb
git commit -m "Week 2 companion notebook: feature experiments (dual-track, contribution, correlation/MI, PCA, clustering) on full data"
```

---

### Task 4: week2_01 feature-reasoning section (D2)

**Files:**
- Modify: `scripts/week2_build_notebook.py` (insert a section after "matrix", before "guards")
- Regenerate + re-execute: `notebooks/week2_01_features_and_leakage.ipynb`

- [ ] **Step 1: Add the "Why these features, one by one" section to the generator**

In `scripts/week2_build_notebook.py`, add `("why", "Why these features, one by one")` to the `toc` list between
`("matrix", ...)` and `("guards", ...)`. Insert cells after the matrix section:

- A markdown anchor cell `anchor("why", "Why these features, one by one")` introducing the idea: the matrix is a
  set of deliberate decisions; here is each one with its reasoning, built live so it cannot drift.
- A `code` cell that builds a decision table LIVE from `components` + `schema` and prints it. It must map each
  emitted feature to its raw source(s) (`components[feat]`) and an IN verdict, and list the notable EXCLUSIONS
  (`combgest`, `dbwt`, `previs`, `rf_gdiab`, `rf_ghype`, `rf_ehype`, `dplural`) with an OUT verdict, each with a
  one-line reason string (define a small dict of reasons in the cell). Print as an aligned table.
- Markdown narrating the non-obvious calls (spec Section 6): age ALSO bracketed (U-shape); target `oegest_comb`
  vs barred `combgest` (LMP, target-encoding); gestational diabetes excluded from the composite (mid-pregnancy
  dx, iatrogenic reverse-causal, D26); race x education interaction kept.
- Cross-link markdown: code is in `[the project code reference](week1_00_project_code_reference.ipynb)`;
  empirical contribution/PCA/clustering evidence is in
  `[the feature experiments](week2_02_feature_experiments.ipynb)`.

Also add ONE cross-link line near the top of week2_01 (in the intro cell) to the code reference.

- [ ] **Step 2: Regenerate**

Run: `cd /Users/parshvmp/Personal/EquiBirth-AI && PYTHONPATH=src ./.venv/bin/python scripts/week2_build_notebook.py`
Expected: `wrote notebooks/week2_01_features_and_leakage.ipynb (N cells)` with N larger than before.

- [ ] **Step 3: Re-execute**

Run:
```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
PYTHONPATH=src ./.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 notebooks/week2_01_features_and_leakage.ipynb
```
Expected: no error (this notebook already applies the `del df; gc.collect()` memory fix; do not remove it).

- [ ] **Step 4: Error + em-dash scan** (same snippet, on `week2_01_features_and_leakage.ipynb`)

Expected: `errors= 0 em_dashes= 0`.

- [ ] **Step 5: Commit**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git add scripts/week2_build_notebook.py notebooks/week2_01_features_and_leakage.ipynb
git commit -m "Week 2: add per-feature selection reasoning (decision table + rationale) with cross-links to the code reference and experiments"
```

---

### Task 5: Cross-links from the five other canonical notebooks to the reference (D1)

**Files:**
- Modify: `scripts/week1_build_notebooks.py`, `scripts/week3_build_notebook.py`, `scripts/week4_build_notebook.py`
- Regenerate + re-execute: `week1_01`, `week1_02`, `week1_03`, `week3_01`, `week4_01`.

- [ ] **Step 1: Add one cross-link line per notebook**

In each generator, add ONE unobtrusive markdown line near the top intro cell of each of the five notebooks, e.g.:
`<sub>New here? The tested code these notebooks import is documented in [the project code reference](week1_00_project_code_reference.ipynb).</sub>`
Keep it a single line; do not disturb existing content. `week1_build_notebooks.py` builds all three week-1
notebooks — add the line to each. Watch the shared-SETUP side effect (regenerating week-1 rebuilds all three).

- [ ] **Step 2: Regenerate all affected notebooks**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
PYTHONPATH=src ./.venv/bin/python scripts/week1_build_notebooks.py
PYTHONPATH=src ./.venv/bin/python scripts/week3_build_notebook.py
PYTHONPATH=src ./.venv/bin/python scripts/week4_build_notebook.py
```

- [ ] **Step 3: Re-execute all five**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
for nb in week1_01_problem_and_acquisition week1_02_exploration week1_03_eda_and_visualization \
          week3_01_calibrated_baselines week4_01_boosting_and_fairness; do
  PYTHONPATH=src ./.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 notebooks/$nb.ipynb || echo "FAILED $nb"
done
```
Expected: each completes; no `FAILED`. (These re-execute the full-data cells; run foreground.)

- [ ] **Step 4: Error + em-dash scan across all six + the two new**

```bash
PYTHONPATH=src ./.venv/bin/python - <<'PY'
import nbformat, glob
tot_e=tot_d=0
for f in sorted(glob.glob("notebooks/week*_*.ipynb")):
    nb = nbformat.read(f, as_version=4)
    e = sum(1 for c in nb.cells if c.get("cell_type")=="code"
            for o in c.get("outputs",[]) if o.get("output_type")=="error")
    d = "\n".join(c.source for c in nb.cells).count("—")
    tot_e+=e; tot_d+=d; print(f"{f}: errors={e} em_dashes={d}")
print("TOTAL errors=", tot_e, "em_dashes=", tot_d)
PY
```
Expected: `TOTAL errors= 0 em_dashes= 0`.

- [ ] **Step 5: Commit**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git add scripts/week1_build_notebooks.py scripts/week3_build_notebook.py scripts/week4_build_notebook.py \
  notebooks/week1_01_problem_and_acquisition.ipynb notebooks/week1_02_exploration.ipynb \
  notebooks/week1_03_eda_and_visualization.ipynb notebooks/week3_01_calibrated_baselines.ipynb \
  notebooks/week4_01_boosting_and_fairness.ipynb
git commit -m "Cross-link the weekly notebooks to the project code reference"
```

---

### Task 6: Final verification + memory + judge

**Files:** none (verification), then update memory.

- [ ] **Step 1: Full suite still green**

Run: `cd /Users/parshvmp/Personal/EquiBirth-AI && PYTHONPATH=src ./.venv/bin/python -m pytest -q 2>&1 | tail -3`
Expected: `122 passed, 4 skipped` (or more passing if any new test was added; never fewer).

- [ ] **Step 2: Hygiene scan**

Run:
```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git log --oneline -8
git status --short
grep -rIl "Claude\|Anthropic\|co-authored" notebooks/week1_00_project_code_reference.ipynb \
  notebooks/week2_02_feature_experiments.ipynb scripts/week1_build_reference.py \
  scripts/week2_experiments.py scripts/week2_build_experiments_notebook.py || echo "no attribution found (good)"
git check-ignore reports/week2_experiments.json; echo "json ignored? exit=$? (want 1 = tracked)"
```
Expected: clean tree; all commits authored by Parshv Patel; `no attribution found (good)`; JSON is TRACKED
(exit 1 from check-ignore).

- [ ] **Step 3: Dispatch a final fresh-context judge** over D1+D2+D3 (definition of done):
  (a) reference notebook shows live source for all weeks-1-4 modules + inlined helpers with what/how/why;
  (b) week2_01 has the per-feature decision table + rationale + cross-links; (c) experiments notebook covers
  dual-track/contribution/correlation+MI/PCA/clustering, every chart prints exact values, full-data claims are
  honest (MI subsample disclosed, train basis disclosed), later phases read PLANNED; (d) 0 errors, 0 em dashes;
  (e) suite green; (f) no Claude attribution, nothing wrongly gitignored-committed. Fix any blocking finding by
  editing the relevant GENERATOR and re-running that task's regenerate/execute/scan, then re-commit.

- [ ] **Step 4: Update persistent memory**

Update `/Users/parshvmp/.claude/projects/-Users-parshvmp-Personal-EquiBirth-AI/memory/notebook-enhancement-roadmap.md`
to record the new reference notebook (`week1_00`), the week2_01 feature-reasoning section, and the `week2_02`
experiments notebook with the full-data out-of-core compute approach and the tracked
`reports/week2_experiments.json`. Keep MEMORY.md index in sync (one line). These live under `.claude/` (NOT
committed to the repo).
