# Handoff: current state, next steps, and new-machine setup

Written 2026-08-19, when the original development laptop was returned. Read this first on the new
machine. It records exactly where the project stands, what is left to do, and the things that could
not be put in the repository and therefore have to be rebuilt or re-downloaded locally.

Companion documents:

- `ROADMAP.md` - everything planned, considered, or deliberately descoped, with the reasoning.
- `FINDINGS.md` - the live numbered findings (F1 onward), each traceable to a `reports/*.json`.
- `DECISION_LOG.md` - every decision with its evidence (D1 onward, plus engineering decisions E1+).
- `SPEC.md` - the project specification.
- `plan.md`, `vision.md`, `initial_plan.md` - the master planning documents.
- `docs/superpowers/` - the implementation plans and design specs actually executed.

---

## 1. Where the work lives (read this before you check anything out)

The repository is `https://github.com/ParshvCrafts/EquiBirth-AI-Draft` (public). It has three
branches, and the default branch is **not** the one with the finished work.

| Branch | Head | What it is |
|---|---|---|
| `weeks-5plus-modeling-fairness-delivery` | `0754095` | **The canonical branch. All of weeks 1-9 live here. Start here.** |
| `phase-0-1-bootstrap-ingest` | `2129ca5` | Weeks 1-2 history. Fully contained in the branch above; kept for provenance only. |
| `deploy` | `3c7d47c` | Default branch on GitHub. Drives the Streamlit Community Cloud deployment using the slim `requirements-app.txt`. Contains only sample-era work and does **not** contain weeks 1-9. |

Every local commit that existed on the old laptop is present on `origin`. Nothing was left behind
in a local-only branch.

Because `deploy` is the GitHub default, a fresh `git clone` lands you on the sample-era code. Always:

```bash
git clone https://github.com/ParshvCrafts/EquiBirth-AI-Draft.git
cd EquiBirth-AI-Draft
git checkout weeks-5plus-modeling-fairness-delivery
```

`deploy` was deliberately left alone so the live dashboard keeps working. Merging weeks 1-9 into it
is an open decision (see `ROADMAP.md`, section "Repository and delivery").

### Sample-era vs canonical

Notebooks `00_overview.ipynb` through `10_findings.ipynb` and every `scripts/phase*.py` carry a
`SUPERSEDED (sample-era)` banner. They were computed on a roughly 2M-row spread sample and their
numbers are **not** canonical. The canonical track is `notebooks/week1_*` through
`notebooks/week9_*`, computed on the full 2018-2024 files. Do not cite a sample-era number.

---

## 2. What is finished

Weeks 1-9 are complete, executed on the full data, and committed. The working set is 3,000,000
singleton births sampled from the full 2018-2024 NCHS/NBER natality files (about 24.9M singletons),
split dev_train 1,050,000 / dev_val 225,000 / dev_test 225,000 / held_out_final 1,500,000, with
preterm prevalence about 8.57% in every split.

| Week | Notebook | Run script | Tracked output |
|---|---|---|---|
| 1 | `week1_01_problem_and_acquisition`, `week1_02_exploration`, `week1_03_eda_and_visualization` | `week1_build_full_dataset.py`, `week1_build_data.py` | `reports/week1_dashboard_data.json` |
| 1 | `week1_00_project_code_reference` | `week1_build_reference.py` | (notebook only) |
| 2 | `week2_01_features_and_leakage`, `week2_02_feature_experiments` | `week2_feature_leakage_audit.py`, `week2_experiments.py` | `reports/week2_phase2_audit.*`, `reports/week2_experiments.*` |
| 3 | `week3_01_calibrated_baselines` | `week3_baselines.py` | `reports/week3_baseline_metrics.*` |
| 4 | `week4_01_boosting_and_fairness` | `week4_boosting_fairness.py` | `reports/week4_boosting_fairness.*` |
| 5 | `week5_01_deep_learning_and_selection` | `week5_deep_and_ensemble.py` | `reports/week5_models.*` |
| 6 | `week6_01_fairness_mitigation` | `week6_mitigation.py` | `reports/week6_mitigation.*` |
| 7 | `week7_01_explainability_and_decomposition` | `week7_explain_decompose.py` | `reports/week7_explain.*` |
| 8 | `week8_01_robustness_and_stratified` | `week8_robustness.py` | `reports/week8_robustness.*` |
| 9 | `week9_01_transparency_and_deployment` | `week9_transparency.py` | `reports/model_card.md`, `reports/datasheet.md`, `reports/week9_external_context.*` |

All 32 files under `reports/` are tracked, so **every headline number survives without the raw
data**. The notebooks read those JSON files; they never retrain.

### Headline results as committed

- Primary model: **XGBoost** (D42). Held-out AUC-PR 0.1720, AUC-ROC 0.6561, ECE 0.0015.
  Selection metric was dev_test AUC-PR (0.1738).
- The cross-fitted logistic stack reached held-out AUC-PR 0.1713, inside bootstrap noise of
  XGBoost, so the simpler single model was chosen for auditability.
- Deep tabular benchmarks lost as pre-registered (D41): TabNet held-out AUC-PR 0.1299
  (AUC-ROC 0.5916), FT-Transformer 0.1201 (AUC-ROC 0.5909).
- Operating threshold 0.0784, chosen for target sensitivity 0.60.
- Fairness (reference group NH White, at that threshold): baseline worst-group equal-opportunity
  gap 0.389, mean absolute gap 0.139. `ThresholdOptimizer` cuts the worst gap to 0.173 but needs
  race-specific thresholds, so it is reported analytically and **never** deployed (D43).
  `ExponentiatedGradient` nearly zeroes the gaps but collapses sensitivity to 0.0098. Reweighting
  did not help.
- Black-White gap decomposition: raw gap 4.91 pp, adjusted 2.78 pp. Measured factors explain
  19.2% to 43.3% depending on the covariate set (full-set 43.3%, CI 40.2-47.3%; SES-only 21.6%;
  medical-history-only 19.2%). The unexplained residual is a **lower bound**, because the SES
  covariates are themselves products of structural racism.

### Test suite

`137 passed, 4 skipped` on the old laptop, verified 2026-08-19. The 4 skips are data-dependent and
are expected on a clean clone:

```
tests/test_ingest_load.py:64          real 2023 sample not present
tests/test_phase1_acceptance.py:45    no spread data
tests/test_phase1_acceptance.py:52    no spread data
tests/test_phase1_acceptance.py:59    no spread data
```

---

## 3. New-machine setup

### 3.1 Environment

The old `.venv` was **Python 3.9.6**, while `pyproject.toml` declares `requires-python = ">=3.11"`
and pins ruff/mypy to `py311`. The code ran fine on 3.9 because every module uses
`from __future__ import annotations`, but the two disagree. **Build the new environment on Python
3.11** to match the declared target, and treat any 3.9-only syntax assumption as a bug.

```bash
cd EquiBirth-AI-Draft
git checkout weeks-5plus-modeling-fairness-delivery

python3.11 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt

PYTHONPATH=src ./.venv/bin/python -m pytest -p no:warnings
# expect: 137 passed, 4 skipped   (the 4 skips need raw data; see 3.3)
```

If a dependency fails to resolve on 3.11, note that `requirements.txt` pins floors, not exact
versions. The versions the results were produced with are worth recording once the new environment
is green:

```bash
./.venv/bin/python -m pip freeze > requirements-lock.txt
```

### 3.2 Known environment defects to fix (they are real, they are not your setup)

1. **`Makefile` is Windows-only.** `PY ?= ./.venv/Scripts/python.exe` does not exist on macOS or
   Linux, so every `make` target fails. Either override per call
   (`make test PY=./.venv/bin/python`) or fix the default.
2. **CI never runs.** `.github/workflows/ci.yml` triggers on `push` to `main`, but there is no
   `main` branch (the default is `deploy`). It also installs only `pytest` and `pyyaml`, which is
   not enough for the current suite. Fix the branch list and the install step together.
3. **`README.md` quickstart used Windows paths** and described the superseded 1,986,314-row
   2019-2024 dataset. Refreshed as part of this handoff, but re-read it against reality before
   trusting it.
4. **Git identity was `parshvmp@amazon.com`**, a work address, and it is already embedded in the
   public commit history. Nothing can be done about the existing commits without a history
   rewrite, but consider a personal address for future work on this public repo:
   ```bash
   git config user.email "<your personal address>"
   ```
   Keep `user.name` as `Parshv Patel`. Commits are authored as the user's own work: never add a
   `Co-Authored-By` or any tool-credit line.

### 3.3 Data (13 GB, not in the repository, and not needed for most work)

`data/` is gitignored in full. The old laptop held roughly 13 GB of raw CSVs, 435 MB of interim
Parquet, and 155 MB of processed Parquet. **You only need this if you intend to re-run a run
script or a notebook execution.** Reading results, editing prose, and running the dashboard all
work from the tracked JSON in `reports/`.

To rebuild from scratch:

```bash
# 1. Download the 7 full-year NBER natality CSVs (about 13 GB total).
#    Resumable and safe to re-run: complete files skip, partial files resume.
#    The server throttles per connection, so it fetches all 7 years in parallel. Expect hours.
bash scripts/week1_download_full.sh

# 2. Clean per-year files and build the canonical modeling Parquet.
PYTHONPATH=src ./.venv/bin/python scripts/week1_build_full_dataset.py
```

That produces `data/interim/natality{2018..2024}_clean.parquet` and, under `data/processed/`,
`natality_full_2018_2024.parquet`, `modeling_full_2018_2024.parquet`, and `splits_full.parquet`.

Sanity check before trusting anything downstream: `modeling_full_2018_2024.parquet` must be
3,000,000 rows by 108 columns, with the four splits at the counts in section 2 and prevalence
between 0.084 and 0.088 in each. Every run script asserts this and exits loudly if it fails.

### 3.4 Memory and compute limits that shaped the results

The old machine had about 18 GB of RAM, and the SPEC budget is 8 GB. This is why the numbers were
produced with disclosed caps rather than full fits, and why they are reproducible only if you keep
the caps:

- Heavy scripts run in the **foreground** with `POLARS_MAX_THREADS=4`, float32 matrices, and
  explicit `del` plus `gc.collect()`. Background Python jobs had their children killed in that
  environment (D40).
- Boosters train on a 500,000-row stratified cap of dev_train. Deep nets train on 30,000 rows with
  at most 3 epochs, scored on a 100,000-row held-out sample (D46). Bootstrap CIs use 1,000
  resamples on a fixed subsample.
- FT-Transformer is CPU-bound at roughly 14 minutes even at `d_token=32, n_blocks=2`; TabNet takes
  3-5 minutes. Week 5 end to end is on the order of 1-3 hours.
- Every run script honours `EQUIBIRTH_SMOKE=1`, which shrinks the caps so you can verify the whole
  pipeline end to end cheaply before committing to a full run. **Use it first.**

```bash
EQUIBIRTH_SMOKE=1 POLARS_MAX_THREADS=4 PYTHONPATH=src ./.venv/bin/python scripts/week5_deep_and_ensemble.py
```

### 3.5 The `rtk` wrapper: you do not need it

The plans under `docs/superpowers/` invoke the suite as `rtk proxy .venv/bin/python -m pytest`.
`rtk` was a machine-local network proxy helper on the old laptop, installed at
`~/.cargo/bin/rtk`. It is **not** a project dependency and it is **not** required: the suite was
verified green with plain `PYTHONPATH=src ./.venv/bin/python -m pytest`. Ignore the `rtk proxy`
prefix wherever the plans use it.

### 3.6 Not in the repository, and not recoverable from it

- `data/` in full (rebuildable, section 3.3).
- `reports/figures/` - sample-era PNGs, deliberately ignored as non-representative. Regenerated by
  the notebooks.
- `.venv/`, `.pytest_cache/`, `.ruff_cache/`, `.playwright-mcp/`, `.impeccable/` - all
  regenerable tooling state.
- No `.claude/`, `CLAUDE.md`, or `RTK.md` existed in this project, so there is no agent
  configuration to carry over.

---

## 4. How to regenerate everything, in order

Each week depends on the tracked output of the previous one, so run them in sequence. All are
foreground jobs.

```bash
export PYTHONPATH=src
export POLARS_MAX_THREADS=4
PY=./.venv/bin/python

# Data (section 3.3) must exist first.
$PY scripts/week1_build_full_dataset.py
$PY scripts/week1_build_data.py
$PY scripts/week2_feature_leakage_audit.py
$PY scripts/week2_experiments.py
$PY scripts/week3_baselines.py          # calibrated baselines
$PY scripts/week4_boosting_fairness.py  # Optuna tuning + first fairness audit
$PY scripts/week5_deep_and_ensemble.py  # reuses week-4 tuned params; no retuning
$PY scripts/week6_mitigation.py         # reads week5_models.json for the selected model
$PY scripts/week7_explain_decompose.py
$PY scripts/week8_robustness.py
$PY scripts/week9_transparency.py       # regenerates model_card.md + datasheet.md from the JSONs

# Dashboard bundles
$PY scripts/build_dashboard_data.py
$PY scripts/build_weeks5to9_dashboard_data.py
$PY scripts/week1_build_dashboard.py
$PY scripts/week2to4_build_dashboard.py
```

Then rebuild and execute the notebooks. Generators are pure `nbformat` writers; execution is a
separate `nbconvert` step:

```bash
for w in 1 2 3 4 5 6 7 8 9; do
  PYTHONPATH=src ./.venv/bin/python scripts/week${w}_build_notebook.py
done
PYTHONPATH=src ./.venv/bin/python scripts/week1_build_notebooks.py
PYTHONPATH=src ./.venv/bin/python scripts/week1_build_reference.py
PYTHONPATH=src ./.venv/bin/python scripts/week2_build_experiments_notebook.py

./.venv/bin/jupyter nbconvert --execute --to notebook --inplace \
  --ExecutePreprocessor.timeout=1800 notebooks/week5_01_deep_learning_and_selection.ipynb
```

### The notebook integrity gate

House style is strict: **zero execution errors and zero em dashes**, in source and in output. Run
this after every notebook execution. It exits non-zero on a violation.

```bash
.venv/bin/python - <<'EOF' notebooks/week5_01_deep_learning_and_selection.ipynb
import json, sys
nb = json.load(open(sys.argv[1]))
errs = sum(1 for c in nb['cells'] if c['cell_type'] == 'code'
           for o in c.get('outputs', []) if o.get('output_type') == 'error')
def txt(c):
    s = ''.join(c.get('source', []))
    for o in c.get('outputs', []) or []:
        v = o.get('text', ''); s += ''.join(v) if isinstance(v, list) else str(v)
        for d in (o.get('data') or {}).values():
            s += ''.join(d) if isinstance(d, list) else str(d) if isinstance(d, str) else ''
    return s
em = sum(txt(c).count('—') for c in nb['cells'])
print(f"errors={errs} emdashes={em}"); sys.exit(1 if errs or em else 0)
EOF
```

### The dashboard

```bash
PYTHONPATH=src ./.venv/bin/streamlit run src/equibirth/app/dashboard.py
```

It reads only committed aggregates, so it needs no raw data and no ML libraries. Deploy with
`requirements-app.txt`, never the full `requirements.txt`, to stay inside the free-tier build
limit.

Three guardrails are enforced by tests in `tests/test_dashboard.py` and must never regress: a
prominent "not a clinical tool" notice, no race-specific thresholds anywhere in the bundle, and no
widget that lets a user vary race to watch a risk score move.

---

## 5. What is left to do

Ordered by how much they block a final deliverable. Full reasoning for each is in `ROADMAP.md`.

1. **Symposium poster (PDF).** Called for by `plan.md` section 8 and never started. There is no
   `reports/poster/`. All the numbers it needs are already in `reports/*.json`.
2. **Three-minute demo video script.** Also called for by `plan.md` and never started.
3. **No `LICENSE` file.** The repo is public with no license, which formally means no one may
   reuse it. `plan.md` calls for a clean public repo with a license. Pick one and add it.
4. **Multiclass severity model.** Designed as a 4-class protocol (very preterm <28w, moderate
   28-31w, late preterm 32-36w, term 37+w) but deliberately not run (D45): the exact-week
   gestation column `oegest_comb` is not retained in the modeling Parquet, and recovering it means
   re-running preprocessing. Documented as a protocol in
   `reports/week9_external_context.json` under `multiclass_protocol`.
5. **Fix the Makefile, the CI trigger, and the CI install step** (section 3.2).
6. **Decide what happens to `deploy`.** Weeks 1-9 are not on the default branch, so the repo's
   front page understates the project. Options and risks are in `ROADMAP.md`.
7. **Record a dependency lock** once the 3.11 environment is green (section 3.1).

---

## 6. Conventions that must not drift

These are load-bearing. Breaking them silently invalidates the deliverables.

- **Never cite a number that is not computed live.** Every figure in a notebook, the model card,
  or the dashboard must come from a `reports/*.json` via f-string, or be phrased qualitatively.
  No hardcoded metrics in markdown cells. A number that traces back to "the plan said so" is the
  project's worst failure mode.
- **No em dashes anywhere**, in source or output. Use commas, parentheses, colons, semicolons.
- **Associational language only.** Never causal. Race is treated as a social construct and a
  marker of exposure to racism, never as a biological variable.
- **"Not a clinical tool" stays prominent** in every notebook and in the app.
- **Weeks 1-4 are frozen and canonical.** Do not retune them.
- **Leakage discipline.** The modeling matrix is pre-delivery by construction. The post-delivery
  leaky model reaching about 0.91 AUC-ROC is documented as a trap, not a result.
- **Calibration first.** Every model is isotonic-recalibrated on a held-back partition before any
  metric is reported.
- **Selection on dev_val/dev_test; `held_out_final` is read once.**
- **Commits are the user's own work.** No `Co-Authored-By`, no agent or tool attribution.
