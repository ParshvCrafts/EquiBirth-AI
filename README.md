# EquiBirth AI

Predicting preterm birth and auditing racial equity in U.S. maternal health.

EquiBirth AI predicts preterm birth (delivery before 37 completed weeks) from U.S.
birth-certificate features and rigorously audits whether such models, and the underlying
outcomes, are equitable across race and ethnicity and SES proxies (education, payment source,
WIC). The honest thesis:
individual prediction from administrative data is modest, while the racial disparity is large
and only partly explained by measured factors. Responsible AI is the organizing narrative, not
a final checkbox.

This is an educational and research project. Nothing here is a clinical decision tool.

## Status

Weeks 1-9 are complete on the canonical full-data track: a leakage-controlled working set of
3,000,000 singleton births sampled from the full 2018-2024 NCHS/NBER natality files (about 24.9M
singletons). Ingestion, feature engineering with enforced leakage gates, calibrated baselines,
gradient boosting with Optuna, a deep-tabular benchmark (TabNet and FT-Transformer), a stacked
ensemble, a formal fairness audit with three priced mitigations, SHAP, a g-computation gap
decomposition, out-of-time robustness checks, and a responsible-AI layer (Model Card, Datasheet) are
all in place and tested. Test suite: 137 passed, 4 skipped (the skips need raw data).

**The finished work is on the `weeks-5plus-modeling-fairness-delivery` branch, not on the default
`deploy` branch.** See `HANDOFF.md` before checking anything out.

Key findings (all traceable to `reports/*.json`, summarized in `FINDINGS.md`):

- The honest pre-delivery ceiling is AUC-ROC 0.656 (XGBoost, held-out AUC-PR 0.172), matching the
  published administrative-data range. A leaky post-delivery model reaches about 0.91, which is the
  documented trap, not a result.
- Deep tabular models lost as pre-registered: TabNet AUC-PR 0.130, FT-Transformer 0.120.
- The Black-White singleton preterm gap is 4.91 pp raw and stays flat-to-widening across every
  education level (college-educated NH Black mothers exceed HS-or-less NH White mothers).
- Measured factors explain 19.2% to 43.3% of that gap depending on the covariate set. The
  unexplained residual is a lower bound, since the SES covariates are themselves products of
  structural racism.
- Calibration is trustworthy only in aggregate, never as individual risk stratification.
- Race-specific decision thresholds would cut the worst equal-opportunity gap from 0.389 to 0.173,
  but they require disparate treatment and are therefore reported analytically and never deployed.

Deliverables: the `notebooks/week1_*` through `notebooks/week9_*` storytelling series, an interactive
Streamlit equity dashboard (`src/equibirth/app/dashboard.py`), and transparency docs in `reports/`.

Notebooks `00_overview` through `10_findings` and every `scripts/phase*.py` are marked
`SUPERSEDED (sample-era)`: they were computed on a roughly 2M-row spread sample and their numbers are
not canonical.

## Project documents

- `HANDOFF.md` current state, regeneration order, and new-machine setup (start here)
- `ROADMAP.md` open, descoped, and rejected work with the reasoning
- `SPEC.md` specification
- `DECISION_LOG.md` decisions with evidence
- `FINDINGS.md` live findings and the evolving research-question list
- `plan.md`, `vision.md`, `initial_plan.md` master planning documents (verify, do not transcribe)
- `docs/superpowers/` the implementation plans and design specs actually executed

## Quickstart (development)

```bash
git checkout weeks-5plus-modeling-fairness-delivery

python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src ./.venv/bin/python -m pytest -p no:warnings
# expect: 137 passed, 4 skipped
```

Reading results, editing prose, and running the dashboard need no raw data: every headline number is
committed as JSON under `reports/`. Raw data (about 13 GB) is only needed to re-run a run script or
re-execute a notebook. See `HANDOFF.md` section 3.3.

Note: `make` targets currently assume a Windows interpreter path. Override with
`make test PY=./.venv/bin/python` until that is fixed.

## Regenerate the analysis, dashboard, and notebooks

Weeks depend on each other's tracked output, so run them in order. All are foreground jobs; use
`EQUIBIRTH_SMOKE=1` first to verify the pipeline cheaply.

```bash
export PYTHONPATH=src POLARS_MAX_THREADS=4

bash scripts/week1_download_full.sh                       # about 13 GB, resumable, hours
./.venv/bin/python scripts/week1_build_full_dataset.py    # -> data/processed/modeling_full_2018_2024.parquet
./.venv/bin/python scripts/week2_feature_leakage_audit.py
./.venv/bin/python scripts/week3_baselines.py
./.venv/bin/python scripts/week4_boosting_fairness.py     # Optuna tuning + first fairness audit
./.venv/bin/python scripts/week5_deep_and_ensemble.py     # deep benchmark, stacking, model selection
./.venv/bin/python scripts/week6_mitigation.py
./.venv/bin/python scripts/week7_explain_decompose.py
./.venv/bin/python scripts/week8_robustness.py
./.venv/bin/python scripts/week9_transparency.py          # regenerates model_card.md + datasheet.md

./.venv/bin/python scripts/build_weeks5to9_dashboard_data.py
./.venv/bin/streamlit run src/equibirth/app/dashboard.py  # educational; NOT a clinical tool
```

The full command list, including the notebook generators and the required integrity gate (zero
execution errors, zero em dashes), is in `HANDOFF.md` section 4.

## Repository layout

```
src/equibirth/   ingest, features, models, fairness, explain, eval, viz, app, utils
tests/           mirrors src/
notebooks/       week1_*..week9_* canonical; 00..10 superseded (sample-era)
scripts/         week*_* canonical run scripts and notebook generators; phase*_* superseded
reports/         model_card, datasheet, per-week JSON + MD (all tracked)
data/            raw, interim, processed, external (gitignored; populated by scripts)
```

## Data

CDC/NCHS Natality public-use files (primary), NHANES (enrichment/validation), County Health
Rankings and CDC WONDER (aggregate/policy context). Public-use natality microdata has no
geographic identifiers, so "by state" analysis uses CDC WONDER aggregates only. All datasets
are free and de-identified; no IRB required.

## Reproducibility

Fixed seeds, a single `config.yaml`, deterministic saved splits, a pinned environment, and a
mirrored test suite. The goal is one-command reproduction of every figure from a clean clone.
