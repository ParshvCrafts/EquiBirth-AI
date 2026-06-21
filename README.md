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

Phases 0-9 implemented on a leakage-controlled modeling dataset of 1,986,314 singleton births
(2019-2024). Ingestion, feature engineering with enforced leakage gates, calibrated baselines,
gradient boosting with Optuna, a CatBoost/random-forest/stacked-ensemble benchmark, a formal fairness
audit, SHAP, a g-computation decomposition, and a responsible-AI layer (Model Card, Datasheet) are all
in place and tested. The headline results are summarized in `FINDINGS.md` (F1-F16).

Key findings: the honest pre-delivery model ceiling is AUC-ROC ~0.66 (matching the published
administrative-data range), a leaky post-delivery model reaches ~0.91 (the documented trap), the
Black-White singleton preterm gap is 5.1 pp raw and stays flat-to-widening across every education
level (college-educated NH Black mothers exceed HS-or-less NH White mothers), and calibration is
trustworthy only in aggregate, not as individual risk stratification.

Deliverables: a `notebooks/` storytelling series (00-10), an interactive Streamlit equity dashboard
(`src/equibirth/app/dashboard.py`), and transparency docs in `reports/`. Run order below.

## Project documents

- `plan.md` master plan (verify, do not transcribe)
- `SPEC.md` specification (draft; pending review)
- `DECISION_LOG.md` decisions with evidence
- `FINDINGS.md` live findings and the evolving research-question list

## Quickstart (development)

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # macOS/Linux
./.venv/Scripts/python.exe -m pytest
```

## Regenerate the analysis, dashboard, and notebooks

```bash
# 1. exploration (temporal/COVID, intersectional, clustering, ceiling probe) -> reports/phase8_*
PYTHONPATH=src ./.venv/Scripts/python.exe scripts/phase8_exploration.py
# 2. model benchmark (CatBoost + random forest + stacked ensemble) -> reports/phase56_benchmark.*
PYTHONPATH=src ./.venv/Scripts/python.exe scripts/phase56_benchmark.py
# 3. dashboard data bundle (committed JSON; lets the app run without raw data)
PYTHONPATH=src ./.venv/Scripts/python.exe scripts/build_dashboard_data.py
# 4. compile the notebooks from verified artifacts
PYTHONPATH=src ./.venv/Scripts/python.exe scripts/build_notebooks.py
# 5. launch the interactive equity dashboard (educational; NOT a clinical tool)
PYTHONPATH=src ./.venv/Scripts/streamlit run src/equibirth/app/dashboard.py
```

## Repository layout

```
src/equibirth/   ingest, features, models, fairness, explain, viz, app, utils
tests/           mirrors src/
notebooks/       00..10, compiled LAST from verified scripts
reports/         model_card, datasheet, poster, figures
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
