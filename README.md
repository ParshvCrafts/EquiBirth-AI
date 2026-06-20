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

Phase 0 (Bootstrap and Spec) complete: repo scaffold, config, utilities, CI, and `SPEC.md` finalized
through two independent spec-review and critic cycles (v0.3).

Phase 1 (Acquisition and EDA) in progress. The data format and variable names are confirmed against
the real NBER CSV (FR1.1 gate): NBER serves analysis-ready per-year CSVs, so no fixed-width parsing is
needed (target variable `oegest_comb`). The ingestion package (download, manifest, per-variable
sentinel handling, target construction, race harmonization, singleton filter) and EDA helpers are
implemented and tested against a real 2023 sample. Full multi-year download and the 20+ plot EDA are
the next step. See `DECISION_LOG.md` and `FINDINGS.md`.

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

Phase 0 only requires `pytest` and `pyyaml`. Heavier dependencies are installed as later
phases need them.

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
