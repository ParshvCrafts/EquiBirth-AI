# Roadmap: planned, considered, and deliberately descoped work

Written 2026-08-19 alongside `HANDOFF.md`, to make sure nothing that was planned or seriously
considered is lost when development moves to a different machine.

Read with `HANDOFF.md` (current state and setup), `DECISION_LOG.md` (the decision that closed each
item), and `FINDINGS.md` (the live numbered findings).

Every item below is in one of four states:

- **Open** - planned, not started, still wanted.
- **Descoped** - deliberately not done, with the reason recorded. Revisit only if the reason changes.
- **Partly done** - exists in the superseded sample-era track but not in the canonical full-data track.
- **Considered and rejected** - evaluated and consciously dropped.

---

## 1. Remaining deliverables from the master plan

These come from `plan.md` section 8 and `vision.md`. Weeks 1-9 of analysis are done; these are the
presentation and packaging artifacts that were never started.

### 1.1 Symposium poster (PDF) - Open

The single largest missing deliverable. `plan.md` calls for a poster graded on whether a
non-specialist understands the problem, the method, the findings, and the limits.

Nothing needs recomputing: every number is already in `reports/*.json`. The intended narrative arc,
which the notebooks already follow, is:

1. The problem and why it matters (maternal health disparity, U.S. as the worst high-income peer).
2. The honest modelling ceiling: pre-delivery AUC-ROC about 0.656, and why that is the real number.
3. The leakage trap: a post-delivery model reaches about 0.91 AUC-ROC and is meaningless.
4. The disparity: a 4.91 pp raw Black-White singleton preterm gap, flat-to-widening across every
   education level.
5. The decomposition: measured factors explain 19.2% to 43.3% of the gap, and that residual is a
   lower bound.
6. The fairness tradeoff: what each mitigation costs, and why race-specific thresholds were
   reported but never deployed.
7. Limits and the "not a clinical tool" statement.

There is no `reports/poster/` directory yet. Keep to the house style: no em dashes, every chart
captioned with its takeaway rather than its axes.

### 1.2 Three-minute demo video script - Open

Called for by `plan.md` section 8, never started. Should walk the dashboard and land the same honest
thesis: individual prediction from administrative data is modest, the disparity is large and only
partly explained.

### 1.3 `LICENSE` file - Open

The repository is public with **no license**, which formally means no one may reuse it. `plan.md`
asks for a clean public repo with a license. This is a one-file fix and a genuine blocker for
"clean public repo" as a deliverable.

### 1.4 Repository polish - Open

`plan.md` asks for a repo that reproduces every figure from a clean clone in one command. Currently
blocked by three concrete defects, all detailed in `HANDOFF.md` section 3.2: the `Makefile` points
at a Windows interpreter path, CI triggers on a `main` branch that does not exist, and CI installs
only `pytest` plus `pyyaml`, which cannot run the current suite.

---

## 2. Modelling work considered but not carried into the canonical track

### 2.1 Multiclass severity target - Descoped (D45)

A 4-class target was fully designed: very preterm (<28 weeks), moderate (28-31), late preterm
(32-36), term (37+). It was **not** run.

Reason: the exact-week gestation column `oegest_comb` is deliberately not retained in the modeling
Parquet, because carrying it would be leakage. Only the binary preterm indicator survives.
Reconstructing it means re-running the full preprocessing pipeline from the interim per-year files,
estimated at over 30 minutes of compute plus new code. The binary pipeline and the fairness audit
were judged the load-bearing deliverables.

The protocol is preserved in `reports/week9_external_context.json` under `multiclass_protocol`, and
week 9's notebook presents it as a designed-but-not-run appendix, clearly labelled.

**To revive:** surface a gestation-week column during a future preprocessing refresh, then the
protocol is directly executable. One LightGBM multiclass fit with timing-conditional features
excluded, reporting per-class AUC one-vs-rest and a confusion matrix at a chosen operating rule.
Keep the `exploratory: true` flag.

### 2.2 CatBoost in the canonical comparison - Partly done

CatBoost was benchmarked in the sample-era `scripts/phase56_benchmark.py` (D36) and clustered with
the rest of the tree field at the modest ceiling. It was **never** re-run on the canonical full-data
track: week 5 compares only `xgboost`, `lightgbm`, `tabnet`, `ft_transformer`, and `stack`.

This is a small, cheap gap. Adding CatBoost to `scripts/week5_deep_and_ensemble.py` would make the
full-data model table complete against SPEC FR7. The expected outcome is another entry inside
bootstrap noise of XGBoost, which is itself a reportable result.

### 2.3 TabPFN experiment - Descoped

D41 allowed an optional TabPFN-2.5 experiment on a size-appropriate stratified subsample, labelled
experimental. Never run; `tabpfn` is commented out in `requirements.txt`. Low priority: on this data
(weak signal, about 8.6% prevalence) the expected result is another confirmation that trees lead.

### 2.4 Custom neural network - Considered and rejected (D41)

Explicitly and permanently out of scope. No bespoke architecture will be built.

The evidence: maximum absolute Pearson correlation with the target among key numeric features is
0.131 (prior preterm); working-set prevalence is 0.0857; the published administrative-data ceiling
is roughly 0.62-0.70 AUC-ROC, which the tuned boosters already reach; the entire tree field plus
ensembles clustered within 0.008 AUC; and Grinsztajn et al. (NeurIPS 2022,
https://arxiv.org/abs/2207.08815) show gradient-boosted trees remain state of the art on tabular
data while neural nets struggle with uninformative features and irregular targets.

This prediction was then confirmed live: TabNet reached held-out AUC-PR 0.1299 and FT-Transformer
0.1201, against XGBoost's 0.1720. A hand-rolled network would add untested code plus leakage and
calibration risk for no expected gain.

### 2.5 Deep-net compute caps - Open (a known limitation, not a defect)

Deep models were trained on 30,000 rows with at most 3 epochs (D46), against 500,000 for the
boosters. The caps are disclosed everywhere the numbers appear. D46 argues larger caps would not
change the ranking, and the out-of-time and cap-sensitivity checks in week 8 support that, but the
comparison is not like-for-like on training volume and is described that way. If a machine with a
GPU becomes available, re-running the deep nets at parity would close the last honest objection to
week 5.

---

## 3. Data and external context

### 3.1 Record linkage to external datasets - Considered and rejected

Permanently out of scope, on both privacy and legitimacy grounds. Public-use birth-certificate
microdata has no geographic identifiers (post-2005), and linking external microdata to it is
neither legal nor ethical here.

### 3.2 NHANES enrichment - Descoped to directional context only (D44)

Originally planned as an enrichment and validation dataset. NHANES has no birth-outcome linkage: it
is a health and nutrition survey. It is therefore used **only** as labelled directional context on
maternal health disparities, for example hypertension prevalence by race and ethnicity from
published analyses.

Consequence: the survey-weighting dependencies in `requirements.txt` (`samplics`, `statsmodels`) are
unused. If NHANES is ever analysed properly at the microdata level, those weights become mandatory,
because unweighted NHANES estimates are biased by design.

### 3.3 State-level analysis via CDC WONDER - Descoped to published aggregates (D44)

The plan called for state-level analysis. Because the microdata has no geography, this can only come
from aggregates. The decision was to cite published figures (CDC NVSR Vol. 73 No. 1, March of Dimes
Report Card, NHANES 2017-2020) with exact URLs and access dates, rather than build a live API pull.
The URLs are reference points, not data feeds. Recorded in
`reports/week9_external_context.json` with an explicit `linkage: "none; aggregate context only"`.

**If revived:** a programmatic CDC WONDER export is acceptable only if it is aggregate-only and
small (under 1 MB), saved to `data/external/`. Check `git check-ignore data/external/` first, since
the directory is currently gitignored.

### 3.4 County Health Rankings - Open, never started

Listed in `README.md` and the plan as aggregate policy context. Never used. Same constraint as 3.3:
aggregate only, no linkage.

---

## 4. Tooling planned but never adopted

Listed so nobody assumes these are wired in. All appear in `requirements.txt`, none is imported
anywhere in `src/`, `scripts/`, or `tests/`.

| Tool | Intended for | Actual outcome |
|---|---|---|
| `aequitas` | Fairness audit reports | Never used. Fairlearn covered every need (metrics, reductions, post-processing). |
| `umap-learn`, `hdbscan` | Phase 8 unsupervised exploration | Never used. Phase 8 (D35) used KMeans plus PCA instead and found only weak structure (silhouette about 0.25). |
| `wandb` | Experiment tracking | Never used. Runs serialize to tracked JSON in `reports/`, which is simpler and reviewable in git. |
| `pytorch-lightning` | Deep-net training loops | Never used. `src/equibirth/models/deep.py` uses raw torch plus a small hand-written loop. |
| `dask[dataframe]` | Out-of-core data engineering | Never used. Polars with `POLARS_MAX_THREADS=4` and float32 stayed inside the memory budget. |
| `samplics`, `statsmodels` | NHANES survey weights | Never used, because NHANES was descoped to published aggregates (3.2). |

**These are dead weight in `requirements.txt`.** Pruning them would materially speed up a clean
install. Do it as part of the repository polish in 1.4, and keep `requirements-app.txt` slim
regardless, since the Streamlit free tier depends on it.

---

## 5. Repository and delivery

### 5.1 What to do about the `deploy` branch - Open decision

The situation: `deploy` is the GitHub default branch and drives the live Streamlit deployment, but
it contains only sample-era work. All of weeks 1-9 sits on
`weeks-5plus-modeling-fairness-delivery`. A visitor to the repo's front page sees the superseded
project.

Deliberately left unresolved, because the spec puts pushing and merging in the user's hands and
because `deploy` is wired to a live deployment.

Options, with the risk of each:

1. **Leave it.** Zero risk to the live app. The front page keeps understating the project.
2. **Open a PR from `weeks-5plus-modeling-fairness-delivery` into `deploy`.** Makes the work
   visible and reviewable without merging. Low risk. Probably the right next step.
3. **Merge.** Best front page. Real risk: `deploy` deliberately carries the slim
   `requirements-app.txt` for the Streamlit free tier, and the full branch carries the heavy
   `requirements.txt`. Verify the deployment still builds before merging, not after.
4. **Change the default branch to the work branch.** Cheap and honest, but check whether the
   Streamlit deployment is pinned to `deploy` by name first, or the live app breaks.

### 5.2 Dependency lock - Open

`requirements.txt` pins floors, not exact versions, so a fresh install will not necessarily
reproduce the recorded numbers. Capture `pip freeze > requirements-lock.txt` once the new Python
3.11 environment is verified green. See `HANDOFF.md` section 3.1.

### 5.3 Python version mismatch - Open

The old `.venv` ran Python 3.9.6 while `pyproject.toml` declares `>=3.11` and ruff/mypy target
`py311`. Rebuild on 3.11 and resolve the disagreement rather than papering over it.

---

## 6. Standing obligations

These do not end with a deliverable.

- **Annual re-validation.** The model card commits to re-validating on each new NCHS release. The
  per-year drift table in `reports/week8_robustness.json` is the trigger evidence: if calibration
  or discrimination moves materially in a new year, the model is re-fit and the card is updated.
- **Monitoring over mitigation.** D43's position is that the deployed artifact carries a single
  universal threshold, and that the honest recommendation is monitoring plus upstream structural
  intervention, not race-specific decision rules. Any future work that touches thresholds has to
  engage with that argument rather than quietly reverse it.
- **The dashboard guardrails are permanent.** No race-specific thresholds in the bundle, no widget
  that varies race to move a risk score, and a prominent "not a clinical tool" notice. Enforced by
  `tests/test_dashboard.py`; treat a failure there as a release blocker, never as a test to relax.
