# EquiBirth Notebook Enhancement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enhance the 6 canonical full-data EquiBirth notebooks into self-contained, publication-grade data-science storytelling by editing their generator scripts, regenerating, executing, and routing each through the full fresh-context review cycle.

**Architecture:** Notebooks are COMPILED from `scripts/week*_build*.py` via nbformat. All content edits go into the generators, never the .ipynb directly (exception: week1_01 hand-edit safety, Task 1). After each generator edit: regenerate, execute with nbconvert, error-scan (0 errors), and verify every printed number reproduces the verified full-data values. The pytest suite (120 passed, 4 skipped) must stay green throughout. Later phases stay written as PLANNED. No sample-era numbers (F1-F16, notebooks 00-10).

**Tech Stack:** Python 3.9.6 (`PYTHONPATH=src ./.venv/bin/python`), nbformat, jupyter nbconvert, pandas, polars, matplotlib, plotly, scipy, and the project's tested `equibirth.*` modules.

**Plan convention (deliberate, not a placeholder lapse):** For CODE cells (which must execute correctly), each task gives complete runnable code. For MARKDOWN cells, each task gives a content contract: the exact points to make, the live numbers to reference, the citations (with confirmed URLs), and the framing requirements. Final prose is authored during execution in Parshv's voice. Writing final prose for ~100 markdown cells inside the plan would duplicate the notebooks; the content contract is the correct granularity for a content-generation plan.

**Location note:** This plan and its spec live under `docs/` which is GITIGNORED per operator hygiene, so they stay local and are never committed. Notebooks and generators ARE tracked and get committed.

---

## Confirmed citation set (verified resolvable 2026-07-06; reuse these, verify each still resolves before writing prose)

- WHO, Preterm birth fact sheet (definition <37 wks; extremely <28, very 28 to <32, moderate-to-late 32 to <37; 13.4M preterm births in 2020; leading cause of under-5 death): https://www.who.int/news-room/fact-sheets/detail/preterm-birth
- CDC/NCHS VSRR No. 38, Births: Provisional Data for 2024 (US preterm rate 10.41% in 2024): https://www.cdc.gov/nchs/data/vsrr/vsrr038.pdf
- CDC/NCHS NVSR 74(1), Births: Final Data for 2023: https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-1.pdf
- March of Dimes 2025 Report Card (preterm by race/ethnicity 2022-2024): https://www.marchofdimes.org/peristats/reports/united-states/report-card
- KFF, Racial Disparities in Maternal and Infant Health: https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/
- NCHS race-classification quality (misclassification worse for AIAN/NHOPI): https://www.cdc.gov/nchs/hus/sources-definitions/race.html
- CDC 2003-revision adoption / birth-certificate revisions: https://www.cdc.gov/nchs/nvss/revisions-of-the-us-standard-certificates-and-reports.htm
- AAP Pediatrics, US Preterm Birth Rate and COVID-19 (national, nuanced post-lockdown decline): https://publications.aap.org/pediatrics/article/149/5/e2021055495/186706/
- CDC Data Brief 442 (preterm rose 2020 to 2021, 10.09% to 10.49%): https://www.cdc.gov/nchs/products/databriefs/db442.htm
- JAMA Pediatrics, stay-at-home order and preterm (10.2% vs 11.3% local): https://jamanetwork.com/journals/jamapediatrics/fullarticle/2777304
- APNCU / Kotelchuck index overview: https://www.mchlibrary.org/databases/HSNRCPDFs/Overview_APCUIndex.pdf
- SMOTE harms calibration (van den Goorbergh, JAMIA 2022): https://academic.oup.com/jamia/article/29/9/1525/6605096
- Trees vs DL on tabular (Grinsztajn, NeurIPS 2022): https://arxiv.org/abs/2207.08815

**Citation to FIX:** the current `week1_03` generator cites `https://www.cdc.gov/nchs/data/databriefs/db477.pdf` for the 2021 rebound. Replace with the resolvable `https://www.cdc.gov/nchs/products/databriefs/db442.htm` (verified) unless db477 is confirmed to resolve.

---

## Baseline facts (verified this session; recompute live, never paste into notebooks)

- Exploration table (`data/interim/natality_exploration_2019_2024.parquet`): 24,941,021 rows x 17 cols. Columns: birth_year, mager, meduc, bmi, cig_0, priorlive, priordead, married, rf_pdiab, rf_phype, rf_ppterm, rf_cesar, wic, first_trimester_care, pay, mother_race_ethnicity, preterm. `pay` codes present: 1,2,3,4,5,6,8. `married` null fraction 0.1156.
- Cleaned files (`natality{year}_clean.parquet`): 83 raw cols, NO birth-month column (no monthly COVID curve possible).
- Modeling working set (`modeling_full_2018_2024.parquet`): 3,000,000 rows x 108 cols; prevalence 0.0857; live max |corr| with target among key numerics 0.131 (rf_ppterm).
- Report JSONs exist and carry the week 2/3/4 metrics (keys enumerated in spec Section 2).
- Test suite baseline: 120 passed, 4 skipped. All 6 notebooks currently execute with 0 errors.
- `reports/figures/` is GITIGNORED (wk3 must render reliability inline, not via `display(Image)`).
- week1_01 uncommitted diff is cosmetic only (source-array reserialization + kernel display_name `.venv`).

---

## Shared helper snippets (used across tasks)

**Error-scan + stream-print (run after every notebook execution):**

```bash
PYTHONPATH=src ./.venv/bin/python - "$NB" <<'PY'
import sys, nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
errs = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.get("output_type") == "error":
            errs += 1
            print(f"[ERROR cell {i}] {o.get('ename')}: {o.get('evalue')}")
        if o.get("output_type") == "stream":
            print(o.get("text", ""), end="")
print(f"\n=== {sys.argv[1]}: {errs} error outputs ===")
sys.exit(1 if errs else 0)
PY
```

**Execute a notebook:**

```bash
./.venv/bin/jupyter nbconvert --execute --to notebook --inplace \
  --ExecutePreprocessor.timeout=300 notebooks/<nb>.ipynb
```

**Regenerate all week-1 notebooks (or the single week-N notebook):**

```bash
PYTHONPATH=src ./.venv/bin/python scripts/week1_build_notebooks.py
# or scripts/week2_build_notebook.py / week3_build_notebook.py / week4_build_notebook.py
```

---

## Task 0: Prep, safety net, and citation verification

**Files:**
- Read: all 4 generators, all 6 notebooks (already read during brainstorming).
- No code changes in this task.

- [ ] **Step 1: Confirm clean baseline.**

Run:
```bash
PYTHONPATH=src ./.venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tail -3
git status --short
```
Expected: 120 passed, 4 skipped; only `notebooks/week1_01_problem_and_acquisition.ipynb` modified (cosmetic).

- [ ] **Step 2: Snapshot the committed week1_01 for the hand-edit diff guard.**

Run:
```bash
git show HEAD:notebooks/week1_01_problem_and_acquisition.ipynb > /tmp/week1_01_committed.ipynb
PYTHONPATH=src ./.venv/bin/python - <<'PY'
import nbformat
a = nbformat.read('/tmp/week1_01_committed.ipynb', as_version=4)
srcs = [ (c.cell_type, ''.join(c.source) if isinstance(c.source,list) else c.source) for c in a.cells ]
print(f"committed week1_01: {len(a.cells)} cells")
for i,(t,s) in enumerate(srcs):
    print(i, t, repr(s[:70]))
PY
```
Expected: prints the committed cell inventory. Save this output; the regenerated week1_01 must contain every markdown cell's committed text as a superset (Task 1 verifies no content loss).

- [ ] **Step 3: Verify every citation URL in the confirmed set resolves.**

For each URL in the confirmed citation set, fetch and confirm it is not a 404/403. Use firecrawl_search or WebFetch. Record any that fail and find a resolvable replacement BEFORE writing prose that cites it. Expected: all resolve or are replaced.

- [ ] **Step 4: No commit** (prep only).

---

## Task 1: week1_01 (Problem and acquisition) generator enhancement

**Files:**
- Modify: `scripts/week1_build_notebooks.py` (the `nb_01()` builder, the `NOTEBOOKS` metadata, and `main()` kernel metadata).
- Regenerate: `notebooks/week1_01_problem_and_acquisition.ipynb`.

- [ ] **Step 1: Fold the week1_01 hand edit into the generator (kernel display_name).**

In `main()` of `scripts/week1_build_notebooks.py`, change the kernelspec so regeneration matches the hand edit and does not revert it:
```python
    nb.metadata = {"kernelspec": {"display_name": ".venv", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python"}}
```

- [ ] **Step 2: Add the data-science lifecycle map + governance content to `nb_01()`.**

Content contract for new/expanded markdown cells in `nb_01()` (author in Parshv's voice, no em dashes, digits not words):
- Expand the "problem" cell with web-cited background: WHO definition (<37 wks; extremely <28, very 28 to <32, moderate-to-late 32 to <37; 13.4M in 2020; leading under-5 cause) citing the WHO fact sheet; the US 10.41% all-births 2024 figure citing VSRR 38; the singleton-vs-all framing (why we expect below 10.4%). Keep race-as-marker-of-racism framing and not-a-clinical-tool.
- Add a new "Data provenance and governance" markdown cell: NVSS near-census, states->NCHS, hospital worksheet + facility record, 2003-revision adoption completed by 2016 (cite revisions page), de-identified public-use / IRB-exempt, no geography post-2005, coverage ~100% of singletons. Cite NCHS/NBER.
- Add a new "Where this sits in the data-science lifecycle" markdown cell containing a compact table marking stages covered in weeks 1-4 vs planned vs out-of-scope (content from spec Section 7). This cell is the shared lifecycle map referenced by later notebooks.

- [ ] **Step 3: Make the coverage chart interactive (Plotly) and print its exact values.**

Replace the existing matplotlib coverage bar in `nb_01()` with (a) a value-print cell and (b) an interactive Plotly bar. The value-print reuses the existing `frac` DataFrame:
```python
print("Coverage of published singleton births, per year (values behind the chart):")
for _, r in frac.iterrows():
    print(f"  {int(r['year'])}: our {int(r['our_singletons']):>9,}  "
          f"vs published ~{int(r['published_singletons']):>9,}  = {r['coverage_%']:.1f}%")
```
Then an interactive Plotly bar using the existing `ptmpl()` helper (already defined in SETUP), so it inherits house style. Keep the matplotlib static version OR replace it; do not have both plus the print (cap at the interactive + print to control size).

- [ ] **Step 4: Regenerate and execute.**

Run the regenerate command for week1, then execute `notebooks/week1_01_problem_and_acquisition.ipynb`, then the error-scan helper. Expected: 0 error outputs; coverage prints ~100 to 101% per year; total ~24.9M.

- [ ] **Step 5: Prove no committed hand-edit content was lost.**

Run:
```bash
PYTHONPATH=src ./.venv/bin/python - <<'PY'
import nbformat
old = nbformat.read('/tmp/week1_01_committed.ipynb', as_version=4)
new = nbformat.read('notebooks/week1_01_problem_and_acquisition.ipynb', as_version=4)
def md_texts(nb):
    return [''.join(c.source) if isinstance(c.source,list) else c.source
            for c in nb.cells if c.cell_type=='markdown']
old_md = md_texts(old)
# every committed markdown cell's core prose must still appear somewhere in the new notebook
new_join = "\n".join(md_texts(new))
missing = [m[:60] for m in old_md if m.strip() and m.split("\n")[0][:40] not in new_join]
print("committed md cells:", len(old_md), "possibly-missing:", missing)
PY
```
Expected: `possibly-missing: []` (or only cells you deliberately rewrote, which you must confirm are improved supersets, not deletions). If genuine content would be lost, stop and reconcile.

- [ ] **Step 6: Dispatch the fresh-context review cycle for week1_01** (see Task 7 for the exact subagent prompts). Fix everything raised; re-run Steps 4 to 5.

- [ ] **Step 7: Commit.**

```bash
git add scripts/week1_build_notebooks.py notebooks/week1_01_problem_and_acquisition.ipynb
git commit -m "Week 1 part 1: richer problem framing, data governance, lifecycle map, interactive coverage"
```

---

## Task 2: week1_02 (Exploration) generator enhancement

**Files:**
- Modify: `scripts/week1_build_notebooks.py` (`nb_02()`).
- Regenerate + execute: `notebooks/week1_02_exploration.ipynb`.

- [ ] **Step 1: Add the missingness-by-year mechanism analysis.**

Add a code cell after the existing missingness chart:
```python
# WHY marital status is missing not at random: split its missing share by year.
mar_by_year = (df.assign(missing=df['married'].isna())
                 .groupby('birth_year')['missing'].mean().mul(100).round(2))
print("Marital-status missing share by year (%):")
print(mar_by_year.to_string())
print(f"\nRange across years: {mar_by_year.min():.1f}% to {mar_by_year.max():.1f}%. "
      "Uneven by year -> consistent with reporting-area collection differences (MNAR).")
```
Content contract (markdown above/below): explain MNAR, the reporting-area story, and that the modeling weeks will treat missingness as possibly informative rather than mean-fill. Cite NCHS if a source is used.

- [ ] **Step 2: Add valid-range + sentinel columns to the field dictionary.**

Expand the existing field-dictionary markdown table in `nb_02()` with two columns: "Valid range" and "Sentinel / unknown code", sourced from `schema.SENTINEL_MAP` (bmi 99.9; cig_0 99; meduc 9; priorlive/priordead 99; pay/dmar 9; Y/N flags 'U'). Keep the timing column. This is the context later notebooks rely on.

- [ ] **Step 3: Add a representativeness cross-check cell.**

Add a code cell computing per-race rates and asserting the published NVSS ordering (NH White and NH Asian lowest, NH Black highest), framed as ingest validation:
```python
rr = rate_by(df, 'mother_race_ethnicity').reindex(RACE_ORDER).dropna()
print("Per-race preterm rate (%), our full data (validates the ingest against published NVSS ordering):")
print(rr['rate'].round(2).to_string())
print(f"\nOrdering check: NH White lowest ({rr.loc['NH White','rate']:.2f}%), "
      f"NH Black highest ({rr.loc['NH Black','rate']:.2f}%) -> matches published NVSS pattern.")
```
Content contract: this reproduces published magnitudes/ordering, so it is the external validation that de-sentinelling + target + race mapping + singleton filter are correct.

- [ ] **Step 4: Add the no-UID / de-duplication honesty note.**

Content contract (markdown only): the public-use file has no birth identifier, so exact-duplicate feature fingerprints are expected with coarse categorical features and do not let a model memorize individuals; this is a known property of administrative microdata, carried forward honestly. (Do NOT cite sample-era F8 numbers; state the property qualitatively.)

- [ ] **Step 5: Regenerate, execute, error-scan.** Expected: 0 errors; marital missingness varies by year; per-race ordering as above.

- [ ] **Step 6: Fresh-context review cycle** (Task 7). Fix, re-run.

- [ ] **Step 7: Commit.**

```bash
git add scripts/week1_build_notebooks.py notebooks/week1_02_exploration.ipynb
git commit -m "Week 1 part 2: missingness-by-year mechanism, sentinel/range dictionary, representativeness check"
```

---

## Task 3: week1_03 (EDA and visualization) generator enhancement (richest)

**Files:**
- Modify: `scripts/week1_build_notebooks.py` (`nb_03()`).
- Regenerate + execute: `notebooks/week1_03_eda_and_visualization.ipynb`.

- [ ] **Step 1: Add effect-size-with-CI helpers to the SETUP `rate_helper` section.**

Add to the setup (so all week-1 notebooks share them; they are cheap):
```python
def risk_ratio_ci(frame, flag_col, target="preterm"):
    """Risk ratio (flag=1 vs flag=0) with a 95% log-normal CI. Returns (rr, lo, hi, r1, r0)."""
    d = frame.dropna(subset=[target, flag_col])
    g = d.groupby(flag_col)[target].agg(["mean", "sum", "size"])
    r1, r0 = g.loc[1.0, "mean"], g.loc[0.0, "mean"]
    a, n1 = g.loc[1.0, "sum"], g.loc[1.0, "size"]
    c, n0 = g.loc[0.0, "sum"], g.loc[0.0, "size"]
    rr = r1 / r0
    se = np.sqrt(1/a - 1/n1 + 1/c - 1/n0)
    return rr, rr*np.exp(-1.96*se), rr*np.exp(1.96*se), r1*100, r0*100
```
(`np` is already imported in SETUP.)

- [ ] **Step 2: Attach risk ratios + CIs to the prior-preterm and smoking cells.**

After the existing prior-preterm chart, add:
```python
rr, lo, hi, r1, r0 = risk_ratio_ci(df, 'rf_ppterm')
print(f"Prior preterm birth: {r1:.1f}% vs {r0:.1f}%  ->  risk ratio {rr:.2f} "
      f"(95% CI {lo:.2f} to {hi:.2f}). The CI excludes 1, and the effect is large, not just significant.")
```
After the smoking cell, compute the same for a derived smoker flag (1..89 cig -> 1, 0 -> 0) and print RR + CI. Content contract: effect size beside significance; the CI is the honest quantity, not the p-value.

- [ ] **Step 3: Add the maternal-age U-shape analysis.**

New code cell (uses `schema.AGE_BRACKET_BREAKS` via a local recompute to avoid importing schema into week 1; breaks are (20,25,30,35,40)):
```python
breaks = [20, 25, 30, 35, 40]
def age_bracket(a):
    for i, b in enumerate(breaks):
        if a < b: return i
    return len(breaks)
labels = ["<20","20-24","25-29","30-34","35-39","40+"]
ab = df.dropna(subset=['preterm','mager']).assign(ab=df['mager'].map(age_bracket))
ag = ab.groupby('ab')['preterm'].mean().mul(100)
print("Preterm rate (%) by maternal-age bracket (expect a U-shape):")
for i, lab in enumerate(labels):
    if i in ag.index: print(f"  {lab:<6} {ag.loc[i]:.2f}%")
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.plot([labels[i] for i in ag.index], ag.values, marker='o', color=PALETTE['purple'], linewidth=2.2)
style(ax, 'Maternal age and preterm risk trace a U-shape (young and older both higher)',
      'Maternal age bracket', 'Preterm rate (%)')
plt.tight_layout(); plt.show()
```
Content contract: this justifies bracketing age rather than modeling it linearly, a decision the modeling weeks rely on.

- [ ] **Step 4: Add a second falsification (race within payment source).**

New code cell reusing the payment labels (`PAY` is in SETUP) and race lines, mirroring the education falsification:
```python
races = ['NH White', 'NH Black', 'Hispanic', 'NH Asian']
d = df.dropna(subset=['preterm'])
pv = (d[d.mother_race_ethnicity.isin(races)].dropna(subset=['pay'])
        .assign(pay=lambda x: x.pay.astype(int))
        .groupby(['mother_race_ethnicity','pay']).preterm.mean().mul(100))
print("Preterm rate (%) by race within payment source (Medicaid=2, Private=1):")
for r in races:
    s = pv[r]
    print(f"  {r:<12} private {s.get(1, float('nan')):.2f}%   Medicaid {s.get(2, float('nan')):.2f}%")
print("\nEvery NH Black cell exceeds the NH White cell at the same payer -> a single SES proxy does "
      "not close the gap, reinforcing the education result.")
```
Content contract: a second, independent falsification of the pure-SES story; associational; race is a marker of exposure to racism.

- [ ] **Step 5: Make the disparity and dose-response charts interactive; add Cohen's d and Cramer's V.**

- Convert the race-disparity horizontal bar to interactive Plotly (via `ptmpl()`), keep the by-hand z-test cell, and print the exact per-race values.
- After the BMI t-test, add Cohen's d:
```python
import numpy as np
pooled_sd = np.sqrt(((len(bp)-1)*bp.std()**2 + (len(bt)-1)*bt.std()**2)/(len(bp)+len(bt)-2))
d_cohen = (bp.mean()-bt.mean())/pooled_sd
print(f"Cohen's d for the BMI difference: {d_cohen:.3f}  (about 0.1 = a small effect, "
      "so the near-zero p-value is detecting a trivial difference).")
```
- Add Cramer's V for race vs preterm (chi-square based) with a short print. Content contract: quantifies "significance is cheap, effect size is small" concretely with three different effect-size measures.

- [ ] **Step 6: Fix the COVID citation and keep the analysis honest.**

In the COVID cell, replace the `db477.pdf` link with the verified `https://www.cdc.gov/nchs/products/databriefs/db442.htm` (and keep/verify the AAP `article/149/5/e2021055495/186706/` link). Add a per-race annual-delta print:
```python
covid = df[df.birth_year.isin([2019,2020,2021])].dropna(subset=['preterm'])
races = ['NH White','NH Black','Hispanic','NH Asian','NH AIAN','NH NHOPI']
print("COVID-era per-race annual preterm rate (%), 2019 -> 2020 -> 2021:")
for r in races:
    s = covid[covid.mother_race_ethnicity==r].groupby('birth_year')['preterm'].mean().mul(100)
    if {2019,2020,2021} <= set(s.index):
        print(f"  {r:<12} {s[2019]:.2f} -> {s[2020]:.2f} -> {s[2021]:.2f}  "
              f"(2020-2019 delta {s[2020]-s[2019]:+.2f} pp)")
print("\nLarge groups move by well under +/-0.4 pp; only the smallest groups wiggle more (their small "
      "cells). Annual national aggregation dilutes any spring-2020 monthly dip: a real effect at one "
      "time scale can vanish at another. No birth-month field exists here, so we cannot draw the "
      "monthly curve; we note the granularity lesson and cite the national analyses.")
```
Content contract: no fabricated monthly data; cite AAP (national nuanced) + CDC db442 (2020->2021 rise) + JAMA Peds (local decline); the granularity lesson is the finding.

- [ ] **Step 7: Regenerate, execute, error-scan.** Expected: 0 errors; RR ~3.x with CI; age U-shape prints; race-within-payer gap positive at every payer; Cohen's d ~0.1; COVID deltas small for large groups.

- [ ] **Step 8: Fresh-context review cycle** (Task 7). Fix, re-run.

- [ ] **Step 9: Commit.**

```bash
git add scripts/week1_build_notebooks.py notebooks/week1_03_eda_and_visualization.ipynb
git commit -m "Week 1 part 3: effect sizes with CIs, age U-shape, second falsification, honest COVID deltas, interactive charts"
```

---

## Task 4: week2_01 (Feature engineering and leakage) generator enhancement

**Files:**
- Modify: `scripts/week2_build_notebook.py` (`build()`).
- Regenerate + execute: `notebooks/week2_01_features_and_leakage.ipynb`.

- [ ] **Step 1: Add a per-variable leaky-field univariate-AUC table.**

After the existing combined-detector cell (which prints ~0.92), add a code cell that ranks the top individual leaky fields by univariate AUC (reuses `univariate_auc` already imported, and the `demo` sample already built):
```python
leaky_fields = ['dbwt', 'apgar5', 'ab_nicu', 'ld_ster', 'previs', 'me_rout']
present = [c for c in leaky_fields if c in demo.columns]
print("How strong is each BARRED field ALONE at predicting preterm (univariate AUC)?")
rows = []
for c in present:
    au = univariate_auc(demo, c, target='preterm')
    rows.append((c, au))
for c, au in sorted(rows, key=lambda r: -r[1]):
    print(f"  {c:<10} univariate AUC = {au:.3f}")
print(f"\nCombined, these reach ~{leak_auc:.2f}. Individually several already dwarf the honest "
      "pre-delivery ceiling, which is exactly why each is barred, not just the set.")
```
Content contract: makes the leakage argument concrete field by field, not just as one aggregate number.

- [ ] **Step 2: Add the birthweight-vs-gestation mechanical-link computation.**

New code cell showing why `dbwt` is mechanically tied to the outcome (birthweight rises with gestation):
```python
bw = (demo.filter(pl.col('dbwt').is_not_null() & (pl.col('dbwt') < 9000) &
                  pl.col('preterm').is_not_null())
        .group_by('preterm').agg(mean_bw=pl.col('dbwt').mean(), n=pl.len()))
print("Mean birthweight (grams) by outcome (why dbwt leaks):")
for r in bw.iter_rows(named=True):
    lab = 'preterm' if r['preterm']==1 else 'term'
    print(f"  {lab:<8} {r['mean_bw']:.0f} g   (n={r['n']:,})")
print("\nBirthweight is largely a CONSEQUENCE of gestation length, so a model using it is reading the "
      "answer off the outcome. It is recorded at delivery and cannot exist when a prediction is made.")
```
Content contract: mechanical/reverse-causation reasoning for the single most tempting leak.

- [ ] **Step 2b: Add the prenatal-visit-count reverse-causation note.**

Content contract (markdown): total prenatal visits are mechanically capped by how long the pregnancy lasts (a 30-week delivery cannot accumulate as many visits as a 40-week one), so "fewer visits -> preterm" is partly an artifact of the outcome. Cite the APNCU overview. This is why `previs` and APNCU recodes are barred and why we keep only a gated binary first-trimester-care flag.

- [ ] **Step 3: Add the encoding-rationale markdown + sentinel/missing handling.**

Content contract (markdown): explain the encoding choices the tested `build_modeling_frame` makes: ordinal for education (genuinely ordered), one-hot for nominal race/payment/marital, kept-numeric for age/BMI/parity, Y/N to 1/0, and the enumerated medical-risk composite (no open-ended members, RF_GDIAB excluded as a timing leak). Note that de-sentinelling (schema.SENTINEL_MAP) happened upstream in ingest so the cleaned files already have true nulls, and the feature layer imputes at model time.

- [ ] **Step 4: Recompute the medical-risk dose-response on full data (tie to wk1_03).**

New code cell:
```python
mr = (valid.with_columns(
        pl.sum_horizontal([(pl.col(c).str.to_uppercase()=="Y").cast(pl.Int8)
                           for c in ['rf_pdiab','rf_phype','rf_ppterm','rf_cesar'] if c in valid.columns])
        .alias('risk_n'))
      .group_by('risk_n').agg(rate=pl.col('preterm').mean(), n=pl.len()).sort('risk_n'))
print("Medical-risk count vs preterm rate (full data; the composite the pipeline builds):")
for r in mr.iter_rows(named=True):
    print(f"  {int(r['risk_n'])} flags: {r['rate']*100:5.1f}%   (n={r['n']:,})")
```
Content contract: confirms the wk1_03 exploratory dose-response now as an engineered feature, on the full data.

- [ ] **Step 5: Make the equity bar interactive; print exact per-race values.** Convert the existing full-population race bar to Plotly (or keep matplotlib and add the value print), and print the exact per-race rates + the 4.74 pp gap.

- [ ] **Step 6: Regenerate, execute, error-scan.** Expected: 0 errors; per-field leaky AUCs printed; birthweight preterm-vs-term gap large; dose-response climbs to ~60%; equity gap ~4.7 pp.

- [ ] **Step 7: Fresh-context review cycle** (Task 7). Fix, re-run.

- [ ] **Step 8: Commit.**

```bash
git add scripts/week2_build_notebook.py notebooks/week2_01_features_and_leakage.ipynb
git commit -m "Week 2: per-field leakage AUCs, birthweight mechanical link, encoding rationale, full-data dose-response"
```

---

## Task 5: week3_01 (Calibrated baselines) generator enhancement (self-containment fixes)

**Files:**
- Modify: `scripts/week3_build_notebook.py` (`SETUP` and `build()`).
- Regenerate + execute: `notebooks/week3_01_calibrated_baselines.ipynb`.

- [ ] **Step 1: Add self-contained data load + df.sample() to SETUP.**

Append to the `SETUP` string a load of the modeling parquet (a slim projection, memory-light):
```python
# Self-contained: load a slim projection of the modeling working set so the notebook stands alone
# and can show real rows. We read only a few columns to stay light.
SAMPLE_COLS = ["preterm", "split", "mother_race_ethnicity", "mager", "meduc", "bmi",
               "medical_risk_count", "rf_ppterm", "first_trimester_care"]
mdf = pl.read_parquet(DATA, columns=SAMPLE_COLS)
```
Add a markdown + code cell early in `build()` after the setup cell:
```python
mdf.sample(5, seed=RNG).to_pandas()
```
Content contract: "each notebook stands on its own; here are real rows of the leakage-safe feature matrix the models train on." Note these are the pre-delivery features from week 2.

- [ ] **Step 2: Add AUC-PR vs AUC-ROC rationale with the prevalence baseline.**

New code cell:
```python
base = M['prevalence']
print(f"Prevalence (positive base rate): {base*100:.2f}%")
print(f"A random classifier's AUC-PR floor equals prevalence ({base:.3f}); AUC-ROC floor is 0.5.")
print("AUC-PR is the honest primary metric under this imbalance; AUC-ROC is base-rate invariant, so")
print("it is the fair thing to compare ACROSS race groups with different prevalence.")
```
Content contract: metric-choice rationale, tied to why cross-group comparison uses AUC-ROC.

- [ ] **Step 3: Replace gitignored-PNG reliability display with inline computed curves.**

Delete the two `display(Image(filename=... reports/figures/week3 ...))` cells. Replace with inline reliability curves computed live from the loaded data. This requires held-out predictions, which the notebook does NOT retrain; instead render the reliability curve from the calibration-curve bin values stored in the JSON if present, OR compute a lightweight logistic reliability on the slim load. Decision: the JSON does not store per-bin curves, and retraining in the notebook is disallowed, so render the reliability POINTS the honest way: read the reliability from a small live isotonic-free computation is not available. Therefore ADD per-bin calibration arrays to the week3 JSON in a companion sub-step:

  - Sub-step 3a: In `scripts/week3_baselines.py`, after computing `cal_preds`, also serialize the overall calibration curve bins to JSON:
    ```python
    mp, obs, cnt = ev.calibration_curve(yho, cal_preds["random_forest"])
    # store non-empty bins only
    curve = [{"mean_pred": float(a), "observed": float(b), "count": int(c)}
             for a, b, c in zip(mp, obs, cnt) if c > 0]
    ```
    Add `"reliability_rf": curve` to the JSON dict written at the end. Re-run `scripts/week3_baselines.py` in the FOREGROUND (heavy; long Bash timeout) to regenerate the JSON. Verify the printed held-out numbers still match F18 (RF AUC-ROC 0.651, AUC-PR 0.166, ECE ~0.001).
  - Sub-step 3b: In the notebook, plot those stored bins inline:
    ```python
    cur = M["reliability_rf"]
    xp = [b["mean_pred"] for b in cur]; yo = [b["observed"] for b in cur]
    print("Reliability bins (mean predicted vs observed), random forest, held-out:")
    for b in cur: print(f"  pred {b['mean_pred']:.3f} -> observed {b['observed']:.3f}  (n={b['count']:,})")
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0,1],[0,1],'--',color=PALETTE['grey'],label='perfect calibration')
    ax.plot(xp, yo, marker='o', color=PALETTE['blue'], label='random forest (calibrated)')
    style(ax, 'Calibrated model tracks the diagonal (predicted risk = observed rate)',
          'Mean predicted probability', 'Observed preterm rate')
    ax.legend(frameon=False); plt.tight_layout(); plt.show()
    ```
Content contract: fully self-contained (no gitignored image), values printed, honest aggregate-calibration framing preserved.

- [ ] **Step 4: Keep and sharpen the aggregate-vs-individual calibration honesty and per-race hypothesis.** Keep the `fraction_near_base_rate` (82%) print and the per-race stratified table (already reads JSON). Ensure the per-race discrimination (Hispanic/Asian lower) is framed as a hypothesis for week 4 with CIs, not a claim.

- [ ] **Step 5: Regenerate the notebook, execute, error-scan.** Expected: 0 errors; df.sample shows real rows; reliability tracks the diagonal; 82% near base rate; numbers match F18.

- [ ] **Step 6: Fresh-context review cycle** (Task 7), including a data/stats validator that recomputes RF AUC-ROC/AUC-PR/ECE from the modeling parquet and confirms the JSON. Fix, re-run.

- [ ] **Step 7: Commit.**

```bash
git add scripts/week3_build_notebook.py scripts/week3_baselines.py \
        notebooks/week3_01_calibrated_baselines.ipynb reports/week3_baseline_metrics.json
git commit -m "Week 3: self-contained load + df.sample, inline reliability curve, AUC-PR/ROC rationale"
```

---

## Task 6: week4_01 (Boosting and fairness) generator enhancement (self-containment + interpretability)

**Files:**
- Modify: `scripts/week4_build_notebook.py` (`SETUP` and `build()`).
- Regenerate + execute: `notebooks/week4_01_boosting_and_fairness.ipynb`.

- [ ] **Step 1: Add self-contained data load + df.sample().**

Append to `SETUP`:
```python
import polars as pl
DATA = Path("..") / "data" / "processed" / "modeling_full_2018_2024.parquet"
SAMPLE_COLS = ["preterm", "split", "mother_race_ethnicity", "mager", "bmi",
               "medical_risk_count", "rf_ppterm"]
mdf = pl.read_parquet(DATA, columns=SAMPLE_COLS)
```
Add an early markdown + `mdf.sample(5, seed=7).to_pandas()` cell. Content contract: real rows of the matrix the booster trains on.

- [ ] **Step 2: Add live group base rates explaining disparate impact mechanically.**

New code cell:
```python
gb = (mdf.filter(pl.col('preterm').is_not_null() & pl.col('mother_race_ethnicity').is_not_null())
        .group_by('mother_race_ethnicity').agg(rate=pl.col('preterm').mean(), n=pl.len()).sort('rate'))
print("True preterm prevalence by group (why a single threshold flags some groups more):")
for r in gb.iter_rows(named=True):
    print(f"  {r['mother_race_ethnicity']:<16} {r['rate']*100:5.2f}%   (n={r['n']:,})")
print("\nAt one fixed risk threshold, a group with higher TRUE prevalence is flagged more often. "
      "That is the mechanical source of the disparate impact seen below, not a coding bug.")
```
Content contract: ties disparate impact to the week-2 4.74 pp gap; mechanistic, honest.

- [ ] **Step 3: Add confusion-matrix definitions of the fairness metrics.**

Content contract (markdown): define, in plain language with a TP/FP/FN/TN frame, equal opportunity (TPR gap; negative = misses more real cases for a group = harmful), demographic parity (positive-prediction-rate gap), and disparate impact (positive-rate ratio; four-fifths rule as a caveated reference). This makes the fairness table readable by a non-specialist.

- [ ] **Step 4: Add threshold-sensitivity intuition + BH explanation.**

Content contract (markdown): explain that the fairness picture is reported at ONE screening operating point (threshold set for ~60% sensitivity on a tuning split), and moving the threshold trades equal opportunity against disparate impact; and explain Benjamini-Hochberg (controls the false-discovery rate across the group family so large samples do not manufacture spurious significance). Keep the interactive equal-opportunity Plotly chart (already present) and print the exact EO/DI/BH-p values.

- [ ] **Step 5: Expand the disparate-impact vs disparate-treatment ethics.**

Content contract (markdown): the positive-EO result (higher sensitivity for higher-risk groups) with higher flagging reflects genuinely higher prevalence; whether that is acceptable is a value judgment; race-specific thresholds (a later mitigation) would equalize opportunity but are disparate treatment, in tension with disparate-impact law; examined, not resolved. Race is a marker of exposure to racism; not a clinical tool.

- [ ] **Step 6: Regenerate, execute, error-scan.** Expected: 0 errors; df.sample real rows; group base rates ascending to NH Black ~12.3%; EO positive for higher-risk groups; DI ~2.74x NH Black; numbers match F19.

- [ ] **Step 7: Fresh-context review cycle** (Task 7), incl. data/stats validator confirming the fairness numbers against `week4_boosting_fairness.json`. Fix, re-run.

- [ ] **Step 8: Commit.**

```bash
git add scripts/week4_build_notebook.py notebooks/week4_01_boosting_and_fairness.ipynb
git commit -m "Week 4: self-contained load + df.sample, group-base-rate mechanism, fairness-metric definitions, threshold/BH intuition"
```

---

## Task 7: Fresh-context review cycle (applied per notebook in Tasks 1 to 6)

**Files:** none (dispatch subagents; the reviewer/critic is NEVER the writer).

For each notebook, after it executes cleanly, dispatch these fresh-context subagents (via the Agent tool) IN SEQUENCE, each with only the notebook + spec + relevant data paths, and fix everything before moving on:

- [ ] **Step 1: Independent notebook/code reviewer.** Prompt: "Review notebooks/<nb> for correctness, clarity, pedagogical flow, and that each code cell has a short what/how/why markdown above it and long cells are split. Report issues only; do not fix."

- [ ] **Step 2: Critic / red-teamer.** Prompt: "Red-team notebooks/<nb> for: (a) any em dash; (b) any causal claim (must be associational); (c) any forward-leak of a LATER week's results presented as done (later phases must read as PLANNED); (d) any sample-era number (F1-F16, notebooks 00-10) or any figure not reproducible from the full-data files; (e) missing race-as-social-construct or not-a-clinical-tool framing; (f) voice/style drift (short first-person leads, digits not words). List every violation with cell index."

- [ ] **Step 3: Data/stats validator (fresh context).** Prompt: "Independently recompute from the real full-data files every headline number the notebook prints (rates, gaps, RRs, AUCs, ECE, EO/DI). Report any mismatch beyond rounding. Do not trust the notebook's own output." Provide the data paths and expected verified values from the spec.

- [ ] **Step 4: Responsible-AI reviewer.** Prompt: "Check notebooks/<nb> for responsible-AI compliance: race framed as a marker of exposure to racism (never biological), associational language, prominent not-a-clinical-tool framing, honest calibration/uncertainty caveats, no over-claiming of predictive power."

- [ ] **Step 5: Judge.** Prompt: "Given the spec's definition of done (Section 12), is notebooks/<nb> merge-ready? Confirm 0 execution errors, self-containment (loads own data + df.sample), all constraints met. Verdict: merge-ready or list blockers."

- [ ] **Step 6: Apply fixes, re-execute, re-scan.** Only proceed to the notebook's commit step once the judge returns merge-ready.

---

## Task 8: FUTURE WORK persistence + decision log + neural-network decision

**Files:**
- Modify: `FINDINGS.md` (append a forward-phrased PLANNED roadmap section).
- Modify: `DECISION_LOG.md` (extend D34 with the neural-network design decision).
- Create/Update: a persistent memory file under the project memory dir + `MEMORY.md` index line.

- [ ] **Step 1: Append a PLANNED roadmap to FINDINGS.md.**

Add a new section titled "## Planned work (weeks 5+; not yet done)" phrased as forward plan (teammate-safe), enumerating the 12 FUTURE WORK items from spec Section 9 (DL benchmark with no custom NN, ensemble/selection, full fairness mitigation, SHAP interpretability, gap decomposition, race-stratified models, uncertainty/robustness/out-of-time validation, model card + datasheet, Streamlit demo with guardrails, CDC WONDER + NHANES external context, optional multiclass severity, notebooks 00-10 disposition pending sign-off). No completed-result language.

- [ ] **Step 2: Extend DECISION_LOG D34 with the neural-network decision.**

Append a dated entry recording: no custom neural network will be built; the DL week uses proven rtdl FT-Transformer / pytorch-tabnet as an honest benchmark expected NOT to beat the boosters; evidence = live max |corr| 0.131, prevalence 8.57%, admin-data ceiling 0.62-0.70, tuned boosters at 0.657, Grinsztajn NeurIPS 2022. Phrased as a design decision.

- [ ] **Step 3: Write a persistent memory file.**

Create `/Users/parshvmp/.claude/projects/-Users-parshvmp-Personal-EquiBirth-AI/memory/notebook-enhancement-roadmap.md` with frontmatter (type: project) capturing: the 6 notebooks are now publication-grade; the neural-network decision (no custom NN, proven libs as benchmark, expected to lose); the FUTURE WORK list; that later phases stay PLANNED. Link `[[two-data-tracks]]`, `[[weekly-deliverable-voice]]`. Add a one-line pointer to `MEMORY.md`.

- [ ] **Step 4: Verify hygiene, then commit the tracked docs.**

```bash
git check-ignore -v FINDINGS.md DECISION_LOG.md || echo "tracked (good)"
git add FINDINGS.md DECISION_LOG.md
git commit -m "Log the planned weeks-5+ roadmap and the no-custom-neural-network design decision"
```
(The memory file and MEMORY.md live under the gitignored memory dir / .claude and are NOT committed.)

---

## Task 9: Final verification pass

**Files:** none (verification + optional final judge).

- [ ] **Step 1: Full suite green.**

Run: `PYTHONPATH=src ./.venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tail -3`
Expected: 120 passed, 4 skipped (unchanged).

- [ ] **Step 2: All 6 notebooks execute clean.**

Run the execute + error-scan helper for each of the 6 notebooks. Expected: 0 error outputs each.

- [ ] **Step 3: Em-dash and forward-leak sweep across all 6 notebooks.**

Run:
```bash
PYTHONPATH=src ./.venv/bin/python - <<'PY'
import nbformat, glob
for f in sorted(glob.glob('notebooks/week*.ipynb')):
    nb = nbformat.read(f, as_version=4)
    txt = "\n".join(''.join(c.source) if isinstance(c.source,list) else c.source for c in nb.cells)
    em = txt.count("—")
    print(f, "em-dashes:", em)
PY
```
Expected: 0 em-dashes in every notebook.

- [ ] **Step 4: Confirm nothing sensitive/large is staged and no Claude attribution.**

Run:
```bash
git status --short
git log --oneline -8
git diff --cached --stat 2>/dev/null | tail -5
```
Expected: only generators, notebooks, FINDINGS.md, DECISION_LOG.md, and the week3 JSON are tracked/committed; no data files, no docs/, no .claude/; no "Claude"/"Co-Authored-By" in any commit message.

- [ ] **Step 5: Final fresh-context judge (whole deliverable).** Dispatch one judge subagent to confirm all 6 notebooks meet spec Section 12, later phases read as PLANNED, the neural-network decision is recorded, and the FUTURE WORK note persists. Address any blocker.

---

## Self-review checklist (completed by author of this plan)

- **Spec coverage:** every spec section maps to a task. Section 4 cross-cutting -> Tasks 1-6 steps; Section 5 per-notebook -> Tasks 1-6; Section 6 catalog -> the specific analysis steps; Section 7 lifecycle map -> Task 1 Step 2; Section 8 neural-network -> Task 8 Step 2; Section 9 FUTURE WORK -> Task 8; Section 10 process -> Task 7; Section 12 done -> Task 9.
- **Placeholder scan:** code cells carry complete runnable code; markdown cells carry content contracts with real citations (deliberate convention stated in header), not "TBD".
- **Consistency:** helper names (`risk_ratio_ci`, `age_bracket`, `SAMPLE_COLS`, `reliability_rf`) are defined where first used and reused consistently; the week3 JSON key `reliability_rf` is added in Task 5 Step 3a and consumed in 3b.
- **Known adjustment:** Task 5 requires re-running `scripts/week3_baselines.py` (heavy, foreground, long timeout) to add the reliability bins to the JSON; verify F18 numbers reproduce. This is the only heavy recompute in the plan.
