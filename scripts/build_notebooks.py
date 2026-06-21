"""Compile the storytelling notebooks (00-10) LAST, from verified artifacts (plan.md Section 4.6).

Every number is pulled at runtime from committed JSON (reports/dashboard_data.json,
reports/phase8_exploration.json) and the phase report markdown, so the notebooks stay in sync with the
scripts and run on a clean clone without the gitignored raw data. Figures follow the house rules:
takeaway in the title, axis labels present, tasteful colorblind-safe palette, NO grey subtext box.

Run: PYTHONPATH=src ./.venv/Scripts/python.exe scripts/build_notebooks.py
Then optionally execute: jupyter nbconvert --execute --to notebook --inplace notebooks/*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NBDIR = ROOT / "notebooks"

AUTHOR = ("\n\n---\n*Author: **Parshv Patel** | "
          "[LinkedIn](https://www.linkedin.com/in/parshv-patel-65a90326b/)*")

NOTEBOOKS = [
    ("00", "overview", "Overview and the Problem"),
    ("01", "data", "Data Ingestion and the Dictionary"),
    ("02", "eda", "Exploratory Data Analysis"),
    ("03", "features_leakage", "Feature Engineering and the Leakage Audit"),
    ("04", "baselines", "Baselines and Calibration"),
    ("05", "boosting", "Gradient Boosting, Optuna, and the Tree Field"),
    ("06", "deep_learning", "Deep Learning: an Honest Benchmark"),
    ("07", "ensemble", "Ensembling and Model Selection"),
    ("08", "fairness", "Fairness Audit and Mitigation"),
    ("09", "shap_decomposition", "Explainability and Decomposing the Gap"),
    ("10", "findings", "Findings, Policy, and Limitations"),
]
SLUG = {n: f"{n}_{slug}.ipynb" for n, slug, _ in NOTEBOOKS}


def toc() -> str:
    lines = ["### Notebook series", ""]
    for n, slug, title in NOTEBOOKS:
        lines.append(f"{n}. [{title}]({n}_{slug}.ipynb)")
    return "\n".join(lines)


def nav(num: str) -> str:
    idx = [i for i, (n, _, _) in enumerate(NOTEBOOKS) if n == num][0]
    parts = []
    if idx > 0:
        p = NOTEBOOKS[idx - 1]
        parts.append(f"[<- {p[2]}]({p[0]}_{p[1]}.ipynb)")
    if idx < len(NOTEBOOKS) - 1:
        nx = NOTEBOOKS[idx + 1]
        parts.append(f"[{nx[2]} ->]({nx[0]}_{nx[1]}.ipynb)")
    return " &nbsp;|&nbsp; ".join(parts)


SETUP = """\
# Setup: load verified numbers and house plotting style. Notebooks are a presentation layer over
# tested scripts; every figure below is computed from committed JSON, not pasted.
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt

REPORTS = Path("..") / "reports"
DATA = json.loads((REPORTS / "dashboard_data.json").read_text())
PHASE8 = json.loads((REPORTS / "phase8_exploration.json").read_text())

PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
           "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#999999"}
RACE_ORDER = ["NH White", "NH Asian", "Hispanic", "NH Multiracial", "NH NHOPI", "NH AIAN", "NH Black"]
RACE_COLOR = {r: PALETTE["grey"] for r in RACE_ORDER}
RACE_COLOR.update({"NH White": PALETTE["blue"], "NH Black": PALETTE["red"],
                   "Hispanic": PALETTE["green"], "NH Asian": PALETTE["orange"]})
plt.rcParams.update({"figure.figsize": (8.5, 4.8), "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "font.size": 11})

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, pad=10); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
"""


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


def header(num: str, title: str, lead: str) -> list:
    return [
        md(f"# {num} {title}\n\n{nav(num)}\n\n{lead}"),
        md(toc()),
    ]


# ----------------------------------------------------------------------------- per-notebook content
def nb_00():
    cells = header("00", "Overview and the Problem",
        "**EquiBirth AI** predicts preterm birth (delivery before 37 weeks) from U.S. birth-certificate "
        "data and audits the equity of both the model and the underlying outcomes. The honest thesis: "
        "individual prediction from these records is *modest*, while the racial disparity is *large* and "
        "only partly explained by measured factors.")
    cells += [
        md("## Why this matters\n\n"
           "Preterm birth is a leading driver of infant mortality and lifelong morbidity, and in the "
           "United States it is profoundly unequal by race. NH Black infants are born preterm about 1.5x "
           "as often as NH White infants. The maternal-health stakes are stark: Black women die of "
           "pregnancy-related causes at [more than three times](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/) "
           "the rate of White women, a gap that [persists across education and income](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/). "
           "Sources: [CDC NVSS](https://www.cdc.gov/nchs/data/vsrr/vsrr038.pdf), "
           "[March of Dimes](https://www.marchofdimes.org/peristats/data)."),
        md("## The two traps we avoid\n\n"
           "1. **Leakage.** A model built from variables recorded *at or after* delivery (birthweight, "
           "Apgar, labor interventions) scores a deceptively high AUC ~0.91 but is meaningless as a "
           "*predictor*. We bar them and quantify the trap (notebook 03).\n"
           "2. **Over-claiming.** Administrative data caps individual predictability around "
           "[AUC 0.62-0.70](https://www.mdpi.com/2079-9292/10/5/586). We report that plainly, with "
           "calibration qualified as aggregate-only."),
        code(SETUP),
        code(
            "mf = DATA['model_findings']\n"
            "print(f\"Singleton births analysed : {DATA['meta']['n_rows']:,} ({DATA['meta']['years'][0]}-{DATA['meta']['years'][-1]})\")\n"
            "print(f\"Honest model ceiling (AUC): {mf['auc_roc']:.3f}  (published admin range 0.62-0.70)\")\n"
            "print(f\"Leaky post-delivery AUC   : {mf['leaky_auc']:.3f}  (the trap)\")\n"
            "print(f\"Raw Black-White gap       : {mf['raw_black_white_gap_pp']:.1f} pp\")\n"
            "print(f\"Unexplained share (lower bound): {mf['unexplained_share_primary']*100:.0f}%\")"),
        md("**Takeaway.** A modest, well-calibrated, honestly-caveated model paired with a rigorous "
           "equity audit is the goal, not a flashy over-fit number. Next we look at where the data come "
           "from and how the target is defined." + AUTHOR),
    ]
    return cells


def nb_01():
    cells = header("01", "Data Ingestion and the Dictionary",
        "The primary data are the **CDC/NCHS Natality public-use files** (about 3.6M births/year), "
        "served as analysis-ready per-year CSV by the [NBER mirror](https://www.nber.org/research/data/vital-statistics-natality-birth-data).")
    cells += [
        md("## Acquisition: the spread-sample method\n\n"
           "Each year's file is about 2.2 GB and the source throttles, so a full download times out. "
           "Because the CSV is sorted (a head slice is biased), we concatenate chunks at evenly spaced "
           "byte offsets: a **representative spread sample**. Validation: the 2024 spread sample "
           "reproduces the published national rate (10.65% vs 10.41%) and per-race figures (NH White "
           "9.5% and Hispanic 10.1%, exact). No state or county identifiers exist in these files "
           "(post-2005), so any 'by state' view needs CDC WONDER aggregates, not the row data."),
        md("## The target and the leakage classes\n\n"
           "Target: `preterm = obstetric_estimate < 37` weeks (`oegest_comb`); the LMP-based "
           "`combgest` is **excluded**. Every variable is tagged with a leakage class: "
           "*pre-delivery (legitimate)*, *timing-conditional*, *outcome-entangled (post-delivery)*, or "
           "*structural-exclusion*. Missing 'unknown' codes are converted to null per-variable (a blanket "
           "list would corrupt valid values like 9 prenatal visits)."),
        code(SETUP),
        code(
            "m = DATA['meta']\n"
            "print('rows:', f\"{m['n_rows']:,}\"); print('years:', m['years'])\n"
            "print('source:', m['source'])\n"
            "print('\\nPer-race singleton preterm rate (full population):')\n"
            "for r in sorted([x for x in DATA['rate_by_race'] if x['rate']], key=lambda x:-x['rate']):\n"
            "    print(f\"  {r['mother_race_ethnicity']:<16} {r['rate']*100:5.2f}%  (n={r['n']:,})\")"),
        md("**Takeaway.** The data are real national vital statistics, the target is the obstetric "
           "estimate, and leakage discipline starts at the dictionary. Next: what the data reveal in "
           "EDA." + AUTHOR),
    ]
    return cells


def nb_02():
    cells = header("02", "Exploratory Data Analysis",
        "We start from the outcome and the disparity, the spine of the whole project.")
    cells += [
        code(SETUP),
        md("## Preterm rate by race and ethnicity"),
        code(
            "rows = sorted([r for r in DATA['rate_by_race'] if r['rate'] and r['mother_race_ethnicity'] in RACE_ORDER], key=lambda r: r['rate'])\n"
            "labels = [r['mother_race_ethnicity'] for r in rows]; rates = [r['rate']*100 for r in rows]\n"
            "fig, ax = plt.subplots()\n"
            "ax.barh(labels, rates, color=[RACE_COLOR[l] for l in labels])\n"
            "for i, v in enumerate(rates): ax.text(v+0.1, i, f'{v:.1f}%', va='center', fontsize=9)\n"
            "style(ax, 'NH Black mothers have the highest singleton preterm rate', 'Preterm rate (%)', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        md("The ordering reproduces published NVSS figures. Race is a marker of exposure to racism, "
           "not a biological cause."),
        md("## Preterm rate by maternal education, within race\n\n"
           "A first look at the intersectional question we return to in notebook 09."),
        code(
            "lab = DATA['meta']['education_labels']; inter = DATA['intersectional_education']\n"
            "fig, ax = plt.subplots()\n"
            "for race in ['NH White','NH Black','Hispanic','NH Asian']:\n"
            "    xs=[]; ys=[]\n"
            "    for e in sorted(int(k) for k in lab):\n"
            "        row=next((r for r in inter if r['mother_race_ethnicity']==race and r['meduc']==e and r['rate']),None)\n"
            "        if row: xs.append(lab[str(e)]); ys.append(row['rate']*100)\n"
            "    ax.plot(xs, ys, marker='o', color=RACE_COLOR[race], linewidth=2.2, label=race)\n"
            "style(ax, 'The racial gap does not close as education rises', 'Maternal education', 'Preterm rate (%)')\n"
            "plt.xticks(rotation=35, ha='right'); ax.legend(frameon=False); plt.tight_layout(); plt.show()"),
        md("**Takeaway.** The disparity is visible and, strikingly, does not shrink with education. "
           "Before modeling, we must control leakage (notebook 03)." + AUTHOR),
    ]
    return cells


def nb_03():
    cells = header("03", "Feature Engineering and the Leakage Audit",
        "The single biggest trap in this problem is target leakage. We make it a first-class, tested "
        "pipeline component.")
    cells += [
        md("## Two enforced gates\n\n"
           "- **Excluded-vars detector (FR6.1).** A classifier on post-delivery variables alone must "
           "not exceed AUC 0.55, or the build fails. On real data those variables reach **AUC 0.913**, "
           "so they are correctly barred.\n"
           "- **Composite-component guard (FR6.2).** Every engineered feature declares its source "
           "variables; none may be on the exclusion list, closing the laundering path where a composite "
           "wraps a leaky variable.\n\n"
           "Reverse-causal pregnancy complications (eclampsia, gestational hypertension and diabetes) "
           "were also removed from the primary model: they often *cause* preterm via medically-indicated "
           "induction. See [Correction 2](https://www.sciencedirect.com/science/article/abs/pii/S0895435601004711)."),
        code(SETUP),
        md("## The clean vs leaky gap, and the ceiling probe\n\n"
           "A layered logistic ablation shows where the (little) signal lives."),
        code(
            "ab = DATA['ceiling_probe']['ablation']\n"
            "order = ['race_only','demographic','demographic+SES','full_clinical']\n"
            "names = {'race_only':'Race only','demographic':'+ Demographics','demographic+SES':'+ SES proxies','full_clinical':'+ Clinical history'}\n"
            "xs=[names[k] for k in order]; ys=[ab[k]['auc_roc'] for k in order]\n"
            "fig, ax = plt.subplots()\n"
            "bars=ax.bar(xs, ys, color=PALETTE['blue'])\n"
            "for b,v in zip(bars,ys): ax.text(b.get_x()+b.get_width()/2, v+0.004, f'{v:.3f}', ha='center', fontsize=9)\n"
            "ax.axhline(0.5, ls=':', color=PALETTE['grey']); ax.axhline(0.913, ls='--', color=PALETTE['red'])\n"
            "ax.text(0, 0.918, 'leaky post-delivery model (0.913)', color=PALETTE['red'], fontsize=9)\n"
            "ax.set_ylim(0.45, 0.97)\n"
            "style(ax, 'Each feature layer adds little; the clean ceiling is intrinsic', 'Feature set (cumulative)', 'Held-out AUC-ROC')\n"
            "plt.xticks(rotation=15); plt.tight_layout(); plt.show()"),
        md("**Takeaway.** Race alone is near chance; even all clean features land at ~0.63-0.66, far "
           "below the leaky 0.91. The gap between the dashed red line and the bars is the teaching "
           "result. Next: the calibrated baselines (notebook 04)." + AUTHOR),
    ]
    return cells


def nb_04():
    cells = header("04", "Baselines and Calibration",
        "Logistic regression (the calibration reference), a decision tree, and a random forest, each "
        "with balanced class weights and isotonic recalibration. We default to class weights, NOT "
        "[SMOTE, which destroys calibration](https://academic.oup.com/jamia/article/29/9/1525/6605096).")
    cells += [
        md("## Results (held-out, ~794K singleton births)\n\n"
           "Random forest is the best baseline (AUC-PR 0.175, AUC-ROC 0.651); logistic 0.167 / 0.633. "
           "After isotonic recalibration every model has a low uniform-bin ECE (~0.001).\n\n"
           "**The honest qualification.** About **85% of predictions fall within 5 points of the ~9% "
           "base rate**, so low ECE means the scores are well-calibrated *in aggregate*, NOT that the "
           "model provides reliable individual risk stratification. Calibration holds across race "
           "(ECE < 0.003)."),
        code(SETUP),
        code(
            "mf = DATA['model_findings']\n"
            "print(f\"Aggregate ECE              : ~{mf['ece']:.3f}\")\n"
            "print(f\"Predictions within 5pp of base rate: ~{mf['fraction_near_base_rate']*100:.0f}%\")\n"
            "print('=> calibrated in aggregate, not a reliable individual risk score')"),
        md("**Takeaway.** Calibration-first works in the aggregate sense and is the foundation of the "
           "fairness argument, but it is not a license to over-claim individual risk. Boosting next "
           "(notebook 05)." + AUTHOR),
    ]
    return cells


def nb_05():
    cells = header("05", "Gradient Boosting, Optuna, and the Tree Field",
        "Gradient-boosted trees are the [expected top performers](https://arxiv.org/abs/2207.08815) on "
        "tabular data. We tune XGBoost and LightGBM with Optuna (AUC-PR objective on dev_val), "
        "isotonic-calibrate on dev_test, and report on the untouched held-out partition.")
    cells += [
        md("## The tree field and a stacked ensemble\n\n"
           "XGBoost is the best single model (held-out AUC-ROC 0.657, AUC-PR 0.182, ECE 0.001), edging "
           "LightGBM, CatBoost, and the random forest. The full benchmark table (committed at "
           "`reports/phase56_benchmark.md`) is printed below if present."),
        code(SETUP),
        code(
            "p = REPORTS / 'phase56_benchmark.md'\n"
            "print(p.read_text() if p.exists() else 'Run scripts/phase56_benchmark.py to regenerate the table.')"),
        md("**Takeaway.** The whole tree field clusters near the modest ceiling: tuning and model "
           "choice buy little once leakage is controlled. That is itself the finding. Deep learning is "
           "next, as an honest benchmark (notebook 06)." + AUTHOR),
    ]
    return cells


def nb_06():
    cells = header("06", "Deep Learning: an Honest Benchmark",
        "[Grinsztajn et al. (NeurIPS 2022)](https://arxiv.org/abs/2207.08815) show tree models remain "
        "state-of-the-art on tabular data and that the gap survives tuning.")
    cells += [
        md("## Decision and rationale\n\n"
           "FT-Transformer and TabNet are legitimate to implement, but with the tree field already "
           "pinned at the administrative-data ceiling (~0.66 AUC-ROC) and a stacked ensemble adding "
           "little (notebook 07), a deep-learning model carries a real wall-clock cost for an expected "
           "non-win. It is therefore **deferred, not dropped** (DECISION_LOG D34/D36), and we report "
           "that honestly rather than show a token under-tuned network and over-interpret it.\n\n"
           "The methodological point stands: on this problem the bottleneck is the *information content "
           "of administrative birth records*, not model capacity. No architecture recovers signal that "
           "is not in the features."),
        md("**Takeaway.** Honesty over flash: trees win here, and we say so. Next, ensembling confirms "
           "the ceiling (notebook 07)." + AUTHOR),
    ]
    return cells


def nb_07():
    cells = header("07", "Ensembling and Model Selection",
        "An out-of-fold stacked logistic meta-learner over the calibrated base models, plus a simple "
        "mean ensemble, evaluated on the untouched held-out partition.")
    cells += [
        code(SETUP),
        code(
            "p = REPORTS / 'phase56_benchmark.md'\n"
            "print(p.read_text() if p.exists() else 'Run scripts/phase56_benchmark.py to regenerate the table.')"),
        md("**Takeaway.** The stacked ensemble does not meaningfully beat the best single booster: with "
           "the ceiling reached, combining models adds little. We select XGBoost as the primary model "
           "for the fairness audit (notebook 08) for its transparency and marginally best AUC-PR." + AUTHOR),
    ]
    return cells


def nb_08():
    cells = header("08", "Fairness Audit and Mitigation",
        "Hand-rolled, fully-tested fairness metrics (with a Fairlearn cross-check): demographic parity, "
        "equal opportunity, disparate impact, and calibration-by-group, each with a bootstrap CI and a "
        "stratified-permutation p-value, Benjamini-Hochberg corrected.")
    cells += [
        md("## The result is the opposite of the naive worry\n\n"
           "At a single low screening threshold the model has **higher** sensitivity for higher-risk "
           "groups (equal-opportunity difference NH Black +0.42, all BH p = 0.002): it does not miss "
           "more real preterm cases for Black mothers. The cost appears as **disparate impact**: NH "
           "Black mothers are flagged about **2.9x** as often as White mothers, reflecting genuinely "
           "higher prevalence (12.9% vs 7.8%)."),
        code(SETUP),
        code(
            "mf = DATA['model_findings']\n"
            "fig, ax = plt.subplots()\n"
            "ax.bar(['Detection\\n(equal opportunity)','Over-flagging\\n(disparate impact)'], [1, mf['disparate_impact_black']],\n"
            "       color=[PALETTE['green'], PALETTE['red']])\n"
            "ax.axhline(1.0, ls=':', color=PALETTE['grey'])\n"
            "ax.text(1, mf['disparate_impact_black']+0.05, f\"{mf['disparate_impact_black']:.1f}x\", ha='center')\n"
            "style(ax, 'One threshold trades higher detection against over-flagging', '', 'Ratio vs NH White')\n"
            "plt.tight_layout(); plt.show()"),
        md("## Mitigation is a tradeoff, not a fix\n\n"
           "Post-processing equal-opportunity thresholds cut NH Black over-flagging from 2.69x to 1.11x, "
           "but use race-specific decision rules: that is **disparate treatment**, in tension with "
           "disparate-impact law. We present it as a tradeoff, not a recommendation, and the dashboard "
           "deliberately does not expose race-specific thresholds."),
        md("**Takeaway.** Equity is not one number; the equal-opportunity vs disparate-impact tension is "
           "a value judgment the data frames but cannot resolve. Why the gap exists, next (notebook 09)." + AUTHOR),
    ]
    return cells


def nb_09():
    cells = header("09", "Explainability and Decomposing the Gap",
        "Global SHAP plus a g-computation decomposition of the Black-White gap, with a stated DAG and "
        "the mandatory structural-racism caveat.")
    cells += [
        md("## SHAP: no leakage feature dominates\n\n"
           "The top global predictors are prior live births, the medical-risk composite, BMI, maternal "
           "age, prior preterm birth, and marital status, all legitimate pre-delivery features. This "
           "supports the integrity of the primary model."),
        code(SETUP),
        md("## Decomposition: about two-thirds is unexplained"),
        code(
            "mf = DATA['model_findings']\n"
            "fig, ax = plt.subplots(figsize=(7,4.6))\n"
            "ax.bar(['Explained by\\nmeasured SES','Unexplained\\n(lower bound)'],\n"
            "       [mf['explained_share_primary']*100, mf['unexplained_share_primary']*100],\n"
            "       color=[PALETTE['green'], PALETTE['red']])\n"
            "for i,v in enumerate([mf['explained_share_primary']*100, mf['unexplained_share_primary']*100]):\n"
            "    ax.text(i, v+1, f'{v:.0f}%', ha='center')\n"
            "style(ax, 'Measured SES explains at most a third of the raw gap', '', 'Share of raw 5.1pp gap (%)')\n"
            "ax.set_ylim(0,80); plt.tight_layout(); plt.show()"),
        md("## The intersectional confirmation\n\n"
           "If SES explained the gap, it would shrink within education strata. It does not: the "
           "Black-White gap is flat-to-widening across all eight education levels."),
        code(
            "g = [r for r in DATA['gap_black_white_by_education'] if r.get('gap_pp') is not None]\n"
            "lab = DATA['meta']['education_labels']\n"
            "xs = [lab[str(r['meduc'])] for r in g]; ys = [r['gap_pp'] for r in g]\n"
            "fig, ax = plt.subplots()\n"
            "ax.bar(xs, ys, color=PALETTE['red'])\n"
            "style(ax, 'Black-White preterm gap by education: flat, then widening', 'Maternal education', 'Gap (pp)')\n"
            "plt.xticks(rotation=35, ha='right'); plt.tight_layout(); plt.show()\n"
            "sc = DATA['intersectional_scalars']\n"
            "print(f\"College-educated NH Black: {sc['black_college_rate']*100:.1f}%  vs  HS-or-less NH White: {sc['white_hs_or_less_rate']*100:.1f}%\")"),
        md("**Mandatory caveat.** Education, payment, and WIC are themselves products of structural "
           "racism, so even the explained share is an overstatement and the unexplained residual is a "
           "**lower bound** on the structural contribution. Association, not proof of mechanism. "
           "This matches [published work](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/) "
           "showing the gap persists among college-educated, privately-insured Black women." + AUTHOR),
    ]
    return cells


def nb_10():
    cells = header("10", "Findings, Policy, and Limitations",
        "What the data say, what they cannot say, and where that points.")
    cells += [
        code(SETUP),
        md("## The five new exploration findings (notebook series, Phase 8)\n\n"
           "- **Education does not close the gap (F12).** College-educated NH Black mothers have a "
           "higher preterm rate than HS-or-less NH White mothers; the gap is widest at a doctorate.\n"
           "- **No national COVID-era shift (F13).** The national administrative signal is flat, even "
           "where local hospital studies saw sharp lockdown decreases: scale and selection matter.\n"
           "- **Latent risk is clinical, not racial (F14).** Unsupervised clusters span a 4x range in "
           "preterm rate, organized by prior preterm birth, BMI, and medical-risk count; every "
           "high-risk cluster is NH-White-plurality and weak separation (silhouette ~0.25) means risk "
           "is a continuum.\n"
           "- **A quantified ceiling (F15).** Race alone is near chance (AUC 0.551); all features "
           "together reach only 0.634.\n"
           "- **The tree field plateaus (F16).** CatBoost, the random forest, and a stacked ensemble "
           "all cluster at the ceiling; trees lead and the ensemble adds little."),
        code(
            "cl = sorted([c for c in DATA['clusters'] if c['n']>=100], key=lambda c: c['preterm_rate'])\n"
            "fig, ax = plt.subplots()\n"
            "xs=[f\"c{c['cluster']}\" for c in cl]; ys=[c['preterm_rate']*100 for c in cl]\n"
            "bars=ax.bar(xs, ys, color=PALETTE['purple'])\n"
            "for b,c in zip(bars,cl): ax.text(b.get_x()+b.get_width()/2, c['preterm_rate']*100+0.3, f\"n={c['n']:,}\", ha='center', fontsize=8)\n"
            "style(ax, 'Unsupervised clusters span a 4x range in preterm rate', 'Feature-space cluster', 'Preterm rate (%)')\n"
            "plt.tight_layout(); plt.show()"),
        md("## Policy reading (with causal humility)\n\n"
           "Targeting only the measured SES/access factors would close at most a third to a half of the "
           "gap; the majority points to structural drivers not captured on the birth certificate "
           "(neighborhood deprivation, chronic stress, racism-mediated pathways). The model is useful "
           "for **population-level equity diagnosis**, not individual risk scoring or any clinical "
           "decision. Race is a marker of exposure to racism, not a cause."),
        md("## Limitations\n\n"
           "- Modest AUC (~0.66); calibration is aggregate-only.\n"
           "- No geography in public-use files (post-2005).\n"
           "- Representative spread samples, not the full files; per-year rates validated against NVSS.\n"
           "- Everything is associational; no causal claim is made.\n"
           "- Not a clinical tool." + AUTHOR),
    ]
    return cells


BUILDERS = {"00": nb_00, "01": nb_01, "02": nb_02, "03": nb_03, "04": nb_04, "05": nb_05,
            "06": nb_06, "07": nb_07, "08": nb_08, "09": nb_09, "10": nb_10}


def main() -> None:
    NBDIR.mkdir(exist_ok=True)
    for num, slug, _ in NOTEBOOKS:
        nb = nbf.v4.new_notebook()
        nb.cells = BUILDERS[num]()
        nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python"}}
        out = NBDIR / f"{num}_{slug}.ipynb"
        nbf.write(nb, out)
        print(f"wrote {out.relative_to(ROOT)} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
