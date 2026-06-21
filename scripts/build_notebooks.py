"""Compile the EquiBirth storytelling notebooks (00-10) from the REAL processed dataset.

Unlike a slide deck, these notebooks do the analysis live: they load
data/processed/modeling_2019_2024.parquet with pandas and compute every table, statistic, and figure
in front of the reader (shape, head, dtypes, missingness, describe, group-bys, correlations, EDA). Only
the trained-model result notebooks (04-08) additionally read committed metric JSON in reports/, because
those numbers come from the tested modeling scripts rather than from a one-line pandas call.

House style:
  - Navigation INSIDE a notebook uses section anchors (a Contents list of #anchors); cross-notebook
    wayfinding is a single discreet Previous/Next line, nothing more.
  - Figures: the takeaway is the title, both axes are labelled, the palette is Okabe-Ito colorblind-safe,
    and there is NO grey caption box baked onto the canvas. Marquee charts ship a static matplotlib
    figure plus an interactive Plotly companion.
  - No em dashes anywhere.

Run:    PYTHONPATH=src ./.venv/Scripts/python.exe scripts/build_notebooks.py
Then:   ./.venv/Scripts/jupyter nbconvert --execute --to notebook --inplace notebooks/*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NBDIR = ROOT / "notebooks"

AUTHOR = ("\n\n---\n*Author: **Parshv Patel** &nbsp;|&nbsp; "
          "[LinkedIn](https://www.linkedin.com/in/parshv-patel-65a90326b/)*  \n"
          "*EquiBirth AI, an educational and research demonstration. Not a clinical tool.*")

NOTEBOOKS = [
    ("00", "overview", "Overview and the Problem"),
    ("01", "data", "The Data: Ingestion, Dictionary, and Quality"),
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


def prevnext(num: str) -> str:
    """A single discreet cross-notebook line. In-notebook navigation uses section anchors instead."""
    idx = [i for i, (n, _, _) in enumerate(NOTEBOOKS) if n == num][0]
    parts = []
    if idx > 0:
        p = NOTEBOOKS[idx - 1]
        parts.append(f"[Previous: {p[2]}]({p[0]}_{p[1]}.ipynb)")
    if idx < len(NOTEBOOKS) - 1:
        nx = NOTEBOOKS[idx + 1]
        parts.append(f"[Next: {nx[2]}]({nx[0]}_{nx[1]}.ipynb)")
    return "<sub>" + " &nbsp;&middot;&nbsp; ".join(parts) + "</sub>"


def contents(items: list[tuple[str, str]]) -> str:
    """A within-notebook table of contents: each entry links to a #anchor in THIS notebook."""
    lines = ["### Contents", ""]
    lines += [f"{i}. [{label}](#{anchor})" for i, (anchor, label) in enumerate(items, 1)]
    return "\n".join(lines)


def anchor(a: str, title: str) -> str:
    return f'<a id="{a}"></a>\n## {title}'


# The setup cell: load the REAL dataset, configure both plotting backends, define shared labels.
SETUP = """\
# Setup. We load the real processed dataset and compute everything in this notebook live from it.
# (The trained-model metric notebooks also read committed JSON in reports/, because those numbers come
# from the tested modeling scripts.) Two plotting backends are configured: a static matplotlib figure
# for print/GitHub, and an interactive Plotly companion (hover, zoom, legend-toggle) for Jupyter/nbviewer.
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)

DATA = Path("..") / "data" / "processed" / "modeling_2019_2024.parquet"
REPORTS = Path("..") / "reports"
df = pd.read_parquet(DATA)  # 1.98M U.S. singleton births, 2019-2024, post feature-engineering

# A readable, human-meaningful slice of the 108-column modeling matrix (the rest are one-hot dummies).
CORE = ["birth_year", "mager", "meduc", "bmi", "cig_0", "priorlive", "priordead", "married",
        "rf_pdiab", "rf_phype", "rf_ppterm", "rf_cesar", "medical_risk_count", "wic",
        "first_trimester_care", "pay", "mother_race_ethnicity", "split", "preterm"]

EDU = {1: "<8th grade", 2: "9-12, no diploma", 3: "HS grad/GED", 4: "Some college",
       5: "Associate", 6: "Bachelor", 7: "Master", 8: "Doctorate/Prof"}
PAY = {1: "Private", 2: "Medicaid", 3: "Self-pay", 4: "Indian Health Svc", 5: "CHAMPUS/TRICARE",
       6: "Other govt", 8: "Other"}
RACE_ORDER = ["NH White", "NH Asian", "Hispanic", "NH Multiracial", "NH NHOPI", "NH AIAN", "NH Black"]

PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
           "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#999999",
           "ink": "#1a1a2e"}
RACE_COLOR = {r: PALETTE["grey"] for r in RACE_ORDER}
RACE_COLOR.update({"NH White": PALETTE["blue"], "NH Black": PALETTE["red"],
                   "Hispanic": PALETTE["green"], "NH Asian": PALETTE["orange"]})

plt.rcParams.update({"figure.figsize": (8.6, 4.8), "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "font.size": 11,
                     "axes.titlepad": 10, "font.family": "DejaVu Sans"})

def style(ax, title, xlabel, ylabel):
    \"\"\"House style for a static matplotlib axis.\"\"\"
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    return ax

pio.renderers.default = "notebook_connected"  # small files; interactive in Jupyter / nbviewer

def ptmpl(fig, title, xtitle, ytitle, height=440):
    \"\"\"House style for an interactive Plotly figure.\"\"\"
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color=PALETTE["ink"])),
        xaxis_title=xtitle, yaxis_title=ytitle, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=PALETTE["ink"]),
        margin=dict(l=60, r=30, t=60, b=50), height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0))
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.update_yaxes(showgrid=True, gridcolor="#ECECEC", zeroline=False)
    return fig

# A helper used across the EDA: preterm rate (%) and count for any grouping column.
def rate_by(frame, col, dropna_target=True):
    d = frame.dropna(subset=["preterm"]) if dropna_target else frame
    g = d.groupby(col)["preterm"].agg(rate="mean", n="size")
    g["rate"] = g["rate"] * 100
    return g
"""


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


def title_block(num: str, title: str, lead: str) -> nbf.NotebookNode:
    return md(f"# {num}. {title}\n\n{prevnext(num)}\n\n{lead}")


# ============================================================================= per-notebook content
def nb_00():
    return [
        title_block("00", "Overview and the Problem",
            "**EquiBirth AI** asks two questions of nearly two million U.S. birth records: *how well can we "
            "predict preterm birth before delivery*, and *how equitable are the outcomes*. This notebook "
            "frames the problem, shows the dataset we will use, and states the honest thesis the rest of "
            "the series defends."),
        md(contents([("why", "Why preterm birth, and why equity"),
                     ("dataset", "The dataset at a glance"),
                     ("traps", "The two traps this project avoids"),
                     ("thesis", "The thesis in one picture")])),
        md(anchor("why", "Why preterm birth, and why equity") + "\n\n"
           "**Preterm birth**, delivery before 37 completed weeks, is the leading cause of neonatal death "
           "and a major driver of lifelong neurodevelopmental and cardiometabolic disease. In the United "
           "States it is also one of the most durable racial inequities in public health. Non-Hispanic "
           "(NH) Black infants are born preterm far more often than NH White infants, and Black women die "
           "of pregnancy-related causes at "
           "[more than three times](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/) "
           "the rate of White women, a gap that does **not** close with education or income.\n\n"
           "Sources: [CDC/NCHS NVSS](https://www.cdc.gov/nchs/data/vsrr/vsrr038.pdf), "
           "[March of Dimes PeriStats](https://www.marchofdimes.org/peristats/data), "
           "[KFF](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/)."),
        md(anchor("dataset", "The dataset at a glance") + "\n\n"
           "Everything in this series is computed from one table: the processed CDC/NCHS natality file "
           "for 2019 to 2024. Rather than describe it, let us load it and let it speak."),
        code(SETUP),
        code(
            "n_rows, n_cols = df.shape\n"
            "rate = df['preterm'].mean() * 100\n"
            "print(f'Rows (singleton births) : {n_rows:,}')\n"
            "print(f'Columns (features)      : {n_cols}')\n"
            "print(f'Years covered           : {df.birth_year.min()}-{df.birth_year.max()}')\n"
            "print(f'Overall preterm rate    : {rate:.2f}%  (a rare, imbalanced outcome)')\n"
            "print(f'Distinct race/eth groups: {df.mother_race_ethnicity.nunique(dropna=True)}')\n"
            "# A few real rows, human-readable columns only:\n"
            "df[['birth_year','mager','meduc','bmi','medical_risk_count','mother_race_ethnicity','preterm']].head()"),
        md("Nearly **2 million births**, an **8.9% preterm rate** (so roughly 1 in 11), and a handful of "
           "demographic and clinical fields per mother. We explore all of it properly in "
           "[notebook 01](01_data.ipynb) and [notebook 02](02_eda.ipynb)."),
        md(anchor("traps", "The two traps this project avoids") + "\n\n"
           "Most of the engineering discipline here exists to dodge two ways of fooling yourself with "
           "health ML:\n\n"
           "1. **Target leakage.** Variables recorded *at or after* delivery (birthweight, Apgar score, "
           "labor interventions) post a dazzling AUC near 0.91 and are useless as *predictors*, because "
           "they are consequences of the outcome. We bar them with a tested gate and quantify the trap in "
           "[notebook 03](03_features_leakage.ipynb).\n"
           "2. **Over-claiming.** Honest administrative-data models top out around "
           "[AUC 0.62 to 0.70](https://www.mdpi.com/2079-9292/10/5/586). We report that plainly and "
           "qualify calibration as aggregate-only ([notebook 04](04_baselines.ipynb))."),
        md(anchor("thesis", "The thesis in one picture") + "\n\n"
           "The chart below is the whole argument: the leaky model (what not to do), the honest model "
           "(what we actually ship), and a coin flip, side by side."),
        code(
            "mf = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']\n"
            "vals = [0.5, mf['auc_roc'], mf['leaky_auc']]\n"
            "labs = ['Coin flip', 'Honest model\\n(pre-delivery)', 'Leaky model\\n(post-delivery)']\n"
            "cols = [PALETTE['grey'], PALETTE['blue'], PALETTE['red']]\n"
            "fig, ax = plt.subplots(figsize=(8.2, 3.6))\n"
            "bars = ax.barh(labs, vals, color=cols)\n"
            "for b, v in zip(bars, vals): ax.text(v+0.01, b.get_y()+b.get_height()/2, f'{v:.3f}', va='center', fontweight='bold')\n"
            "ax.set_xlim(0, 1.02); ax.axvline(0.5, ls=':', color=PALETTE['grey'])\n"
            "style(ax, 'The leaky score is a mirage; the honest score is the real ceiling', 'Held-out AUC-ROC', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        md("**Takeaway.** A modest, well-calibrated, honestly-caveated model paired with a rigorous equity "
           "audit is the goal here, not a flashy over-fit number. Next we examine where the data come from "
           "and how clean they are." + AUTHOR),
    ]


def nb_01():
    return [
        title_block("01", "The Data: Ingestion, Dictionary, and Quality",
            "Good analysis starts by knowing exactly what each column *is*, *when* it was recorded, and "
            "*how complete* it is. This notebook loads the data, builds a feature dictionary, defines the "
            "target, and audits missingness before a single model is trained."),
        md(contents([("source", "Source and the spread-sample method"),
                     ("shape", "Shape, types, and a first look"),
                     ("dictionary", "The feature dictionary"),
                     ("target", "The target and class imbalance"),
                     ("missing", "Missing values and how we handle them"),
                     ("splits", "Train / validation / held-out splits")])),
        code(SETUP),
        md(anchor("source", "Source and the spread-sample method") + "\n\n"
           "The primary data are the **CDC/NCHS Natality public-use files**, a near-census of the roughly "
           "3.6 million U.S. births per year, distributed as analysis-ready per-year CSV by the "
           "[NBER mirror](https://www.nber.org/research/data/vital-statistics-natality-birth-data).\n\n"
           "Each year's file is about 2.2 GB and the source throttles long transfers, so a naive full "
           "download times out. The file is also *sorted*, which means a head-slice would be biased. The "
           "fix is a **representative spread sample**: read chunks at evenly spaced byte offsets across "
           "the whole file. We validate rather than assume: the 2024 spread sample reproduces the "
           "published national rate (10.65% vs the NVSS 10.41%) and per-race figures to within rounding. "
           "One hard limitation, stated up front: public-use files carry **no state or county "
           "identifiers** (removed post-2005), so no place-based analysis is possible from these data."),
        md(anchor("shape", "Shape, types, and a first look") + "\n\n"
           "Let us load the processed modeling table and inspect its structure the way any analysis "
           "should begin."),
        code(
            "print('Shape (rows, columns):', df.shape)\n"
            "print('Memory footprint     :', f'{df.memory_usage(deep=True).sum()/1e6:.0f} MB')\n"
            "print('\\nColumn dtypes:')\n"
            "print(df.dtypes.value_counts())\n"
            "print('\\nThe 108 columns are mostly one-hot dummies (race, race x education, payment).')\n"
            "print('We do EDA on this readable core slice:')\n"
            "df[CORE].head()"),
        code(
            "# A compact, info()-style summary of the core features: type, non-null count, and an example.\n"
            "summary = pd.DataFrame({\n"
            "    'dtype': df[CORE].dtypes.astype(str),\n"
            "    'non_null': df[CORE].notna().sum(),\n"
            "    'pct_present': (df[CORE].notna().mean()*100).round(1),\n"
            "    'n_unique': df[CORE].nunique(dropna=True),\n"
            "})\n"
            "summary"),
        md(anchor("dictionary", "The feature dictionary") + "\n\n"
           "What each core field means, where it comes from on the birth certificate, and its **leakage "
           "class** (the single most important governance decision in the project):\n\n"
           "| Feature | Meaning | NCHS source | Leakage class |\n"
           "|---|---|---|---|\n"
           "| `mager` | Maternal age (years) | Mother's reported age | Pre-delivery |\n"
           "| `meduc` | Education, 1 (<8th grade) to 8 (doctorate) | Mother's education | Pre-delivery |\n"
           "| `bmi` | Pre-pregnancy body mass index | Height and pre-pregnancy weight | Pre-delivery |\n"
           "| `cig_0` | Cigarettes/day before pregnancy | Tobacco use fields | Pre-delivery |\n"
           "| `priorlive` / `priordead` | Prior live births / prior deaths | Pregnancy history | Pre-delivery |\n"
           "| `married` | Marital status (1 = married) | Marital status | Pre-delivery |\n"
           "| `rf_pdiab` `rf_phype` `rf_ppterm` `rf_cesar` | Pre-pregnancy diabetes, hypertension, prior preterm, prior cesarean | Risk-factor checkboxes | Pre-delivery |\n"
           "| `medical_risk_count` | Count of the risk-factor flags above | Engineered composite | Pre-delivery |\n"
           "| `wic` | WIC nutrition-program participant | WIC field | Pre-delivery (SES proxy) |\n"
           "| `first_trimester_care` | Prenatal care began in trimester 1 | Month prenatal care began | Pre-delivery |\n"
           "| `pay` | Payment source (Medicaid, private, ...) | Principal source of payment | Pre-delivery (SES proxy) |\n"
           "| `mother_race_ethnicity` | Bridged race/ethnicity | Mother's race and Hispanic origin | Marker, never a cause |\n"
           "| `preterm` | **Target**: born before 37 weeks | Obstetric estimate `oegest_comb` | The outcome |\n\n"
           "Variables recorded at or after delivery (birthweight, Apgar, NICU, labor interventions) are "
           "tagged *outcome-entangled* and barred. Reverse-causal complications (eclampsia, gestational "
           "hypertension and diabetes) are also excluded because they often *cause* medically-indicated "
           "early delivery."),
        md(anchor("target", "The target and class imbalance") + "\n\n"
           "The target is `preterm = obstetric_estimate < 37 weeks`. We use the clinician's obstetric "
           "estimate and exclude the noisier last-menstrual-period gestation. Preterm birth is rare, which "
           "shapes every later modeling choice (class weights, AUC-PR over accuracy, calibration)."),
        code(
            "vc = df['preterm'].value_counts(dropna=False)\n"
            "rate = df['preterm'].mean()*100\n"
            "print(f'Term (0)        : {int(vc.get(0.0,0)):>9,}')\n"
            "print(f'Preterm (1)     : {int(vc.get(1.0,0)):>9,}  ({rate:.2f}% of known outcomes)')\n"
            "print(f'Missing target  : {int(df.preterm.isna().sum()):>9,}  (dropped before modeling)')\n"
            "fig, ax = plt.subplots(figsize=(6.4, 3.4))\n"
            "ax.bar(['Term', 'Preterm'], [100-rate, rate], color=[PALETTE['grey'], PALETTE['red']])\n"
            "for i, v in enumerate([100-rate, rate]): ax.text(i, v+1, f'{v:.1f}%', ha='center', fontweight='bold')\n"
            "style(ax, 'Preterm birth is a rare outcome: about 1 in 11 singleton births', '', 'Share of births (%)')\n"
            "ax.set_ylim(0, 100); plt.tight_layout(); plt.show()"),
        md(anchor("missing", "Missing values and how we handle them") + "\n\n"
           "Real vital-statistics data are not clean. We quantify missingness explicitly rather than let "
           "an imputer hide it."),
        code(
            "miss = (df[CORE].isna().mean()*100).round(2)\n"
            "miss = miss[miss > 0].sort_values(ascending=False)\n"
            "fig, ax = plt.subplots(figsize=(8.4, 4.2))\n"
            "ax.barh(miss.index[::-1], miss.values[::-1], color=PALETTE['orange'])\n"
            "for i, v in enumerate(miss.values[::-1]): ax.text(v+0.1, i, f'{v:.1f}%', va='center', fontsize=9)\n"
            "style(ax, 'Missingness is concentrated in a few fields, led by marital status', 'Missing (%)', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()\n"
            "miss.to_frame('pct_missing')"),
        md("**Reading the missingness.** `married` is missing for about **10%** of rows because a few "
           "reporting jurisdictions do not collect it uniformly, a classic *not-missing-at-random* "
           "pattern rather than random noise. Everything else is under 2%. Our handling is "
           "**per-variable**, not a blanket rule: each NCHS 'unknown' sentinel is nulled individually, "
           "because a blanket 'treat 9 as missing' would corrupt valid values such as *9 prenatal "
           "visits*. Tree models then consume the nulls natively, and the linear baselines use median or "
           "indicator imputation, so missingness becomes information rather than a silent default."),
        md(anchor("splits", "Train / validation / held-out splits") + "\n\n"
           "To get an honest performance estimate we partition once, up front, and never let the "
           "held-out set inform any choice (tuning, calibration, threshold selection)."),
        code(
            "sizes = df['split'].value_counts()\n"
            "order = ['dev_train', 'dev_val', 'dev_test', 'held_out_final']\n"
            "print('Partition sizes:')\n"
            "for s in order: print(f'  {s:<16}{int(sizes[s]):>9,}  ({sizes[s]/len(df)*100:4.1f}%)')\n"
            "print('\\ndev_train: fit | dev_val: Optuna tuning | dev_test: calibration | held_out_final: report only')"),
        md("**Takeaway.** We have a validated near-census sample, a clearly defined rare target, a "
           "feature dictionary tagged for leakage, and an honest split. Now we let the data tell its "
           "story in the EDA." + AUTHOR),
    ]


def nb_02():
    return [
        title_block("02", "Exploratory Data Analysis",
            "This is the exploratory heart of the project. We move from *who is in the data* to *what "
            "predicts preterm birth* to *the racial disparity*, computing every number live and commenting "
            "on every figure. A genuine surprise about COVID shows up along the way."),
        md(contents([("target", "How common is preterm birth?"),
                     ("who", "Who is in the data? (univariate)"),
                     ("bivariate", "What predicts preterm birth? (bivariate)"),
                     ("disparity", "The racial disparity"),
                     ("education", "Does education close the gap?"),
                     ("covid", "A curious detour: where did COVID go?"),
                     ("corr", "Correlations, and a preview of the ceiling"),
                     ("takeaways", "EDA takeaways")])),
        code(SETUP),
        md(anchor("target", "How common is preterm birth?") + "\n\n"
           "We anchor on the outcome. About **8.9%** of singleton births are preterm, an imbalanced "
           "target that means accuracy is useless (a model predicting 'never preterm' scores 91%) and "
           "pushes us toward AUC-PR and calibration."),
        code(
            "print('Overall preterm rate: {:.2f}%'.format(df.preterm.mean()*100))\n"
            "print('By year:')\n"
            "print(rate_by(df, 'birth_year').round(2))"),
        md(anchor("who", "Who is in the data? (univariate)") + "\n\n"
           "Before relating features to the outcome, we look at the features themselves. The describe "
           "table flags data-quality quirks (note the BMI maximum of 99.9, an NCHS 'not stated' code that "
           "survives as a sentinel) and the shape of each distribution."),
        code(
            "df[['mager','meduc','bmi','cig_0','priorlive','medical_risk_count']].describe().round(2).T[['mean','std','min','50%','max']]"),
        code(
            "# Distributions of three key mother-level features.\n"
            "fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))\n"
            "axes[0].hist(df['mager'].dropna(), bins=range(12, 51), color=PALETTE['blue'])\n"
            "style(axes[0], 'Maternal age', 'Age (years)', 'Births')\n"
            "bmi = df['bmi'][df['bmi'] < 70]  # drop the 99.9 sentinel for a readable axis\n"
            "axes[1].hist(bmi.dropna(), bins=40, color=PALETTE['green'])\n"
            "style(axes[1], 'Pre-pregnancy BMI (sentinel 99.9 removed)', 'BMI', 'Births')\n"
            "ed = rate_by(df, 'meduc')  # reuse for the x labels\n"
            "axes[2].bar([EDU[int(i)] for i in ed.index], df['meduc'].value_counts().sort_index().values,\n"
            "            color=PALETTE['purple'])\n"
            "style(axes[2], 'Maternal education', '', 'Births'); axes[2].tick_params(axis='x', rotation=40)\n"
            "plt.tight_layout(); plt.show()"),
        md("**What we see.** Maternal age is roughly bell-shaped and centered near 29. BMI is "
           "right-skewed, with a real obesity tail (and an artificial spike at 99.9 we exclude). Education "
           "is concentrated at high-school-grad and bachelor's levels. None of this is preterm-specific "
           "yet; it tells us who the mothers are."),
        md(anchor("bivariate", "What predicts preterm birth? (bivariate)") + "\n\n"
           "Now the question that matters: which features move the preterm rate, and by how much? We "
           "compute the rate within levels of each candidate predictor."),
        code(
            "fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))\n"
            "# Prior preterm birth: the single strongest clinical signal.\n"
            "pp = rate_by(df, 'rf_ppterm')\n"
            "axes[0].bar(['No prior\\npreterm', 'Prior\\npreterm'], pp['rate'].values, color=[PALETTE['grey'], PALETTE['red']])\n"
            "for i, v in enumerate(pp['rate'].values): axes[0].text(i, v+0.6, f'{v:.1f}%', ha='center', fontweight='bold')\n"
            "style(axes[0], 'Prior preterm birth', '', 'Preterm rate (%)')\n"
            "# Medical-risk count: a dose-response gradient.\n"
            "mr = rate_by(df, 'medical_risk_count')\n"
            "axes[1].plot(mr.index, mr['rate'].values, marker='o', color=PALETTE['blue'], linewidth=2.4)\n"
            "for x, y in zip(mr.index, mr['rate'].values): axes[1].text(x, y+1.5, f'{y:.0f}%', ha='center', fontsize=9)\n"
            "style(axes[1], 'Medical-risk count', 'Number of risk factors', 'Preterm rate (%)')\n"
            "# Smoking before pregnancy.\n"
            "sm = rate_by(df.assign(smoker=np.where(df.cig_0 > 0, 'Smoker', 'Non-smoker')), 'smoker')\n"
            "axes[2].bar(sm.index, sm['rate'].values, color=[PALETTE['grey'], PALETTE['orange']])\n"
            "for i, v in enumerate(sm['rate'].values): axes[2].text(i, v+0.4, f'{v:.1f}%', ha='center', fontweight='bold')\n"
            "style(axes[2], 'Pre-pregnancy smoking', '', 'Preterm rate (%)')\n"
            "plt.tight_layout(); plt.show()"),
        md("**The strongest real signals are clinical.** A **prior preterm birth** more than triples the "
           "rate (about 27% vs 8%). The **medical-risk count** shows a clean dose-response, climbing from "
           "about 8% at zero risk factors to roughly 66% at four. **Smoking** before pregnancy lifts the "
           "rate from about 8.7% to 12.8%. These are the legitimate, pre-delivery predictors a model "
           "should lean on, and [notebook 09](09_shap_decomposition.ipynb) confirms via SHAP that it "
           "does."),
        md(anchor("disparity", "The racial disparity") + "\n\n"
           "The central equity fact, computed straight from the data: singleton preterm rates differ "
           "sharply by maternal race and ethnicity. The ordering reproduces published NVSS figures, which "
           "validates our sample and motivates the entire fairness analysis."),
        code(
            "rr = rate_by(df, 'mother_race_ethnicity').reindex(RACE_ORDER).dropna().sort_values('rate')\n"
            "fig, ax = plt.subplots()\n"
            "ax.barh(rr.index, rr['rate'].values, color=[RACE_COLOR[r] for r in rr.index])\n"
            "for i, v in enumerate(rr['rate'].values): ax.text(v+0.12, i, f'{v:.1f}%', va='center', fontweight='bold', fontsize=9)\n"
            "style(ax, 'NH Black mothers have the highest singleton preterm rate', 'Preterm rate (%)', '')\n"
            "ax.grid(axis='y'); ax.set_xlim(0, rr['rate'].max()*1.12); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive companion: hover for the exact rate and sample size.\n"
            "fig = go.Figure(go.Bar(x=rr['rate'].values, y=list(rr.index), orientation='h',\n"
            "    marker_color=[RACE_COLOR[r] for r in rr.index], customdata=rr['n'].values,\n"
            "    text=[f'{v:.1f}%' for v in rr['rate'].values], textposition='outside',\n"
            "    hovertemplate='%{y}: %{x:.2f}%%<br>n = %{customdata:,}<extra></extra>'))\n"
            "ptmpl(fig, 'NH Black mothers have the highest singleton preterm rate', 'Preterm rate (%)', '', height=400)\n"
            "fig.show()"),
        md("The NH Black rate (about 12.9%) sits roughly **5 percentage points** above NH White (about "
           "7.8%), the raw gap the rest of the project tries to explain. Read this carefully: **race here "
           "is a marker of exposure to racism and structural barriers, not a biological cause** of "
           "preterm birth."),
        md(anchor("education", "Does education close the gap?") + "\n\n"
           "A natural hypothesis: maybe the racial gap is really a socioeconomic gap that would vanish if "
           "we compared mothers of the same education. We test it directly by plotting preterm rate "
           "against education, *within* race."),
        code(
            "races = ['NH White', 'NH Black', 'Hispanic', 'NH Asian']\n"
            "piv = (df.dropna(subset=['preterm','meduc'])\n"
            "         .query('mother_race_ethnicity in @races')\n"
            "         .assign(meduc=lambda x: x.meduc.astype(int))\n"
            "         .groupby(['mother_race_ethnicity','meduc']).preterm.mean()*100)\n"
            "fig, ax = plt.subplots()\n"
            "for race in races:\n"
            "    s = piv[race].sort_index()\n"
            "    ax.plot([EDU[i] for i in s.index], s.values, marker='o', color=RACE_COLOR[race], linewidth=2.2, label=race)\n"
            "style(ax, 'The racial gap does not close as education rises', 'Maternal education', 'Preterm rate (%)')\n"
            "plt.xticks(rotation=35, ha='right'); ax.legend(frameon=False); plt.tight_layout(); plt.show()"),
        code(
            "# The starkest single comparison, computed from the data.\n"
            "d = df.dropna(subset=['preterm','meduc','mother_race_ethnicity'])\n"
            "bc = d[(d.mother_race_ethnicity=='NH Black') & (d.meduc>=6)].preterm.mean()*100\n"
            "wl = d[(d.mother_race_ethnicity=='NH White') & (d.meduc<=3)].preterm.mean()*100\n"
            "print(f'College-educated NH Black (bachelor+): {bc:.1f}%')\n"
            "print(f'HS-or-less NH White                  : {wl:.1f}%')\n"
            "print(f'=> the more-educated Black group still has the higher rate, by {bc-wl:+.1f} pp')"),
        md("**The gap does not close; it slightly widens.** Every NH Black line sits above every NH White "
           "line at every education level, and a **college-educated NH Black mother has a higher preterm "
           "rate than a NH White mother who never finished high school**. This quietly demolishes the "
           "'it is really just SES' story. We give it the full epidemiological treatment, including the "
           "weathering hypothesis, in [notebook 09](09_shap_decomposition.ipynb)."),
        md(anchor("covid", "A curious detour: where did COVID go?") + "\n\n"
           "Acting as curious data scientists with a 2019 to 2024 dataset, we asked the obvious question: "
           "did the pandemic move preterm birth? Published work found a real signal, a "
           "[~5 to 6% national decline in spring 2020](https://publications.aap.org/pediatrics/article/doi/10.1542/peds.2021-055495/186706/) "
           "(fewer iatrogenic early deliveries during lockdown), then a "
           "[rebound to record highs in 2021](https://www.cdc.gov/nchs/data/databriefs/db477.pdf). So we "
           "plotted our annual national rate to see it for ourselves."),
        code(
            "yr = rate_by(df, 'birth_year')\n"
            "fig, ax = plt.subplots()\n"
            "ax.axvspan(2019.5, 2021.5, color=PALETTE['yellow'], alpha=0.20)\n"
            "ax.plot(yr.index, yr['rate'].values, marker='o', color=PALETTE['ink'], linewidth=2.6)\n"
            "for x, y in zip(yr.index, yr['rate'].values): ax.text(x, y+0.02, f'{y:.2f}', ha='center', fontsize=8)\n"
            "style(ax, 'Annual national singleton preterm rate is nearly flat through COVID', 'Birth year', 'Preterm rate (%)')\n"
            "ax.set_ylim(yr['rate'].min()-0.2, yr['rate'].max()+0.25); plt.tight_layout(); plt.show()\n"
            "v = yr['rate']\n"
            "print(f'2019 -> 2020: {v[2020]-v[2019]:+.2f} pp (a small dip)   2020 -> 2021: {v[2021]-v[2020]:+.2f} pp (a rebound)')"),
        md("**The investigation pays off.** Our annual curve *does* show the published **direction**, a "
           "small 2020 dip and a 2021 rebound, but the magnitude is a few hundredths of a point where the "
           "literature reported several percent. Why the mismatch? **Granularity and statistical power.** "
           "The published decline was a *monthly* March-to-June 2020 phenomenon; averaging it into an "
           "annual national rate dilutes a sharp three-month dip into near-invisibility. The lesson "
           "generalizes: a real effect at one time scale can vanish at another, and aggregate flatness is "
           "not evidence of no effect."),
        md(anchor("corr", "Correlations, and a preview of the ceiling") + "\n\n"
           "Finally, how strongly does each numeric feature correlate with the target? The answer "
           "foreshadows the central modeling result."),
        code(
            "num = ['mager','meduc','bmi','cig_0','priorlive','priordead','medical_risk_count',\n"
            "       'rf_ppterm','rf_phype','rf_pdiab','rf_cesar','wic','first_trimester_care','married']\n"
            "corr = df.dropna(subset=['preterm'])[num+['preterm']].corr()['preterm'].drop('preterm').sort_values()\n"
            "fig, ax = plt.subplots(figsize=(8.4, 5))\n"
            "colors = [PALETTE['blue'] if c < 0 else PALETTE['red'] for c in corr.values]\n"
            "ax.barh(corr.index, corr.values, color=colors)\n"
            "for i, v in enumerate(corr.values): ax.text(v + (0.002 if v>=0 else -0.002), i, f'{v:+.3f}', va='center', ha='left' if v>=0 else 'right', fontsize=8)\n"
            "style(ax, 'Every single feature correlates only weakly with preterm birth', 'Pearson correlation with preterm (target)', '')\n"
            "ax.axvline(0, color=PALETTE['grey']); ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        md("**This one chart explains the whole modeling story.** The strongest correlate, prior preterm "
           "birth, reaches only about **+0.13**; everything else is weaker. There is no dominant signal "
           "hiding in these fields. A model can only combine many faint, partly-overlapping hints, which "
           "is precisely why the honest ceiling lands near AUC 0.66 rather than 0.9. The signal is "
           "diffuse because the *causes* of preterm birth largely live outside what a birth certificate "
           "records."),
        md(anchor("takeaways", "EDA takeaways") + "\n\n"
           "1. Preterm birth is **rare (8.9%)** and **weakly predicted** by every recorded feature "
           "(max correlation about 0.13), which caps achievable model performance.\n"
           "2. The strongest legitimate signals are **clinical**: prior preterm birth, medical-risk "
           "count, smoking.\n"
           "3. The **racial disparity is large (about 5 pp)** and **does not close with education**, "
           "pointing beyond simple socioeconomic explanations.\n"
           "4. The **COVID era** barely moves the annual national rate, a lesson in temporal granularity "
           "rather than evidence of no effect.\n\n"
           "Next, we turn these observations into a leakage-safe feature set." + AUTHOR),
    ]


def nb_03():
    return [
        title_block("03", "Feature Engineering and the Leakage Audit",
            "Target leakage is the single biggest way to fool yourself on this problem, so we make it a "
            "first-class, tested pipeline component rather than a code-review afterthought."),
        md(contents([("why", "Why leakage is the whole ballgame"),
                     ("gates", "Two enforced gates"),
                     ("probe", "The teaching figure: a layered ceiling probe")])),
        md(anchor("why", "Why leakage is the whole ballgame") + "\n\n"
           "A birth certificate records dozens of variables *at* delivery: birthweight, Apgar score, "
           "whether labor was induced, NICU admission. Every one is a near-perfect correlate of "
           "prematurity, and every one is recorded **after** the outcome. Train on them and you get a "
           "triumphant AUC that means nothing, because at the moment a clinician would want a prediction, "
           "none of those values exist yet. The EDA already hinted at the consequence: the legitimate "
           "pre-delivery features are individually weak, so the temptation to reach for the strong "
           "post-delivery ones is exactly the trap."),
        md(anchor("gates", "Two enforced gates") + "\n\n"
           "- **Excluded-vars detector (FR6.1).** A classifier trained on post-delivery variables alone "
           "must not exceed AUC 0.55, or the build **fails**. On real data those variables reach "
           "**AUC 0.913**, so the gate fires and bars them.\n"
           "- **Composite-component guard (FR6.2).** Every engineered feature must declare its source "
           "variables; none may sit on the exclusion list. This closes the laundering path where a "
           "composite secretly wraps a leaky variable.\n"
           "- **Reverse-causal exclusions.** Eclampsia, gestational hypertension and diabetes are removed "
           "because they frequently *cause* preterm birth via medically-indicated early delivery, so "
           "including them confuses cause with prediction."),
        code(SETUP),
        md(anchor("probe", "The teaching figure: a layered ceiling probe") + "\n\n"
           "How much signal is really in the clean features, and where does it live? We fit a sequence of "
           "logistic models, each adding a layer (race only, then demographics, then SES proxies, then "
           "clinical history), and watch the held-out AUC. The dashed red line is the leaky model; the "
           "gap between it and the bars is the lesson."),
        code(
            "ab = json.loads((REPORTS/'dashboard_data.json').read_text())['ceiling_probe']['ablation']\n"
            "leaky = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']['leaky_auc']\n"
            "order = ['race_only','demographic','demographic+SES','full_clinical']\n"
            "names = {'race_only':'Race only','demographic':'+ Demographics','demographic+SES':'+ SES proxies','full_clinical':'+ Clinical history'}\n"
            "xs = [names[k] for k in order]; ys = [ab[k]['auc_roc'] for k in order]\n"
            "fig, ax = plt.subplots()\n"
            "bars = ax.bar(xs, ys, color=PALETTE['blue'])\n"
            "for b, v in zip(bars, ys): ax.text(b.get_x()+b.get_width()/2, v+0.005, f'{v:.3f}', ha='center', fontweight='bold', fontsize=9)\n"
            "ax.axhline(0.5, ls=':', color=PALETTE['grey']); ax.axhline(leaky, ls='--', color=PALETTE['red'])\n"
            "ax.text(0, leaky+0.006, f'leaky post-delivery model ({leaky:.3f})', color=PALETTE['red'], fontsize=9)\n"
            "ax.set_ylim(0.45, 0.97)\n"
            "style(ax, 'Each clean feature layer adds little; the intrinsic ceiling is modest', 'Feature set (cumulative)', 'Held-out AUC-ROC')\n"
            "plt.xticks(rotation=12); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive: hover for AUC and feature count at each layer.\n"
            "fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=PALETTE['blue'], customdata=[ab[k]['n_features'] for k in order],\n"
            "    text=[f'{v:.3f}' for v in ys], textposition='outside',\n"
            "    hovertemplate='%{x}: AUC %{y:.3f}<br>%{customdata} features<extra></extra>'))\n"
            "fig.add_hline(y=0.5, line_dash='dot', line_color=PALETTE['grey'], annotation_text='chance')\n"
            "fig.add_hline(y=leaky, line_dash='dash', line_color=PALETTE['red'], annotation_text=f'leaky ({leaky:.3f})')\n"
            "ptmpl(fig, 'Each clean feature layer adds little; the intrinsic ceiling is modest', 'Feature set (cumulative)', 'Held-out AUC-ROC')\n"
            "fig.update_yaxes(range=[0.45, 0.97]); fig.show()"),
        md("**Read the bars.** Race alone is near chance (AUC about 0.55), so the model cannot "
           "reconstruct the disparity from race, which is the point. Demographics and SES each add a "
           "sliver; clinical history adds the most, landing the clean model near 0.63. That is the honest "
           "ceiling, a full 0.28 AUC below the leaky mirage. Next we build calibrated baselines on this "
           "clean feature set." + AUTHOR),
    ]


def nb_04():
    return [
        title_block("04", "Baselines and Calibration",
            "Three baselines (logistic regression as our calibration reference, a decision tree, and a "
            "random forest), each with balanced class weights and isotonic recalibration. The headline "
            "lesson is about calibration, and a subtle trap inside it."),
        md(contents([("smote", "Why class weights, not SMOTE"),
                     ("results", "Results and the qualification that matters"),
                     ("split", "The honest evaluation split")])),
        code(SETUP),
        md(anchor("smote", "Why class weights, not SMOTE") + "\n\n"
           "Preterm birth is rare (about 9%), so the instinct is to oversample the minority class with "
           "SMOTE. We deliberately do not: synthetic oversampling inflates apparent performance while "
           "[systematically destroying probability calibration](https://academic.oup.com/jamia/article/29/9/1525/6605096), "
           "and calibration is the entire foundation of the fairness argument to come. Balanced **class "
           "weights** keep the decision boundary sensible without distorting predicted probabilities."),
        md(anchor("results", "Results and the qualification that matters") + "\n\n"
           "On the held-out partition the random forest is the best baseline (AUC-PR 0.175, "
           "AUC-ROC 0.651); logistic regression trails at 0.167 / 0.633. After isotonic recalibration "
           "every model has a very low uniform-bin **ECE (about 0.001)**, and calibration holds across "
           "race (ECE < 0.003 per group).\n\n"
           "> **The honest qualification.** Roughly **85% of predictions fall within 5 points of the "
           "~9% base rate**. A low ECE therefore means the scores are well-calibrated *in aggregate*, the "
           "predicted 9% really do come true about 9% of the time, but it does **not** mean the model "
           "separates individuals well. Good calibration is necessary for trustworthy population-level "
           "use; it is not a license to read an individual risk score off the model."),
        code(
            "mf = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']\n"
            "print(f\"Aggregate ECE (uniform bins)        : ~{mf['ece']:.3f}\")\n"
            "print(f\"Predictions within 5 pp of base rate: ~{mf['fraction_near_base_rate']*100:.0f}%\")\n"
            "print('Interpretation: calibrated in aggregate; NOT a reliable individual risk score.')"),
        md(anchor("split", "The honest evaluation split") + "\n\n"
           "All numbers above are reported on the untouched `held_out_final` partition, computed live "
           "from the dataset so you can see its size."),
        code(
            "ho = df[df.split == 'held_out_final']\n"
            "print(f'Held-out rows      : {len(ho):,}')\n"
            "print(f'Held-out preterm   : {ho.preterm.mean()*100:.2f}%  (matches the overall base rate)')\n"
            "print('Never used for tuning, calibration, or threshold selection.')"),
        md("**Takeaway.** Calibration-first baselines are set and honestly qualified. Can gradient "
           "boosting push past this ceiling?" + AUTHOR),
    ]


def nb_05():
    return [
        title_block("05", "Gradient Boosting, Optuna, and the Tree Field",
            "Gradient-boosted trees are the [expected state of the art](https://arxiv.org/abs/2207.08815) "
            "on tabular data. We tune XGBoost and LightGBM with Optuna, isotonic-calibrate on a held-aside "
            "split, and report only on the untouched held-out partition."),
        md(contents([("field", "The whole tree field, benchmarked honestly"),
                     ("flat", "The finding is the flatness")])),
        code(SETUP),
        md(anchor("field", "The whole tree field, benchmarked honestly") + "\n\n"
           "To know whether any model choice matters, we benchmark the entire competitive field (XGBoost, "
           "LightGBM, CatBoost, random forest, plus stacked and mean ensembles) under one identical, "
           "leakage-controlled, calibrated protocol. The result is read live from the committed "
           "benchmark JSON produced by the tested modeling script."),
        code(
            "bench = json.loads((REPORTS/'phase56_benchmark.json').read_text())\n"
            "res = bench['results']\n"
            "models = sorted(res, key=lambda m: res[m]['auc_roc'])\n"
            "aucs = [res[m]['auc_roc'] for m in models]\n"
            "cols = [PALETTE['green'] if m == bench['best'] else PALETTE['blue'] for m in models]\n"
            "fig, ax = plt.subplots()\n"
            "bars = ax.barh(models, aucs, color=cols)\n"
            "for b, v in zip(bars, aucs): ax.text(v+0.0006, b.get_y()+b.get_height()/2, f'{v:.4f}', va='center', fontsize=9)\n"
            "ax.set_xlim(0.64, max(aucs)+0.004)\n"
            "style(ax, f\"The whole field clusters within {bench['auc_roc_spread']:.3f} AUC of the leader\", 'Held-out AUC-ROC', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive: hover for AUC-PR, ECE, Brier behind each model.\n"
            "fig = go.Figure(go.Bar(x=aucs, y=models, orientation='h', marker_color=cols,\n"
            "    customdata=[[res[m]['auc_pr'], res[m]['ece']] for m in models],\n"
            "    text=[f'{v:.4f}' for v in aucs], textposition='outside',\n"
            "    hovertemplate='%{y}<br>AUC-ROC %{x:.4f}<br>AUC-PR %{customdata[0]:.4f}<br>ECE %{customdata[1]:.4f}<extra></extra>'))\n"
            "ptmpl(fig, f\"The whole field clusters within {bench['auc_roc_spread']:.3f} AUC of the leader\", 'Held-out AUC-ROC', '')\n"
            "fig.update_xaxes(range=[0.64, max(aucs)+0.004]); fig.show()"),
        md(anchor("flat", "The finding is the flatness") + "\n\n"
           "Across six very different learners the AUC-ROC spread is only about **0.008**. CatBoost edges "
           "ahead by a whisker, but the Optuna-tuned XGBoost remains our reference primary model for its "
           "transparency and marginally best AUC-PR. Once leakage is controlled, model choice and tuning "
           "buy almost nothing: the bottleneck is the data, exactly as the weak correlations in "
           "[notebook 02](02_eda.ipynb) predicted. Deep learning is next, as an honest benchmark." + AUTHOR),
    ]


def nb_06():
    return [
        title_block("06", "Deep Learning: an Honest Benchmark",
            "It would be easy to bolt on a neural network for the resume line. Instead we make a reasoned, "
            "documented decision, and explain why that decision is itself the methodologically correct "
            "move here."),
        md(contents([("evidence", "The evidence on tabular deep learning"),
                     ("decision", "The decision, and why it is the honest one")])),
        md(anchor("evidence", "The evidence on tabular deep learning") + "\n\n"
           "[Grinsztajn et al. (NeurIPS 2022)](https://arxiv.org/abs/2207.08815) show, across 45 "
           "datasets, that gradient-boosted trees remain state of the art on tabular data and that their "
           "edge survives extensive tuning. Tree models also natively handle the mixed-type, "
           "missing-heavy, weakly-informative features that birth certificates produce, exactly the "
           "missingness we quantified in [notebook 01](01_data.ipynb)."),
        md(anchor("decision", "The decision, and why it is the honest one") + "\n\n"
           "FT-Transformer and TabNet are entirely legitimate to implement. But consider the situation we "
           "are in: the whole tree field is already pinned at the administrative-data ceiling (about 0.65 "
           "AUC-ROC, [notebook 05](05_boosting.ipynb)), a stacked ensemble adds nothing "
           "([notebook 07](07_ensemble.ipynb)), and the ceiling probe "
           "([notebook 03](03_features_leakage.ipynb)) shows the signal simply is not in the features. A "
           "deep model therefore carries a real wall-clock and complexity cost for a confidently-expected "
           "non-win.\n\n"
           "So it is **deferred, not dropped** (DECISION_LOG D34/D36), and we say so plainly rather than "
           "ship a token under-tuned network and over-interpret a noisy number. The methodological point "
           "is the deliverable: on this problem the bottleneck is the information content of "
           "administrative birth records, not model capacity. No architecture recovers signal that is not "
           "in the data.\n\n"
           "*This is what responsible ML looks like: the discipline to not add a model when the evidence "
           "says it will not help, and to document the reasoning so a reviewer can check it.*" + AUTHOR),
    ]


def nb_07():
    return [
        title_block("07", "Ensembling and Model Selection",
            "If no single model can break the ceiling, can a combination? We test an out-of-fold stacked "
            "logistic meta-learner over the calibrated base models, plus a simple mean ensemble, on the "
            "untouched held-out partition."),
        md(contents([("result", "Does combining models help?"),
                     ("selection", "Model selection")])),
        code(SETUP),
        md(anchor("result", "Does combining models help?")),
        code(
            "bench = json.loads((REPORTS/'phase56_benchmark.json').read_text())\n"
            "res = bench['results']\n"
            "best_single = max((m for m in res if 'ensemble' not in m), key=lambda m: res[m]['auc_roc'])\n"
            "print(f\"Best single model : {best_single} (AUC-ROC {res[best_single]['auc_roc']:.4f}, ECE {res[best_single]['ece']:.4f})\")\n"
            "for ens in ('stacked_ensemble', 'mean_ensemble'):\n"
            "    d = res[ens]\n"
            "    print(f\"{ens:<17}: AUC-ROC {d['auc_roc']:.4f} ({d['auc_roc']-res[best_single]['auc_roc']:+.4f} vs best single), ECE {d['ece']:.4f}\")"),
        md("The stacked ensemble's AUC-ROC is statistically indistinguishable from the best single "
           "booster, and it *worsens* calibration (ECE about 0.008 vs 0.001) by stacking on a "
           "meta-learner. With the ceiling already reached, combining models adds complexity and a "
           "calibration cost for no discrimination gain. That a carefully stacked ensemble cannot beat a "
           "single tuned tree is itself the informative result: independent confirmation that the ceiling "
           "is set by the information in the data, not by any one model's limitations."),
        md(anchor("selection", "Model selection") + "\n\n"
           "We carry the Optuna-tuned **XGBoost** forward as the primary model for the fairness audit: it "
           "ties for best AUC-PR, keeps ECE near 0.001, and is the most transparent and explainable "
           "option, which matters enormously for an equity analysis where every claim must be auditable. "
           "Next, the real question of this project: is it, and is the world it models, fair?" + AUTHOR),
    ]


def nb_08():
    return [
        title_block("08", "Fairness Audit and Mitigation",
            "Hand-rolled, fully-tested fairness metrics (cross-checked against Fairlearn): demographic "
            "parity, equal opportunity, disparate impact, and calibration-by-group, each with a bootstrap "
            "confidence interval and a stratified-permutation p-value, Benjamini-Hochberg corrected."),
        md(contents([("result", "The result is the opposite of the naive worry"),
                     ("mitigation", "Mitigation is a tradeoff, not a fix")])),
        code(SETUP),
        md(anchor("result", "The result is the opposite of the naive worry") + "\n\n"
           "The reflexive fear is that a model trained on unequal data will *miss* preterm cases for "
           "Black mothers. It does the opposite. At a single low screening threshold the model has "
           "**higher** sensitivity for higher-risk groups (equal-opportunity difference for NH Black "
           "about **+0.42**, all BH-corrected p = 0.002): it catches more real preterm cases for Black "
           "mothers, not fewer. The cost appears elsewhere, as **disparate impact**. We compute the "
           "underlying prevalence gap that drives it straight from the data:"),
        code(
            "pv = rate_by(df, 'mother_race_ethnicity').loc[['NH Black','NH White']]\n"
            "print('Underlying singleton preterm prevalence:')\n"
            "for r in ['NH Black','NH White']: print(f'  {r:<10}{pv.loc[r,\"rate\"]:.2f}%  (n={int(pv.loc[r,\"n\"]):,})')\n"
            "mf = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']\n"
            "vals = [1.0, mf['disparate_impact_black']]\n"
            "fig, ax = plt.subplots(figsize=(7.6, 4.2))\n"
            "bars = ax.bar(['Detection\\n(equal opportunity ok)', 'Flagging frequency\\n(disparate impact)'], vals,\n"
            "              color=[PALETTE['green'], PALETTE['red']])\n"
            "ax.axhline(1.0, ls=':', color=PALETTE['grey'])\n"
            "for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.04, f'{v:.2f}x', ha='center', fontweight='bold')\n"
            "style(ax, 'One threshold: higher detection bought with more over-flagging', '', 'Ratio, NH Black vs NH White')\n"
            "ax.set_ylim(0, mf['disparate_impact_black']+0.4); plt.tight_layout(); plt.show()"),
        md("NH Black mothers are flagged about **2.9 times** as often as White mothers. That ratio is not "
           "a bug in the model; it reflects the genuinely higher underlying prevalence shown above (about "
           "12.9% vs 7.8%). The tension between higher detection and higher flagging is the entire ethical "
           "problem. Throughout, **race is a marker of exposure to racism, not a biological cause** of "
           "preterm birth, and the audit never sets a person-level decision rule by race."),
        md(anchor("mitigation", "Mitigation is a tradeoff, not a fix") + "\n\n"
           "Post-processing to equalize opportunity with **race-specific thresholds** (the experiment "
           "documented in the model card, using per-group thresholds derived on a held-aside split) cuts "
           "NH Black disparate impact from about **2.69x to 1.11x**. That 2.69x baseline differs slightly "
           "from the ~2.9x single-threshold headline above precisely because it uses its own per-group "
           "thresholds; the point is the direction and size of the reduction, not the third decimal. But "
           "a race-specific decision rule *is* **disparate treatment**, in direct legal and ethical "
           "tension with disparate-impact doctrine. You can equalize error rates or equalize treatment, "
           "not both. We present the mitigation as a documented tradeoff, never a recommendation, and the "
           "companion dashboard deliberately exposes no race-specific thresholds and no individual risk "
           "calculator. Next we ask *why* the gap exists, and how much of it anything we measured can "
           "explain." + AUTHOR),
    ]


def nb_09():
    return [
        title_block("09", "Explainability and Decomposing the Gap",
            "Global SHAP to verify *what* the model uses, then a g-computation decomposition of the "
            "Black-White gap to ask *how much* of it measured factors explain, with the mandatory "
            "structural-racism caveat."),
        md(contents([("shap", "SHAP: no leakage feature is sneaking in"),
                     ("decomp", "Decomposition: measured SES explains at most a third"),
                     ("intersectional", "The intersectional confirmation"),
                     ("weathering", "Why? The weathering hypothesis")])),
        code(SETUP),
        md(anchor("shap", "SHAP: no leakage feature is sneaking in") + "\n\n"
           "Global SHAP importances confirm the model leans on legitimate pre-delivery features: prior "
           "live births, the medical-risk composite, BMI, maternal age, prior preterm birth, and marital "
           "status. No outcome-entangled variable dominates, independent evidence that the leakage gates "
           "from [notebook 03](03_features_leakage.ipynb) held. Reassuringly, this is exactly the set of "
           "features the bivariate EDA flagged as the strongest real signals."),
        md(anchor("decomp", "Decomposition: measured SES explains at most a third") + "\n\n"
           "A g-computation decomposition asks: if Black mothers had the same measured SES distribution "
           "(education, payment source, WIC, prenatal care) as White mothers, how much of the gap would "
           "close?"),
        code(
            "mf = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']\n"
            "shares = [mf['explained_share_primary']*100, mf['unexplained_share_primary']*100]\n"
            "fig, ax = plt.subplots(figsize=(7, 4.6))\n"
            "bars = ax.bar(['Explained by\\nmeasured SES', 'Unexplained\\n(lower bound)'], shares,\n"
            "              color=[PALETTE['green'], PALETTE['red']])\n"
            "for b, v in zip(bars, shares): ax.text(b.get_x()+b.get_width()/2, v+1, f'{v:.0f}%', ha='center', fontweight='bold')\n"
            "style(ax, f\"Measured SES explains at most a third of the raw {mf['raw_black_white_gap_pp']:.1f} pp gap\", '', 'Share of raw gap (%)')\n"
            "ax.set_ylim(0, 80); plt.tight_layout(); plt.show()"),
        md(anchor("intersectional", "The intersectional confirmation") + "\n\n"
           "The decomposition and the EDA agree. If SES drove the gap, it would shrink within education "
           "strata. We compute the gap at each education level directly from the data."),
        code(
            "d = df.dropna(subset=['preterm','meduc','mother_race_ethnicity'])\n"
            "d = d[d.mother_race_ethnicity.isin(['NH Black','NH White'])].assign(meduc=lambda x: x.meduc.astype(int))\n"
            "g = d.groupby(['meduc','mother_race_ethnicity']).preterm.mean().unstack()*100\n"
            "gap = (g['NH Black'] - g['NH White'])\n"
            "fig, ax = plt.subplots()\n"
            "ax.bar([EDU[i] for i in gap.index], gap.values, color=PALETTE['red'])\n"
            "for i, v in enumerate(gap.values): ax.text(i, v+0.06, f'{v:.1f}', ha='center', fontsize=8)\n"
            "style(ax, 'Black-White preterm gap by education: flat, then widening', 'Maternal education', 'Gap (pp)')\n"
            "plt.xticks(rotation=35, ha='right'); ax.set_ylim(0, gap.max()+0.6); plt.tight_layout(); plt.show()\n"
            "print(f'Gap at <8th grade: {gap.iloc[0]:.1f} pp   |   Gap at doctorate: {gap.iloc[-1]:.1f} pp')"),
        md("The gap is flat-to-widening across all eight levels, from about +3.7 pp among mothers with "
           "less than an 8th-grade education to about +4.8 pp among mothers with a doctorate. It does not "
           "close; it grows."),
        md(anchor("weathering", "Why? The weathering hypothesis") + "\n\n"
           "Epidemiology has a name for this pattern. Arline Geronimus's "
           "**[weathering hypothesis](https://en.wikipedia.org/wiki/Weathering_hypothesis)** proposes "
           "that the chronic physiological stress of lifelong exposure to racism produces cumulative "
           "**allostatic load** that erodes reproductive health, and that, unlike material hardship, this "
           "exposure is not bought off by a degree or a paycheck. The empirical record agrees: the "
           "Black-White preterm gap "
           "[persists among college-educated, privately-insured women](https://pmc.ncbi.nlm.nih.gov/articles/PMC7654959/), "
           "and a [2021 study of college-educated mothers](https://onlinelibrary.wiley.com/doi/10.1111/ppe.12772) "
           "ties the residual directly to experiences of racism. The March of Dimes "
           "[consensus statement](https://www.frontiersin.org/journals/reproductive-health/articles/10.3389/frph.2021.684207/full) "
           "and a [review of racial discrimination and birth outcomes](https://pmc.ncbi.nlm.nih.gov/articles/PMC5388001/) "
           "reach the same conclusion.\n\n"
           "> **Mandatory causal caveat.** Education, payment source, and WIC are themselves shaped by "
           "structural racism, so adjusting for them over-subtracts: the explained share is an "
           "overstatement and the unexplained residual is a **lower bound** on the structural "
           "contribution. Everything here is association, not proof of mechanism. **Race is a marker of "
           "exposure to racism, not a biological cause of preterm birth.**" + AUTHOR),
    ]


def nb_10():
    return [
        title_block("10", "Findings, Policy, and Limitations",
            "What the data say, what they cannot say, and where that points. The exploration produced five "
            "findings (F12 to F16) beyond the original modeling plan, the mark of genuine data science "
            "rather than confirmation of a script."),
        md(contents([("findings", "The five exploration findings"),
                     ("clusters", "Latent risk is clinical, not racial"),
                     ("policy", "Policy reading, with causal humility"),
                     ("limits", "Limitations")])),
        code(SETUP),
        md(anchor("findings", "The five exploration findings") + "\n\n"
           "- **F12, Education does not close the gap.** College-educated NH Black mothers have a higher "
           "preterm rate than HS-or-less NH White mothers; the gap is widest at a doctorate "
           "([notebook 09](09_shap_decomposition.ipynb)).\n"
           "- **F13, No large national COVID-era shift, but the direction matches the literature.** The "
           "annual signal is nearly flat; a small 2020 dip and 2021 rebound are visible and consistent "
           "with published monthly findings that annual aggregation dilutes "
           "([notebook 02](02_eda.ipynb)).\n"
           "- **F14, Latent risk is clinical, not racial.** Unsupervised clusters span a roughly 4x range "
           "in preterm rate, organized by prior preterm birth, BMI, and medical-risk count; every "
           "high-risk cluster is NH-White-plurality, and weak separation (silhouette about 0.25) means "
           "risk is a continuum, not crisp racial subgroups.\n"
           "- **F15, A quantified ceiling.** Race alone predicts at near chance (AUC 0.551); all clean "
           "features together reach only about 0.634 ([notebook 03](03_features_leakage.ipynb)).\n"
           "- **F16, The tree field plateaus.** CatBoost, XGBoost, LightGBM, a random forest, and both "
           "ensembles cluster within 0.008 AUC ([notebook 05](05_boosting.ipynb))."),
        md(anchor("clusters", "Latent risk is clinical, not racial") + "\n\n"
           "Unsupervised KMeans clusters (from the exploration script) sort births by clinical and "
           "behavioral profile, not by race."),
        code(
            "cl = sorted([c for c in json.loads((REPORTS/'dashboard_data.json').read_text())['clusters'] if c['n']>=100], key=lambda c: c['preterm_rate'])\n"
            "xs = [f\"Cluster {c['cluster']}\" for c in cl]; ys = [c['preterm_rate']*100 for c in cl]; ns = [c['n'] for c in cl]\n"
            "fig, ax = plt.subplots()\n"
            "bars = ax.bar(xs, ys, color=PALETTE['purple'])\n"
            "for b, v, n in zip(bars, ys, ns): ax.text(b.get_x()+b.get_width()/2, v+0.3, f'{v:.1f}%\\nn={n:,}', ha='center', fontsize=8)\n"
            "style(ax, 'Unsupervised clusters span a ~4x range in preterm rate', 'Feature-space cluster (KMeans)', 'Preterm rate (%)')\n"
            "ax.set_ylim(0, max(ys)+4); plt.tight_layout(); plt.show()"),
        md(anchor("policy", "Policy reading, with causal humility") + "\n\n"
           "1. **Targeting only measured SES/access factors would close at most a third to a half of the "
           "gap.** The majority points to structural drivers not on the birth certificate: neighborhood "
           "deprivation, chronic stress, and racism-mediated pathways "
           "([allostatic-load review](https://pmc.ncbi.nlm.nih.gov/articles/PMC5388001/)).\n"
           "2. **The model is a population-level diagnostic, not an individual risk scorer.** Its honest "
           "value is surfacing and quantifying disparities, not triaging patients.\n"
           "3. **Equity is a value judgment the data can frame but not resolve.** The equal-opportunity "
           "versus disparate-impact tension ([notebook 08](08_fairness.ipynb)) requires a human, "
           "democratic decision about which error to bear."),
        md(anchor("limits", "Limitations") + "\n\n"
           "- **Modest discrimination.** AUC about 0.66; calibration is aggregate-only, not individual.\n"
           "- **No geography.** Public-use files carry no state or county identifiers (post-2005).\n"
           "- **Representative samples, not the full census.** Per-year national rates were validated "
           "against published NVSS figures.\n"
           "- **Associational throughout.** No causal claim is made; the explained share is an upper "
           "bound and the structural residual a lower bound.\n"
           "- **Not a clinical tool.** Educational and research use only.\n\n"
           "### Closing\n\n"
           "The most defensible sentence this project can produce is also its thesis: *preterm birth is "
           "only modestly predictable from what we record, the racial disparity is large and durable, and "
           "honest ML's contribution is to measure that disparity precisely and refuse to pretend it has "
           "explained it away.* Thank you for reading." + AUTHOR),
    ]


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
