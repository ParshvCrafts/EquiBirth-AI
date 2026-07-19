"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Compile the EquiBirth storytelling notebooks (00-10) from the REAL processed dataset.

These read like a working data scientist's lab notebook, not a slide deck. Each notebook is
self-contained (it loads the data and shows a fresh df.sample() of real rows), computes every number
live with pandas, hunts for biases / outliers / sentinels, runs hypothesis tests where a claim deserves
one, and narrates the thought process in the author's voice. Only the trained-model result notebooks
(04-08) additionally read committed metric JSON in reports/, because those numbers come from the tested
modeling scripts rather than a one-line pandas call.

House style:
  - Navigation INSIDE a notebook uses section anchors (a Contents list of #anchors); cross-notebook
    wayfinding is a single discreet Previous/Next line.
  - Figures: the takeaway is the title, both axes are labelled, the palette is Okabe-Ito colorblind-safe,
    and there is NO grey caption box on the canvas. Marquee charts ship a static matplotlib figure plus
    an interactive Plotly companion.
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
          "[LinkedIn](https://www.linkedin.com/in/parshv-patel-65a90326b/)*  \n")

NOTEBOOKS = [
    ("00", "overview", "Overview and the Problem"),
    ("01", "data", "The Data: Provenance, Dictionary, and Honest Limits"),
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
    lines = ["### Contents", ""]
    lines += [f"{i}. [{label}](#{a})" for i, (a, label) in enumerate(items, 1)]
    return "\n".join(lines)


def anchor(a: str, title: str) -> str:
    return f'<a id="{a}"></a>\n## {title}'


SETUP = """\
# Setup. We load the real processed dataset and compute everything in this notebook live from it.
# (The trained-model metric notebooks also read committed JSON in reports/, because those numbers come
# from the tested modeling scripts.) scipy is imported for the hypothesis tests we run along the way.
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
from scipy import stats

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
RNG = 7  # fixed seed so every df.sample() below is reproducible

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
# Published total U.S. births (NCHS final; 2024 provisional). Singletons are about 96.8% of births.
PUBLISHED_BIRTHS = {2019: 3747540, 2020: 3613647, 2021: 3664292, 2022: 3667758,
                    2023: 3596017, 2024: 3600000}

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
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    return ax

pio.renderers.default = "notebook_connected"  # small files; interactive in Jupyter / nbviewer

def ptmpl(fig, title, xtitle, ytitle, height=440):
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color=PALETTE["ink"])),
        xaxis_title=xtitle, yaxis_title=ytitle, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=PALETTE["ink"]),
        margin=dict(l=60, r=30, t=60, b=50), height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0, font=dict(color=PALETTE["ink"])))
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.update_yaxes(showgrid=True, gridcolor="#ECECEC", zeroline=False)
    return fig

def rate_by(frame, col, dropna_target=True):
    \"\"\"Preterm rate (%) and count for any grouping column. The workhorse of the whole EDA.\"\"\"
    d = frame.dropna(subset=["preterm"]) if dropna_target else frame
    g = d.groupby(col)["preterm"].agg(rate="mean", n="size")
    g["rate"] = g["rate"] * 100
    return g
"""

SAMPLE_MD = ("### First, a look at the raw material\n\n"
             "Every notebook in this series stands on its own, so we begin the same way a real analysis "
             "session does: load the table and look at a handful of actual rows. One record is one "
             "singleton birth.")
SAMPLE_CODE = "df[CORE].sample(5, random_state=RNG)"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


def title_block(num: str, title: str, lead: str) -> nbf.NotebookNode:
    return md(f"# {num}. {title}\n\n{prevnext(num)}\n\n{lead}")


def setup_cells() -> list:
    """Split the setup into short, documented chunks so no single cell is a wall of code.

    Rather than maintain the chunks separately (and risk drift), we slice the one SETUP string at known
    section boundaries and put a short markdown explanation above each piece.
    """
    s = SETUP
    imports = s[:s.index("DATA = Path")].rstrip()
    load = s[s.index("DATA = Path"):s.index("PALETTE = {")].rstrip()
    palette = s[s.index("PALETTE = {"):s.index("plt.rcParams")].rstrip()
    style_ = s[s.index("plt.rcParams"):s.index("pio.renderers")].rstrip()
    plotly_helper = s[s.index("pio.renderers"):s.index("def rate_by")].rstrip()
    rate_helper = s[s.index("def rate_by"):].rstrip()
    return [
        md("### Setup\n\nA short, documented setup so the rest of the notebook reads cleanly. First the "
           "imports and display options. `scipy` is here because we run real hypothesis tests later, and "
           "we fix a random seed so every `df.sample()` below is reproducible."),
        code(imports),
        md("Load the processed table once. The full matrix has 108 columns, but most are one-hot dummies "
           "(race, race x education, payment), so we keep a readable `CORE` slice of the human-meaningful "
           "fields for exploration, plus the published national birth totals we will validate against."),
        code(load),
        md("A colorblind-safe palette (the Okabe-Ito set), reused on every figure so the series looks "
           "like one piece. We give the four largest race groups distinct colors and leave the rest grey "
           "to keep attention where the data are most reliable."),
        code(palette),
        md("Matplotlib house style, plus a tiny `style()` helper so every static figure gets a "
           "takeaway-as-title and labelled axes without repeating boilerplate."),
        code(style_),
        md("Marquee charts also get an interactive Plotly companion, so `ptmpl()` gives those figures the "
           "same dark-text, low-clutter house style."),
        code(plotly_helper),
        md("Finally, the one helper we lean on most: `rate_by()` returns the preterm rate and count for "
           "any grouping column. It is the workhorse of the entire EDA, so it is worth reading once."),
        code(rate_helper),
    ]


def opener(num: str, title: str, lead: str, toc: list) -> list:
    """Standard top of a notebook: title, contents (within-notebook anchors), chunked setup, df.sample()."""
    return [title_block(num, title, lead), md(contents(toc)), *setup_cells(),
            md(SAMPLE_MD), code(SAMPLE_CODE)]


# ============================================================================= per-notebook content
def nb_00():
    cells = opener("00", "Overview and the Problem",
        "**EquiBirth AI** asks two questions of nearly two million U.S. birth records: how well can we "
        "predict preterm birth before delivery, and how equitable are the outcomes? This notebook frames "
        "the problem, shows the data we will use, and states the honest thesis the rest of the series "
        "defends.",
        [("why", "Why preterm birth, and why equity"), ("dataset", "The dataset at a glance"),
         ("traps", "The two traps this project avoids"), ("thesis", "The thesis in one picture")])
    cells += [
        md(anchor("why", "Why preterm birth, and why equity") + "\n\n"
           "**Preterm birth**, delivery before 37 completed weeks, is the leading cause of neonatal death "
           "and a major driver of lifelong neurodevelopmental and cardiometabolic disease. In the United "
           "States it is also one of the most durable racial inequities in public health. Non-Hispanic "
           "(NH) Black infants are born preterm far more often than NH White infants, and Black women die "
           "of pregnancy-related causes at "
           "[more than three times](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/) "
           "the rate of White women, a gap that does not close with education or income.\n\n"
           "Sources: [CDC/NCHS NVSS](https://www.cdc.gov/nchs/data/vsrr/vsrr038.pdf), "
           "[March of Dimes](https://www.marchofdimes.org/peristats/data), "
           "[KFF](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/)."),
        md(anchor("dataset", "The dataset at a glance") + "\n\n"
           "We just saw five rows. Now the shape of the whole thing, computed live so there is nothing to "
           "take on faith."),
        code(
            "rate = df['preterm'].mean() * 100\n"
            "print(f'Rows (singleton births) : {len(df):,}')\n"
            "print(f'Columns (features)      : {df.shape[1]}')\n"
            "print(f'Years covered           : {df.birth_year.min()} to {df.birth_year.max()}')\n"
            "print(f'Overall preterm rate    : {rate:.2f}%  (a rare, imbalanced outcome)')\n"
            "print(f'Race/ethnicity groups   : {df.mother_race_ethnicity.nunique(dropna=True)}')"),
        md("Nearly two million births, an 8.9% preterm rate (about 1 in 11), and a handful of demographic "
           "and clinical fields per mother. A crucial honesty note before we go further: this is a "
           "validated representative sample of the national files, not the full census. [Notebook 01](01_data.ipynb) audits "
           "exactly what we have and why it is enough."),
        md(anchor("traps", "The two traps this project avoids") + "\n\n"
           "Most of the engineering discipline here exists to dodge two ways of fooling yourself with "
           "health ML:\n\n"
           "1. **Target leakage.** Variables recorded at or after delivery (birthweight, Apgar score, "
           "labor interventions) push the AUC to about 0.91 and are useless as predictors, because they "
           "are consequences of the outcome. A tested gate bars them ([notebook 03](03_features_leakage.ipynb)).\n"
           "2. **Over-claiming.** Honest administrative-data models top out around "
           "[AUC 0.62 to 0.70](https://www.mdpi.com/2079-9292/10/5/586). We report that plainly and "
           "qualify calibration as aggregate-only ([notebook 04](04_baselines.ipynb))."),
        md(anchor("thesis", "The thesis in one picture") + "\n\n"
           "The chart below is the whole argument: the leaky model (what not to do), the honest model "
           "(what we ship), and a coin flip, side by side."),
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
           "audit is the goal here, not a flashy over-fit number. Next we interrogate where the data come "
           "from, whether we actually gathered the right data, and how trustworthy each field is." + AUTHOR),
    ]
    return cells


def nb_01():
    cells = opener("01", "The Data: Provenance, Dictionary, and Honest Limits",
        "Before any analysis, three questions a careful scientist must answer: where did this data come "
        "from, did we actually gather the data we intended, and how much can we trust each field? This "
        "notebook is a provenance and data-quality audit, not a formality.",
        [("source", "Source: the U.S. vital statistics system"),
         ("audit", "A hard look: did we gather the right data?"),
         ("shape", "Shape, types, and missingness"),
         ("dictionary", "The feature dictionary and leakage classes"),
         ("biases", "Known biases in birth-certificate data"),
         ("splits", "The honest evaluation split")])
    cells += [
        md(anchor("source", "Source: the U.S. vital statistics system") + "\n\n"
           "The data are the **CDC/NCHS Natality public-use files**, distributed by the "
           "[NBER mirror](https://www.nber.org/research/data/vital-statistics-natality-birth-data). They "
           "are not a survey. They are a near-census assembled by the "
           "[National Vital Statistics System](https://www.cdc.gov/nchs/nvss/about_nvss.htm) (NVSS), in "
           "which NCHS contracts with the registration systems of the 50 states, DC, New York City, and "
           "five territories. Each birth generates a certificate; the clinical and demographic items come "
           "from the hospital's medical records and a maternal worksheet. Since 2016 every jurisdiction "
           "uses the [2003 revision](https://www.cdc.gov/nchs/nvss/revisions-of-the-us-standard-certificates-and-reports.htm) "
           "of the U.S. Standard Certificate of Live Birth, which is why our 2019 to 2024 window is "
           "internally consistent: every row is on the same form, with multi-race reporting under the "
           "1997 OMB standards. That consistency is not an accident we should ignore; it is what makes a "
           "six-year pooled analysis legitimate. One framing note we carry throughout: the familiar "
           "10.4% national preterm headline is an *all-births* figure. This project studies *singletons* "
           "only, whose rate is lower (about 8.9%) because multiple gestations, which are roughly 60% "
           "preterm, are excluded by design."),
        md(anchor("audit", "A hard look: did we gather the right data?") + "\n\n"
           "This deserves real scrutiny, because the data were pulled by an automated script in byte "
           "ranges, and an automated pull can silently grab the wrong thing. So let me state plainly what "
           "the original plan asked for, what we actually have, and whether the gap matters.\n\n"
           "**What the plan envisioned.** The initial sketch called for the full files for 2018 to 2022, "
           "framed as *about 18 million records*. **What we actually have** is 2019 to 2024 and a "
           "*representative spread sample*, not the full files. The full per-year CSV is roughly 2.2 GB "
           "and the NBER server throttles long transfers, so a naive full download times out. The "
           "ingestion takes ten 18 MB chunks at evenly spaced byte offsets across each file and "
           "concatenates them. That is a deliberate engineering choice, but it means three honest "
           "deviations from the plan: the year window shifted (2018 was dropped, 2023 and 2024 added), "
           "the scale is far smaller than 18 million, and the per-year sample is not a perfectly constant "
           "fraction. Let me quantify all three rather than wave them away."),
        code(
            "# How big is our sample relative to the true national totals? Compute the fraction per year.\n"
            "yr = df.groupby('birth_year').size()\n"
            "rows = []\n"
            "for y in sorted(PUBLISHED_BIRTHS):\n"
            "    singletons = PUBLISHED_BIRTHS[y] * 0.968  # singletons are ~96.8% of all births\n"
            "    rows.append({'year': y, 'our_sample': int(yr[y]), 'published_singletons': int(singletons),\n"
            "                 'fraction_%': round(yr[y] / singletons * 100, 1)})\n"
            "frac = pd.DataFrame(rows)\n"
            "sing_total = sum(PUBLISHED_BIRTHS.values()) * 0.968\n"
            "total_frac = df.shape[0] / sing_total * 100\n"
            "print(f'Overall, we hold {df.shape[0]:,} rows, about {total_frac:.1f}% of the '\n"
            "      f'~{sing_total/1e6:.1f}M singleton births (of ~{sum(PUBLISHED_BIRTHS.values())/1e6:.1f}M total births) in this window.')\n"
            "frac"),
        md("**Reading the audit honestly.** Three things stand out, and a careful analyst should not bury "
           "any of them.\n\n"
           "1. **We have about 8 to 10% of the data, not the full census, and certainly not 18 million "
           "rows.** That sounds alarming until you ask what the sample is *for*. For estimating rates and "
           "training a model whose ceiling is set by signal, not sample size (a point [notebook 02]"
           "(02_eda.ipynb) makes concrete), two million rows is plenty. We confirm representativeness the "
           "reproducible way, against the numbers this notebook actually computes: the per-race singleton "
           "rates we derive in [notebook 02](02_eda.ipynb) (NH White about 7.8%, NH Black about 12.9%, "
           "Hispanic about 8.7%) reproduce the published NVSS ordering and magnitudes, and our overall "
           "singleton rate of about 8.9% sits correctly *below* the 10.4% all-births NCHS headline "
           "because multiple gestations, which are roughly 60% preterm, are excluded by design.\n"
           "2. **The fraction is not constant across years** (2023 and 2024 are nearer 8%). This is the "
           "trap a hasty analyst falls into: it means *raw counts are not comparable across years*. If "
           "you plotted the number of preterm births per year you would see a fake decline that is purely "
           "an artifact of sampling fewer rows. Every cross-year comparison in this project therefore "
           "uses **rates**, never raw counts.\n"
           "3. **Byte-offset sampling assumes the file's rows are not strongly sorted by something that "
           "matters.** If the file were sorted by, say, gestational age, evenly spaced chunks could still "
           "be representative, but a head slice would not. We do not assume; we validate against published "
           "rates, and they match. The residual risk is small and is stated as a limitation, not hidden."),
        md(anchor("shape", "Shape, types, and missingness") + "\n\n"
           "With provenance settled, the mechanical inspection any analysis owes itself: dimensions, "
           "types, and where the holes are."),
        code(
            "print('Shape (rows, columns):', df.shape)\n"
            "print('Memory               :', f'{df.memory_usage(deep=True).sum()/1e6:.0f} MB')\n"
            "print('Dtype counts:'); print(df.dtypes.value_counts())\n"
            "# A compact, info()-style summary of the readable core (the other 90 columns are one-hot dummies):\n"
            "pd.DataFrame({'dtype': df[CORE].dtypes.astype(str), 'non_null': df[CORE].notna().sum(),\n"
            "              'pct_present': (df[CORE].notna().mean()*100).round(1),\n"
            "              'n_unique': df[CORE].nunique(dropna=True)})"),
        code(
            "miss = (df[CORE].isna().mean()*100).round(2)\n"
            "miss = miss[miss > 0].sort_values(ascending=False)\n"
            "fig, ax = plt.subplots(figsize=(8.4, 4.0))\n"
            "ax.barh(miss.index[::-1], miss.values[::-1], color=PALETTE['orange'])\n"
            "for i, v in enumerate(miss.values[::-1]): ax.text(v+0.1, i, f'{v:.1f}%', va='center', fontsize=9)\n"
            "style(ax, 'Missingness concentrates in a few fields, led by marital status', 'Missing (%)', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        md("**What the missingness is telling me.** `married` is blank for about 10% of rows. That is not "
           "random noise: a few reporting jurisdictions historically did not collect marital status the "
           "same way, so this is *missing not at random*, correlated with place. Everything else is under "
           "2%. The handling is per-variable: each NCHS 'unknown' sentinel is nulled individually, "
           "because a blanket rule like 'treat 9 as missing' would corrupt valid values such as nine "
           "prenatal visits. Tree models then consume the nulls natively; the linear baselines use median "
           "or indicator imputation. Missingness becomes information rather than a silent default."),
        md(anchor("dictionary", "The feature dictionary and leakage classes") + "\n\n"
           "What each core field means, where it comes from, and its leakage class, the single most "
           "important governance decision in the project:\n\n"
           "| Feature | Meaning | Source on the certificate | Leakage class |\n"
           "|---|---|---|---|\n"
           "| `mager` | Maternal age (years) | Mother's reported age | Pre-delivery |\n"
           "| `meduc` | Education, 1 (<8th grade) to 8 (doctorate) | Mother's education | Pre-delivery |\n"
           "| `bmi` | Pre-pregnancy body mass index | Height and pre-pregnancy weight (worksheet) | Pre-delivery |\n"
           "| `cig_0` | Cigarettes/day before pregnancy | Tobacco-use fields | Pre-delivery |\n"
           "| `priorlive` / `priordead` | Prior live births / prior deaths | Pregnancy history | Pre-delivery |\n"
           "| `married` | Marital status (1 = married) | Marital status | Pre-delivery |\n"
           "| `rf_pdiab` `rf_phype` `rf_ppterm` `rf_cesar` | Pre-pregnancy diabetes, hypertension, prior preterm, prior cesarean | Risk-factor checkboxes | Pre-delivery |\n"
           "| `medical_risk_count` | Count of the four risk flags above | Engineered composite | Pre-delivery |\n"
           "| `wic` | WIC nutrition-program participant | WIC field | Pre-delivery (SES proxy) |\n"
           "| `first_trimester_care` | Prenatal care began in trimester 1 | Month care began | Pre-delivery |\n"
           "| `pay` | Payment source (Medicaid, private, ...) | Principal source of payment | Pre-delivery (SES proxy) |\n"
           "| `mother_race_ethnicity` | Bridged race/ethnicity | Mother's race and Hispanic origin | Marker, never a cause |\n"
           "| `preterm` | **Target**: born before 37 weeks | Obstetric estimate `oegest_comb` | The outcome |\n\n"
           "Variables recorded at or after delivery (birthweight, Apgar, NICU) are tagged "
           "*outcome-entangled* and barred. Reverse-causal complications (eclampsia, gestational "
           "hypertension and diabetes) are also excluded because they often *cause* a medically-indicated "
           "early delivery."),
        md(anchor("biases", "Known biases in birth-certificate data") + "\n\n"
           "Birth certificates are a criterion standard because they are nearly universal and have been "
           "frequently validated, but 'validated' is not 'flawless'. A domain-aware analyst carries three "
           "specific caveats:\n\n"
           "1. **Race and ethnicity misclassification.** Self-reported race is highly accurate for White, "
           "Black, and Hispanic groups but materially less so for "
           "[American Indian / Alaska Native and NHOPI](https://www.cdc.gov/nchs/hus/sources-definitions/race.html), "
           "where misclassification can understate rates. Our NH AIAN and NH NHOPI estimates also rest on "
           "small samples (see the count below), so we read them with extra caution.\n"
           "2. **Self-reported anthropometrics.** NCHS quality studies explicitly "
           "[did not assess the maternal worksheet's height and weight]"
           "(https://www.cdc.gov/nchs/data/nvsr/nvsr65/nvsr65_06.pdf), so `bmi` is the least-audited "
           "clinical field. The sentinel codes we hunt for in [notebook 02](02_eda.ipynb) live here.\n"
           "3. **Checkbox underreporting.** Risk-factor checkboxes (`rf_*`) are known to undercount true "
           "prevalence, which biases their measured association toward zero. Any weak association we find "
           "is, if anything, a floor."),
        code(
            "small = df.dropna(subset=['preterm']).groupby('mother_race_ethnicity').size().sort_values()\n"
            "print('Sample size by group (smallest groups carry the most misclassification risk):')\n"
            "print(small.to_string())"),
        md(anchor("splits", "The honest evaluation split") + "\n\n"
           "Finally, to get an unbiased performance estimate we partition once, up front, and never let "
           "the held-out set inform any choice (tuning, calibration, threshold selection)."),
        code(
            "sizes = df['split'].value_counts()\n"
            "order = ['dev_train', 'dev_val', 'dev_test', 'held_out_final']\n"
            "for s in order: print(f'  {s:<16}{int(sizes[s]):>9,}  ({sizes[s]/len(df)*100:4.1f}%)')\n"
            "print('\\ndev_train: fit | dev_val: Optuna tuning | dev_test: calibration | held_out_final: report only')"),
        md("**Takeaway.** We know the data's origin, we have audited honestly that it is a validated ~10% "
           "spread sample rather than the full census, we have a leakage-tagged dictionary, and we carry "
           "three named biases forward. Now we let the data talk." + AUTHOR),
    ]
    return cells


def nb_02():
    cells = opener("02", "Exploratory Data Analysis",
        "This is the exploratory heart of the project. I work the way I actually explore: look at "
        "distributions, hunt for sentinels and outliers, form a hypothesis, test it, and only then "
        "believe it. Every number is computed live and commented in my own voice.",
        [("target", "How common is preterm birth?"), ("who", "Who is in the data? (univariate)"),
         ("outliers", "Hunting sentinels and outliers"), ("predict", "What predicts preterm? (bivariate)"),
         ("disparity", "The racial disparity, and a hypothesis test"),
         ("education", "Does education close the gap?"), ("covid", "A curious detour: where did COVID go?"),
         ("corr", "Correlations, significance vs effect size"), ("takeaways", "EDA takeaways")])
    cells += [
        md(anchor("target", "How common is preterm birth?") + "\n\n"
           "I always anchor on the outcome first. About 8.9% of singleton births are preterm. That "
           "imbalance is not a footnote: it means accuracy is a useless metric (a model that always says "
           "'not preterm' scores 91%), and it is why the whole project leans on AUC-PR and calibration "
           "instead."),
        code(
            "print('Overall preterm rate: {:.2f}%'.format(df.preterm.mean()*100))\n"
            "print('\\nBy year (rates, because raw counts are not comparable across years, see notebook 01):')\n"
            "print(rate_by(df, 'birth_year').round(2))"),
        md(anchor("who", "Who is in the data? (univariate)") + "\n\n"
           "Before relating anything to the outcome, I want to know who these mothers are. The describe "
           "table is also my first outlier radar: watch the max values."),
        code("df[['mager','meduc','bmi','cig_0','priorlive','medical_risk_count']].describe().round(2).T[['mean','std','min','50%','max']]"),
        md("Two things jump out of the `max` column immediately. `bmi` maxes at 99.9 and `cig_0` at 98. "
           "Those are not real measurements; they are NCHS 'not stated' sentinel codes masquerading as "
           "numbers. I will deal with them in the next section before they poison a single chart. For now, "
           "let me look at each genuine distribution on its own, one chart at a time."),
        md("**Maternal age.** I expect a roughly bell-shaped curve centered in the late twenties, with "
           "tails of teen and older mothers who carry different risk profiles."),
        code(
            "fig, ax = plt.subplots(figsize=(7.5, 3.6))\n"
            "ax.hist(df['mager'].dropna(), bins=range(12, 51), color=PALETTE['blue'])\n"
            "style(ax, 'Maternal age is centered near 29', 'Age (years)', 'Births')\n"
            "plt.tight_layout(); plt.show()"),
        md("**Pre-pregnancy BMI.** Here I deliberately filter out the values above 70, because the 99.9 "
           "sentinel would otherwise stretch the axis and hide the real shape. What remains should be "
           "right-skewed with a genuine obesity tail."),
        code(
            "fig, ax = plt.subplots(figsize=(7.5, 3.6))\n"
            "ax.hist(df['bmi'][df['bmi'] < 70].dropna(), bins=40, color=PALETTE['green'])\n"
            "style(ax, 'Pre-pregnancy BMI is right-skewed (sentinels removed)', 'BMI', 'Births')\n"
            "plt.tight_layout(); plt.show()"),
        md("**Maternal education.** A simple count by level, using the NCHS education codes mapped to "
           "readable labels. I expect mass at high-school-graduate and bachelor levels."),
        code(
            "ed = df['meduc'].dropna().astype(int).value_counts().sort_index()\n"
            "fig, ax = plt.subplots(figsize=(8.5, 3.6))\n"
            "ax.bar([EDU[i] for i in ed.index], ed.values, color=PALETTE['purple'])\n"
            "style(ax, 'Education concentrates at HS-grad and bachelor levels', '', 'Births')\n"
            "ax.tick_params(axis='x', rotation=40); plt.tight_layout(); plt.show()"),
        md("All three match expectations: age is bell-shaped, BMI is right-skewed with a real obesity "
           "tail, education piles up where the population does. Nothing preterm-specific yet; this is just "
           "the cast of characters. Now let me deal with those sentinels properly."),
        md(anchor("outliers", "Hunting sentinels and outliers") + "\n\n"
           "Let me actually quantify the sentinels and the implausible tails rather than eyeball them. A "
           "value being rare is fine; a value being *impossible* is a data-quality flag."),
        code(
            "n = len(df)\n"
            "print(f\"BMI >= 70 (sentinel/implausible): {int((df.bmi>=70).sum()):>6,}  ({(df.bmi>=70).mean()*100:.2f}%)\")\n"
            "print(f\"cig_0 >= 90 (sentinel codes)    : {int((df.cig_0>=90).sum()):>6,}  ({(df.cig_0>=90).mean()*100:.2f}%)\")\n"
            "print(f\"Maternal age <= 15              : {int((df.mager<=15).sum()):>6,}\")\n"
            "print(f\"Maternal age >= 45              : {int((df.mager>=45).sum()):>6,}\")\n"
            "print(f\"Prior live births >= 10         : {int((df.priorlive>=10).sum()):>6,}\")"),
        md("**My read.** The BMI and cigarette sentinels are small in share but would badly distort a mean "
           "or a histogram axis, so I exclude them from anything quantitative (and the feature pipeline "
           "nulls them upstream). The age and parity extremes are *plausible*: 13-year-old and 49-year-old "
           "mothers and grand-multiparas genuinely exist, and they are clinically high-risk, so I keep "
           "them. The discipline is to distinguish a sentinel (drop) from a rare-but-real value (keep), "
           "and to say which I did."),
        md(anchor("predict", "What predicts preterm? (bivariate)") + "\n\n"
           "Now the question that matters. My approach is the same for each candidate predictor: use the "
           "`rate_by()` helper to compute the preterm rate within each level, then let the gradient speak. "
           "I take the three I expect to matter most, one at a time."),
        md("**Prior preterm birth.** Clinically this is the single strongest known risk factor, so it is "
           "my first check. If our data are sound, a mother with a prior preterm birth should have a much "
           "higher rate."),
        code(
            "pp = rate_by(df, 'rf_ppterm')\n"
            "fig, ax = plt.subplots(figsize=(5.5, 3.6))\n"
            "ax.bar(['No prior\\npreterm', 'Prior\\npreterm'], pp['rate'].values, color=[PALETTE['grey'], PALETTE['red']])\n"
            "for i, v in enumerate(pp['rate'].values): ax.text(i, v+0.6, f'{v:.1f}%', ha='center', fontweight='bold')\n"
            "style(ax, 'A prior preterm birth more than triples the rate', '', 'Preterm rate (%)')\n"
            "plt.tight_layout(); plt.show()\n"
            "print(f\"Risk ratio: {pp.loc[1.0,'rate']/pp.loc[0.0,'rate']:.2f}x  ({pp.loc[1.0,'rate']:.1f}% vs {pp.loc[0.0,'rate']:.1f}%)\")"),
        md("**Medical-risk count.** This is an engineered composite (the sum of the four risk-factor "
           "flags). A real risk factor should show a *dose-response*: more flags, higher rate. A flat line "
           "would make me suspect the composite is poorly constructed."),
        code(
            "mr = rate_by(df, 'medical_risk_count')\n"
            "fig, ax = plt.subplots(figsize=(6.5, 3.6))\n"
            "ax.plot(mr.index, mr['rate'].values, marker='o', color=PALETTE['blue'], linewidth=2.4)\n"
            "for x, y in zip(mr.index, mr['rate'].values): ax.text(x, y+1.5, f'{y:.0f}%', ha='center', fontsize=9)\n"
            "style(ax, 'Medical-risk count shows a clean dose-response', 'Number of risk factors', 'Preterm rate (%)')\n"
            "plt.tight_layout(); plt.show()"),
        md("**Pre-pregnancy smoking.** A behavioral exposure. I define a smoker as 1 to 89 cigarettes "
           "per day, deliberately excluding the 98/99 sentinel codes I found earlier so they do not "
           "contaminate the comparison."),
        code(
            "sm = rate_by(df.assign(smoker=np.where(df.cig_0.between(1,89), 'Smoker', 'Non-smoker')), 'smoker')\n"
            "fig, ax = plt.subplots(figsize=(5.5, 3.6))\n"
            "ax.bar(sm.index, sm['rate'].values, color=[PALETTE['grey'], PALETTE['orange']])\n"
            "for i, v in enumerate(sm['rate'].values): ax.text(i, v+0.4, f'{v:.1f}%', ha='center', fontweight='bold')\n"
            "style(ax, 'Smoking lifts the preterm rate by about four points', '', 'Preterm rate (%)')\n"
            "plt.tight_layout(); plt.show()"),
        md("**The strongest real signals are clinical.** A prior preterm birth more than triples the rate "
           "(a 3.3x risk ratio), the medical-risk count shows the clean dose-response I hoped for "
           "(climbing toward 66% at four factors), and smoking adds about four points. These are the "
           "legitimate pre-delivery predictors, and SHAP in [notebook 09](09_shap_decomposition.ipynb) "
           "confirms the model leans on exactly them. Hold onto one thing though: even the strongest of "
           "these is a *group-level* gradient, not a sharp individual separator. That tension returns when "
           "we look at correlations."),
        md(anchor("disparity", "The racial disparity, and a hypothesis test") + "\n\n"
           "Here is the central equity fact. And here I refuse to eyeball it: a five-point gap could in "
           "principle be sampling noise, so I state a null hypothesis and test it. **H0:** NH Black and "
           "NH White mothers have the same singleton preterm rate. A two-proportion z-test settles it."),
        md("First, just plot the rates so we can see the ordering."),
        code(
            "rr = rate_by(df, 'mother_race_ethnicity').reindex(RACE_ORDER).dropna().sort_values('rate')\n"
            "fig, ax = plt.subplots()\n"
            "ax.barh(rr.index, rr['rate'].values, color=[RACE_COLOR[r] for r in rr.index])\n"
            "for i, v in enumerate(rr['rate'].values): ax.text(v+0.12, i, f'{v:.1f}%', va='center', fontweight='bold', fontsize=9)\n"
            "style(ax, 'NH Black mothers have the highest singleton preterm rate', 'Preterm rate (%)', '')\n"
            "ax.grid(axis='y'); ax.set_xlim(0, rr['rate'].max()*1.12); plt.tight_layout(); plt.show()"),
        md("The chart shows a five-point gap between NH Black and NH White mothers. But a difference on a "
           "sample, however visually striking, could in principle be noise. So I run the test I promised: "
           "a two-proportion z-test of whether the two rates are equal. I compute it by hand so every step "
           "is visible (pooled proportion, standard error, z, two-sided p)."),
        code(
            "d = df.dropna(subset=['preterm'])\n"
            "b = d[d.mother_race_ethnicity=='NH Black'].preterm\n"
            "w = d[d.mother_race_ethnicity=='NH White'].preterm\n"
            "p_pool = (b.sum() + w.sum()) / (len(b) + len(w))\n"
            "se = np.sqrt(p_pool * (1 - p_pool) * (1/len(b) + 1/len(w)))\n"
            "z = (b.mean() - w.mean()) / se\n"
            "pval = 2 * (1 - stats.norm.cdf(abs(z)))\n"
            "print(f'NH Black {b.mean()*100:.2f}% vs NH White {w.mean()*100:.2f}%  (gap {(b.mean()-w.mean())*100:.2f} pp)')\n"
            "print(f'Two-proportion z = {z:.1f}, p = {pval:.1e}  =>  reject H0 overwhelmingly')"),
        md("The z-statistic is about **86**, with a p-value indistinguishable from zero. The gap is not "
           "noise. Note the bias caveat from [notebook 01](01_data.ipynb): the NH AIAN and NH NHOPI bars "
           "rest on small samples and known misclassification, so I trust the Black, White, Hispanic, and "
           "Asian estimates most. And the framing that governs the whole project: **race is a marker of "
           "exposure to racism and structural barriers, not a biological cause** of preterm birth."),
        md(anchor("education", "Does education close the gap?") + "\n\n"
           "My first instinct, and probably yours, is that this is really a socioeconomic gap that would "
           "vanish if we compared mothers of the same education. Let me try to falsify the racial-gap "
           "story by stratifying on education."),
        md("I group by race and education level, take the preterm rate in each cell, and draw one line "
           "per race. If my socioeconomic hypothesis is right, the NH Black and NH White lines should "
           "converge as education rises."),
        code(
            "races = ['NH White', 'NH Black', 'Hispanic', 'NH Asian']\n"
            "piv = (d[d.mother_race_ethnicity.isin(races)].dropna(subset=['meduc'])\n"
            "        .assign(meduc=lambda x: x.meduc.astype(int))\n"
            "        .groupby(['mother_race_ethnicity', 'meduc']).preterm.mean() * 100)\n"
            "fig, ax = plt.subplots()\n"
            "for race in races:\n"
            "    s = piv[race].sort_index()\n"
            "    ax.plot([EDU[i] for i in s.index], s.values, marker='o', color=RACE_COLOR[race], linewidth=2.2, label=race)\n"
            "style(ax, 'The racial gap does not close as education rises', 'Maternal education', 'Preterm rate (%)')\n"
            "plt.xticks(rotation=35, ha='right'); ax.legend(frameon=False); plt.tight_layout(); plt.show()"),
        md("The lines do not converge. To make the point impossible to miss, let me compute the single "
           "starkest comparison: the rate for the *most* educated Black mothers (bachelor or higher) "
           "against the *least* educated White mothers (high school or less)."),
        code(
            "bc = d[(d.mother_race_ethnicity=='NH Black') & (d.meduc>=6)].preterm.mean()*100\n"
            "wl = d[(d.mother_race_ethnicity=='NH White') & (d.meduc<=3)].preterm.mean()*100\n"
            "print(f'College-educated NH Black: {bc:.1f}%   vs   HS-or-less NH White: {wl:.1f}%')"),
        md("**My hypothesis is falsified, and that is the finding.** Every NH Black line sits above every "
           "NH White line, and a college-educated NH Black mother has a *higher* preterm rate than a NH "
           "White mother who never finished high school. Education, the supposed great equalizer, does not "
           "equalize this. I follow the thread to the weathering hypothesis in "
           "[notebook 09](09_shap_decomposition.ipynb)."),
        md(anchor("covid", "A curious detour: where did COVID go?") + "\n\n"
           "With a 2019 to 2024 window I could not resist asking: did the pandemic move preterm birth? "
           "Published work found a real signal, a "
           "[5 to 6% national decline in spring 2020](https://publications.aap.org/pediatrics/article/doi/10.1542/peds.2021-055495/186706/) "
           "then a [rebound to record highs in 2021](https://www.cdc.gov/nchs/data/databriefs/db477.pdf). "
           "Let me see it in our data."),
        code(
            "yr = rate_by(df, 'birth_year')\n"
            "fig, ax = plt.subplots()\n"
            "ax.axvspan(2019.5, 2021.5, color=PALETTE['yellow'], alpha=0.20)\n"
            "ax.plot(yr.index, yr['rate'].values, marker='o', color=PALETTE['ink'], linewidth=2.6)\n"
            "for x, y in zip(yr.index, yr['rate'].values): ax.text(x, y+0.02, f'{y:.2f}', ha='center', fontsize=8)\n"
            "style(ax, 'Annual national singleton preterm rate is nearly flat through COVID', 'Birth year', 'Preterm rate (%)')\n"
            "ax.set_ylim(yr['rate'].min()-0.2, yr['rate'].max()+0.25); plt.tight_layout(); plt.show()\n"
            "v = yr['rate']\n"
            "print(f'2019 -> 2020: {v[2020]-v[2019]:+.2f} pp (small dip)   2020 -> 2021: {v[2021]-v[2020]:+.2f} pp (rebound)')"),
        md("**The detour pays off as a methods lesson.** Our annual curve shows the published *direction*, "
           "a small 2020 dip and a 2021 rebound, but at a fraction of the reported magnitude. The "
           "published decline was a *monthly* March-to-June 2020 phenomenon; averaging it into an annual "
           "national rate dilutes a sharp three-month dip into near-invisibility. A real effect at one "
           "time scale can vanish at another. Aggregate flatness is not evidence of no effect."),
        md(anchor("corr", "Correlations, significance vs effect size") + "\n\n"
           "Finally, how strongly does each numeric feature correlate with the target? And here I want to "
           "teach the single most important statistical habit when you have two million rows: **statistical "
           "significance is not the same as practical importance.**"),
        code(
            "num = ['mager','meduc','bmi','cig_0','priorlive','priordead','medical_risk_count',\n"
            "       'rf_ppterm','rf_phype','rf_pdiab','rf_cesar','wic','first_trimester_care','married']\n"
            "corr = d[num+['preterm']].corr()['preterm'].drop('preterm').sort_values()\n"
            "fig, ax = plt.subplots(figsize=(8.4, 5))\n"
            "colors = [PALETTE['blue'] if c < 0 else PALETTE['red'] for c in corr.values]\n"
            "ax.barh(corr.index, corr.values, color=colors)\n"
            "for i, v in enumerate(corr.values): ax.text(v + (0.002 if v>=0 else -0.002), i, f'{v:+.3f}', va='center', ha='left' if v>=0 else 'right', fontsize=8)\n"
            "style(ax, 'Every single feature correlates only weakly with preterm birth', 'Pearson correlation with the target', '')\n"
            "ax.axvline(0, color=PALETTE['grey']); ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        code(
            "# The significance-vs-effect-size trap, made concrete with BMI.\n"
            "bp = d[d.preterm==1].bmi; bt = d[d.preterm==0].bmi\n"
            "bp = bp[bp<70]; bt = bt[bt<70]\n"
            "t, p = stats.ttest_ind(bp, bt, equal_var=False)\n"
            "print(f'Mean BMI, preterm vs term: {bp.mean():.1f} vs {bt.mean():.1f}  (difference {bp.mean()-bt.mean():.1f})')\n"
            "print(f'Welch t-test: t = {t:.1f}, p = {p:.1e}  <- wildly significant')\n"
            "print('...yet the actual difference is ~1 BMI unit. With 2M rows, p-values detect trivia.')"),
        md("**This is the whole modeling story in one chart and one test.** The strongest correlate, prior "
           "preterm birth, reaches only about +0.13; everything else is weaker. And the BMI t-test is a "
           "cautionary tale: with two million rows it returns a p-value near zero for a difference of one "
           "BMI unit that no clinician would act on. Significance is cheap at this sample size; effect "
           "size is what matters, and the effect sizes here are all small. There is no dominant signal "
           "hiding in these fields, which is exactly why the honest model ceiling lands near AUC 0.66 "
           "rather than 0.9. The causes of preterm birth largely live outside what a birth certificate "
           "records."),
        md(anchor("takeaways", "EDA takeaways") + "\n\n"
           "1. Preterm birth is **rare (8.9%)** and **weakly predicted** by every recorded feature "
           "(max correlation about 0.13), which caps achievable model performance.\n"
           "2. The strongest legitimate signals are **clinical**: prior preterm birth (3.3x risk ratio), "
           "medical-risk count, smoking.\n"
           "3. The **racial disparity is large (5 pp), highly significant (z about 86), and does not close "
           "with education**, pointing beyond simple socioeconomic explanations.\n"
           "4. With 2M rows, **p-values are not the right lens**; effect sizes are, and they are modest.\n"
           "5. The **COVID era** barely moves the annual national rate, a lesson in temporal granularity.\n\n"
           "Next, we turn these observations into a leakage-safe feature set." + AUTHOR),
    ]
    return cells


def model_notebook(num, title, lead, toc, body):
    """Modeling notebooks share the self-contained opener, then their specific body cells."""
    return opener(num, title, lead, toc) + body


def nb_03():
    body = [
        md(anchor("why", "Why leakage is the whole ballgame") + "\n\n"
           "A birth certificate records dozens of variables at delivery: birthweight, Apgar score, "
           "whether labor was induced, NICU admission. Every one is a near-perfect correlate of "
           "prematurity, and every one is recorded after the outcome. Train on them and you get a "
           "triumphant AUC that means nothing, because at the moment a clinician would want a prediction, "
           "none of those values exist yet. The EDA already showed why the temptation is strong: the "
           "legitimate pre-delivery features are individually weak."),
        md(anchor("gates", "Two enforced gates") + "\n\n"
           "- **Excluded-vars detector (FR6.1).** A classifier trained on post-delivery variables alone "
           "must not exceed AUC 0.55, or the build fails. On real data those variables reach AUC 0.913, "
           "so the gate fires and bars them.\n"
           "- **Composite-component guard (FR6.2).** Every engineered feature must declare its source "
           "variables; none may sit on the exclusion list, closing the laundering path.\n"
           "- **Reverse-causal exclusions.** Eclampsia, gestational hypertension and diabetes are removed "
           "because they often cause preterm birth via medically-indicated early delivery."),
        md(anchor("probe", "The teaching figure: a layered ceiling probe") + "\n\n"
           "How much signal is really in the clean features, and where does it live? A layered logistic "
           "ablation adds one feature group at a time. The dashed red line is the leaky model; the gap "
           "between it and the bars is the lesson."),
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
            "style(ax, 'Each clean feature layer adds little; the honest ceiling is intrinsic', 'Feature set (cumulative)', 'Held-out AUC-ROC')\n"
            "plt.xticks(rotation=12); plt.tight_layout(); plt.show()"),
        md("**Read the bars.** Race alone is near chance, so the model cannot reconstruct the disparity "
           "from race, which is the point. Clinical history adds the most, landing the clean model near "
           "0.63, a full 0.28 AUC below the leaky mirage. Next, calibrated baselines on this clean set." + AUTHOR),
    ]
    return model_notebook("03", "Feature Engineering and the Leakage Audit",
        "Target leakage is the single biggest way to fool yourself on this problem, so we make it a "
        "first-class, tested pipeline component rather than a code-review afterthought.",
        [("why", "Why leakage is the whole ballgame"), ("gates", "Two enforced gates"),
         ("probe", "The teaching figure: a layered ceiling probe")], body)


def nb_04():
    body = [
        md(anchor("smote", "Why class weights, not SMOTE") + "\n\n"
           "Preterm birth is rare (about 9%), so the instinct is to oversample the minority class with "
           "SMOTE. We deliberately do not: synthetic oversampling inflates apparent performance while "
           "[systematically destroying probability calibration](https://academic.oup.com/jamia/article/29/9/1525/6605096), "
           "and calibration is the entire foundation of the fairness argument to come. Balanced class "
           "weights keep the decision boundary sensible without distorting predicted probabilities."),
        md(anchor("results", "Results and the qualification that matters") + "\n\n"
           "On the held-out partition the random forest is the best baseline (AUC-PR 0.175, "
           "AUC-ROC 0.651); logistic regression trails at 0.167 / 0.633. After isotonic recalibration "
           "every model has a very low uniform-bin ECE (about 0.001), and calibration holds across race.\n\n"
           "> **The honest qualification.** Roughly 85% of predictions fall within 5 points of the ~9% "
           "base rate. A low ECE means the scores are well-calibrated *in aggregate*, not that the model "
           "separates individuals well. Good calibration is necessary for trustworthy population-level "
           "use; it is not a license to read an individual risk score off the model."),
        code(
            "mf = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']\n"
            "print(f\"Aggregate ECE                       : ~{mf['ece']:.3f}\")\n"
            "print(f\"Predictions within 5 pp of base rate: ~{mf['fraction_near_base_rate']*100:.0f}%\")\n"
            "ho = df[df.split=='held_out_final']\n"
            "print(f\"Held-out rows                       : {len(ho):,}  (preterm {ho.preterm.mean()*100:.2f}%)\")\n"
            "print('Calibrated in aggregate; NOT a reliable individual risk score.')"),
        md("**Takeaway.** Calibration-first baselines are set and honestly qualified. Can boosting push "
           "past this ceiling?" + AUTHOR),
    ]
    return model_notebook("04", "Baselines and Calibration",
        "Three baselines (logistic regression as the calibration reference, a decision tree, a random "
        "forest), each with balanced class weights and isotonic recalibration. The lesson is about "
        "calibration, and a subtle trap inside it.",
        [("smote", "Why class weights, not SMOTE"), ("results", "Results and the qualification"),
         ("split", "The honest evaluation split")], body)


def nb_05():
    body = [
        md(anchor("field", "The whole tree field, benchmarked honestly") + "\n\n"
           "To know whether any model choice matters, we benchmark the entire competitive field (XGBoost, "
           "LightGBM, CatBoost, random forest, plus stacked and mean ensembles) under one identical, "
           "leakage-controlled, calibrated protocol, read live from the committed benchmark JSON."),
        code(
            "bench = json.loads((REPORTS/'phase56_benchmark.json').read_text())\n"
            "res = bench['results']; models = sorted(res, key=lambda m: res[m]['auc_roc'])\n"
            "aucs = [res[m]['auc_roc'] for m in models]\n"
            "cols = [PALETTE['green'] if m == bench['best'] else PALETTE['blue'] for m in models]\n"
            "fig, ax = plt.subplots()\n"
            "bars = ax.barh(models, aucs, color=cols)\n"
            "for b, v in zip(bars, aucs): ax.text(v+0.0006, b.get_y()+b.get_height()/2, f'{v:.4f}', va='center', fontsize=9)\n"
            "ax.set_xlim(0.64, max(aucs)+0.004)\n"
            "style(ax, f\"The whole field clusters within {bench['auc_roc_spread']:.3f} AUC of the leader\", 'Held-out AUC-ROC', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        md(anchor("flat", "The finding is the flatness") + "\n\n"
           "Across six very different learners the AUC-ROC spread is only about 0.008. CatBoost edges "
           "ahead by a whisker, but the Optuna-tuned XGBoost remains our reference primary model for its "
           "transparency. Once leakage is controlled, model choice and tuning buy almost nothing: the "
           "bottleneck is the data, exactly as the weak correlations in [notebook 02](02_eda.ipynb) "
           "predicted." + AUTHOR),
    ]
    return model_notebook("05", "Gradient Boosting, Optuna, and the Tree Field",
        "Gradient-boosted trees are the [expected state of the art](https://arxiv.org/abs/2207.08815) on "
        "tabular data. We tune XGBoost and LightGBM with Optuna, isotonic-calibrate on a held-aside "
        "split, and report only on the untouched held-out partition.",
        [("field", "The whole tree field, benchmarked"), ("flat", "The finding is the flatness")], body)


def nb_06():
    body = [
        md(anchor("evidence", "The evidence on tabular deep learning") + "\n\n"
           "[Grinsztajn et al. (NeurIPS 2022)](https://arxiv.org/abs/2207.08815) show, across 45 "
           "datasets, that gradient-boosted trees remain state of the art on tabular data and that their "
           "edge survives tuning. Tree models also natively handle the mixed-type, missing-heavy, "
           "weakly-informative features that birth certificates produce, the missingness we quantified in "
           "[notebook 01](01_data.ipynb)."),
        md(anchor("decision", "The decision, and why it is the honest one") + "\n\n"
           "FT-Transformer and TabNet are legitimate to implement. But the whole tree field is already "
           "pinned at the administrative-data ceiling (about 0.65 AUC-ROC), a stacked ensemble adds "
           "nothing ([notebook 07](07_ensemble.ipynb)), and the ceiling probe shows the signal is not in "
           "the features. A deep model carries real cost for a confidently-expected non-win, so it is "
           "**deferred, not dropped** (DECISION_LOG D34/D36). The methodological point is the deliverable: "
           "on this problem the bottleneck is the information content of administrative birth records, not "
           "model capacity. This is what responsible ML looks like: the discipline to not add a model when "
           "the evidence says it will not help." + AUTHOR),
    ]
    return model_notebook("06", "Deep Learning: an Honest Benchmark",
        "It would be easy to bolt on a neural network for the resume line. Instead we make a reasoned, "
        "documented decision, and explain why that decision is itself the methodologically correct move.",
        [("evidence", "The evidence on tabular deep learning"), ("decision", "The decision, and why")], body)


def nb_07():
    body = [
        md(anchor("result", "Does combining models help?")),
        code(
            "bench = json.loads((REPORTS/'phase56_benchmark.json').read_text()); res = bench['results']\n"
            "best_single = max((m for m in res if 'ensemble' not in m), key=lambda m: res[m]['auc_roc'])\n"
            "print(f\"Best single model : {best_single} (AUC-ROC {res[best_single]['auc_roc']:.4f}, ECE {res[best_single]['ece']:.4f})\")\n"
            "for ens in ('stacked_ensemble', 'mean_ensemble'):\n"
            "    e = res[ens]\n"
            "    print(f\"{ens:<17}: AUC-ROC {e['auc_roc']:.4f} ({e['auc_roc']-res[best_single]['auc_roc']:+.4f} vs best single), ECE {e['ece']:.4f}\")"),
        md("The stacked ensemble's AUC-ROC is statistically indistinguishable from the best single "
           "booster, and it worsens calibration by stacking on a meta-learner. With the ceiling reached, "
           "combining models adds complexity for no discrimination gain. That a careful stacked ensemble "
           "cannot beat a single tuned tree is itself the informative result: independent confirmation "
           "that the ceiling is set by the information in the data."),
        md(anchor("selection", "Model selection") + "\n\n"
           "We carry the Optuna-tuned **XGBoost** forward as the primary model for the fairness audit: it "
           "ties for best AUC-PR, keeps ECE near 0.001, and is the most transparent option, which matters "
           "when every claim must be auditable. Next, the real question: is it, and is the world it "
           "models, fair?" + AUTHOR),
    ]
    return model_notebook("07", "Ensembling and Model Selection",
        "If no single model can break the ceiling, can a combination? We test an out-of-fold stacked "
        "logistic meta-learner over the calibrated base models, plus a mean ensemble, on the held-out set.",
        [("result", "Does combining models help?"), ("selection", "Model selection")], body)


def nb_08():
    body = [
        md(anchor("result", "The result is the opposite of the naive worry") + "\n\n"
           "The reflexive fear is that a model trained on unequal data will *miss* preterm cases for Black "
           "mothers. It does the opposite. At a single low screening threshold the model has higher "
           "sensitivity for higher-risk groups (equal-opportunity difference for NH Black about +0.42, all "
           "BH-corrected p = 0.002): it catches more real preterm cases for Black mothers, not fewer. The "
           "cost appears as disparate impact, which we ground in the underlying prevalence, computed live."),
        code(
            "d = df.dropna(subset=['preterm'])\n"
            "pv = rate_by(d, 'mother_race_ethnicity').loc[['NH Black','NH White']]\n"
            "for r in ['NH Black','NH White']: print(f'  {r:<10}{pv.loc[r,\"rate\"]:.2f}%  (n={int(pv.loc[r,\"n\"]):,})')\n"
            "mf = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']\n"
            "vals = [1.0, mf['disparate_impact_black']]\n"
            "fig, ax = plt.subplots(figsize=(7.6, 4.2))\n"
            "bars = ax.bar(['Detection\\n(equal opportunity ok)', 'Flagging frequency\\n(disparate impact)'], vals, color=[PALETTE['green'], PALETTE['red']])\n"
            "ax.axhline(1.0, ls=':', color=PALETTE['grey'])\n"
            "for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.04, f'{v:.2f}x', ha='center', fontweight='bold')\n"
            "style(ax, 'One threshold trades higher detection against more over-flagging', '', 'Ratio, NH Black vs NH White')\n"
            "ax.set_ylim(0, mf['disparate_impact_black']+0.4); plt.tight_layout(); plt.show()"),
        md("NH Black mothers are flagged about 2.9 times as often as White mothers. That ratio reflects "
           "the genuinely higher underlying prevalence shown above, not a model bug. Throughout, **race "
           "is a marker of exposure to racism, not a biological cause** of preterm birth, and the audit "
           "never sets a person-level decision rule by race."),
        md(anchor("mitigation", "Mitigation is a tradeoff, not a fix") + "\n\n"
           "Post-processing with race-specific thresholds cuts NH Black disparate impact from about 2.69x "
           "to 1.11x (the mitigation experiment uses its own per-group thresholds, so its baseline differs "
           "slightly from the 2.9x single-threshold figure above). But a race-specific decision rule is "
           "**disparate treatment**, in tension with disparate-impact doctrine. You can equalize error "
           "rates or equalize treatment, not both. We present it as a documented tradeoff, never a "
           "recommendation. Next we ask why the gap exists." + AUTHOR),
    ]
    return model_notebook("08", "Fairness Audit and Mitigation",
        "Hand-rolled, fully-tested fairness metrics (cross-checked against Fairlearn): demographic "
        "parity, equal opportunity, disparate impact, and calibration-by-group, each with a bootstrap "
        "interval and a permutation p-value, Benjamini-Hochberg corrected.",
        [("result", "The result is the opposite of the worry"), ("mitigation", "Mitigation is a tradeoff")], body)


def nb_09():
    body = [
        md(anchor("shap", "SHAP: no leakage feature is sneaking in") + "\n\n"
           "Global SHAP importances confirm the model leans on legitimate pre-delivery features: prior "
           "live births, the medical-risk composite, BMI, maternal age, prior preterm birth, and marital "
           "status. No outcome-entangled variable dominates, independent evidence that the leakage gates "
           "from [notebook 03](03_features_leakage.ipynb) held. This is exactly the set of features the "
           "bivariate EDA flagged as the strongest real signals."),
        md(anchor("decomp", "Decomposition: measured SES explains at most a third") + "\n\n"
           "A g-computation decomposition asks: if Black mothers had the same measured SES distribution "
           "(education, payment, WIC, prenatal care) as White mothers, how much of the gap would close?"),
        code(
            "mf = json.loads((REPORTS/'dashboard_data.json').read_text())['model_findings']\n"
            "shares = [mf['explained_share_primary']*100, mf['unexplained_share_primary']*100]\n"
            "fig, ax = plt.subplots(figsize=(7, 4.6))\n"
            "bars = ax.bar(['Explained by\\nmeasured SES', 'Unexplained\\n(lower bound)'], shares, color=[PALETTE['green'], PALETTE['red']])\n"
            "for b, v in zip(bars, shares): ax.text(b.get_x()+b.get_width()/2, v+1, f'{v:.0f}%', ha='center', fontweight='bold')\n"
            "style(ax, f\"Measured SES explains at most a third of the raw {mf['raw_black_white_gap_pp']:.1f} pp gap\", '', 'Share of raw gap (%)')\n"
            "ax.set_ylim(0, 80); plt.tight_layout(); plt.show()"),
        md(anchor("intersectional", "The intersectional confirmation") + "\n\n"
           "The decomposition and the EDA agree. If SES drove the gap, it would shrink within education "
           "strata. We compute the Black-White gap at each education level directly from the data."),
        code(
            "d = df.dropna(subset=['preterm','meduc','mother_race_ethnicity'])\n"
            "d = d[d.mother_race_ethnicity.isin(['NH Black','NH White'])].assign(meduc=lambda x: x.meduc.astype(int))\n"
            "g = d.groupby(['meduc','mother_race_ethnicity']).preterm.mean().unstack()*100\n"
            "gap = g['NH Black'] - g['NH White']\n"
            "fig, ax = plt.subplots()\n"
            "ax.bar([EDU[i] for i in gap.index], gap.values, color=PALETTE['red'])\n"
            "for i, v in enumerate(gap.values): ax.text(i, v+0.06, f'{v:.1f}', ha='center', fontsize=8)\n"
            "style(ax, 'Black-White preterm gap by education: flat, then widening', 'Maternal education', 'Gap (pp)')\n"
            "plt.xticks(rotation=35, ha='right'); ax.set_ylim(0, gap.max()+0.6); plt.tight_layout(); plt.show()\n"
            "print(f'Gap at <8th grade: {gap.iloc[0]:.1f} pp   |   Gap at doctorate: {gap.iloc[-1]:.1f} pp')"),
        md("The gap is flat-to-widening across all eight levels, from about +3.7 pp at the lowest "
           "education to about +4.8 pp at a doctorate. It does not close; it grows."),
        md(anchor("weathering", "Why? The weathering hypothesis") + "\n\n"
           "Epidemiology has a name for this. Arline Geronimus's "
           "**[weathering hypothesis](https://en.wikipedia.org/wiki/Weathering_hypothesis)** proposes "
           "that the chronic physiological stress of lifelong exposure to racism produces cumulative "
           "**allostatic load** that erodes reproductive health, and that, unlike material hardship, this "
           "exposure is not bought off by a degree. The record agrees: the gap "
           "[persists among college-educated, privately-insured Black women](https://pmc.ncbi.nlm.nih.gov/articles/PMC7654959/), "
           "and a [2021 study](https://onlinelibrary.wiley.com/doi/10.1111/ppe.12772) ties the residual "
           "to experiences of racism.\n\n"
           "> **Mandatory causal caveat.** Education, payment, and WIC are themselves shaped by structural "
           "racism, so adjusting for them over-subtracts: the explained share is an overstatement and the "
           "unexplained residual is a **lower bound** on the structural contribution. Everything here is "
           "association, not proof of mechanism. **Race is a marker of exposure to racism, not a "
           "biological cause of preterm birth.**" + AUTHOR),
    ]
    return model_notebook("09", "Explainability and Decomposing the Gap",
        "Global SHAP to verify what the model uses, then a g-computation decomposition of the Black-White "
        "gap to ask how much measured factors explain, with the mandatory structural-racism caveat.",
        [("shap", "SHAP: no leakage feature sneaks in"), ("decomp", "Decomposition: SES explains a third"),
         ("intersectional", "The intersectional confirmation"), ("weathering", "Why? The weathering hypothesis")], body)


def nb_10():
    body = [
        md(anchor("findings", "The findings, restated") + "\n\n"
           "- **Modest predictability.** Race alone predicts at near chance (AUC 0.551); all clean "
           "features together reach only about 0.634, and the whole tuned tree field clusters within "
           "0.008 AUC. The ceiling is set by the data, not the model.\n"
           "- **A large, significant, durable disparity.** The Black-White gap is 5.1 pp (z about 86), and "
           "it does not close with education; a college-educated NH Black mother exceeds a HS-or-less NH "
           "White mother.\n"
           "- **At most a third of the gap is explained by measured SES**, and even that is an upper bound.\n"
           "- **Latent risk is clinical, not racial.** Unsupervised clusters span a 4x range in preterm "
           "rate organized by clinical profile, and every high-risk cluster is NH-White-plurality.\n"
           "- **No large national COVID-era shift**, though the direction matches published monthly work."),
        md(anchor("clusters", "Latent risk is clinical, not racial")),
        code(
            "cl = sorted([c for c in json.loads((REPORTS/'dashboard_data.json').read_text())['clusters'] if c['n']>=100], key=lambda c: c['preterm_rate'])\n"
            "xs = [f\"Cluster {c['cluster']}\" for c in cl]; ys = [c['preterm_rate']*100 for c in cl]; ns = [c['n'] for c in cl]\n"
            "fig, ax = plt.subplots()\n"
            "bars = ax.bar(xs, ys, color=PALETTE['purple'])\n"
            "for b, v, nn in zip(bars, ys, ns): ax.text(b.get_x()+b.get_width()/2, v+0.3, f'{v:.1f}%\\nn={nn:,}', ha='center', fontsize=8)\n"
            "style(ax, 'Unsupervised clusters span a ~4x range in preterm rate', 'Feature-space cluster (KMeans)', 'Preterm rate (%)')\n"
            "ax.set_ylim(0, max(ys)+4); plt.tight_layout(); plt.show()"),
        md(anchor("questions", "How well did we answer the research questions?") + "\n\n"
           "- *How well can preterm birth be predicted before delivery?* Answered firmly: modestly, AUC "
           "about 0.66, and we proved the ceiling is intrinsic with a leakage gate and an ablation.\n"
           "- *How equitable are the outcomes, and how much of the gap is structural?* Answered with "
           "appropriate humility: the gap is large and at least two-thirds of it is unexplained by "
           "measured SES, a lower bound consistent with structural racism, stated associationally.\n"
           "- *Do predictors differ by race (race-stratified models)?* Partially. We confirmed the "
           "disparity is not reconstructible from the features and that clusters are clinical, but full "
           "race-stratified models and race-stratified SHAP remain open work, listed honestly below."),
        md(anchor("policy", "Policy reading, with causal humility") + "\n\n"
           "1. Targeting only measured SES and access factors would close at most a third to a half of the "
           "gap; the majority points to structural drivers not on the birth certificate "
           "([allostatic-load review](https://pmc.ncbi.nlm.nih.gov/articles/PMC5388001/)).\n"
           "2. The model is a population-level diagnostic, not an individual risk scorer.\n"
           "3. Equity is a value judgment the data can frame but not resolve."),
        md(anchor("limits", "Limitations and honest open work") + "\n\n"
           "- **Sample, not census.** A validated ~9% representative spread sample (about 2M of ~21.2M "
           "singleton births, drawn from ~21.9M total births), not the full files, and not the 18M the "
           "original sketch imagined "
           "([notebook 01](01_data.ipynb)). Adequate for rates and a signal-limited model; stated plainly.\n"
           "- **Calibration is aggregate-only**, not individual.\n"
           "- **No geography.** Public-use files carry no state or county (post-2005), so the planned "
           "state choropleth was not possible without separate CDC WONDER aggregates.\n"
           "- **Self-report biases.** Race misclassification for small groups (AIAN, NHOPI) and "
           "unvalidated self-reported BMI.\n"
           "- **Open work.** Race-stratified models and race-stratified SHAP; CDC WONDER state-level "
           "context; NHANES external sanity checks. Deferred, not pretended-done.\n"
           "- **Associational throughout.** No causal claim is made. **Not a clinical tool.**\n\n"
           "### Closing\n\n"
           "The most defensible sentence this project can produce is also its thesis: preterm birth is "
           "only modestly predictable from what we record, the racial disparity is large and durable, and "
           "honest ML's contribution is to measure that disparity precisely and refuse to pretend it has "
           "explained it away. Thank you for reading." + AUTHOR),
    ]
    return model_notebook("10", "Findings, Policy, and Limitations",
        "What the data say, what they cannot say, how well we answered the research questions, and where "
        "the honest open work remains.",
        [("findings", "The findings, restated"), ("clusters", "Latent risk is clinical, not racial"),
         ("questions", "How well did we answer the questions?"), ("policy", "Policy reading"),
         ("limits", "Limitations and open work")], body)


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
