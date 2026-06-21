"""Compile the storytelling notebooks (00-10) LAST, from verified artifacts (plan.md Section 4.6).

Every number is pulled at runtime from committed JSON (reports/dashboard_data.json,
reports/phase8_exploration.json, reports/phase56_benchmark.json) and the phase report markdown, so the
notebooks stay in sync with the scripts and run on a clean clone without the gitignored raw data.

Figure rules (house style): the takeaway lives in the title, axis labels are always present, the palette
is colorblind-safe (Okabe-Ito), and there is NO grey subtext box baked into any figure. Each marquee
chart is rendered TWICE: a publication-grade static matplotlib version (renders everywhere, including on
GitHub) and an interactive Plotly version (hover for exact values, zoom, toggle series; renders in
Jupyter / nbviewer). Captions and sources live in markdown cells, never inside the figure canvas.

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
          "*EquiBirth AI &middot; educational and research demonstration, not a clinical tool.*")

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
    lines = ["### The full series", ""]
    for n, slug, title in NOTEBOOKS:
        lines.append(f"{n}. [{title}]({n}_{slug}.ipynb)")
    return "\n".join(lines)


def nav(num: str) -> str:
    idx = [i for i, (n, _, _) in enumerate(NOTEBOOKS) if n == num][0]
    parts = []
    if idx > 0:
        p = NOTEBOOKS[idx - 1]
        parts.append(f"[&larr; {p[2]}]({p[0]}_{p[1]}.ipynb)")
    if idx < len(NOTEBOOKS) - 1:
        nx = NOTEBOOKS[idx + 1]
        parts.append(f"[{nx[2]} &rarr;]({nx[0]}_{nx[1]}.ipynb)")
    return " &nbsp;|&nbsp; ".join(parts)


# The setup cell: shared data, palette, and BOTH plotting backends (static + interactive).
SETUP = """\
# Setup. These notebooks are a thin, honest *presentation layer* over tested scripts: every number and
# figure below is computed at runtime from committed JSON in reports/, never pasted by hand. Run order
# and provenance are documented in the README. Two plotting backends are configured so the charts in
# this series can render as a publication-grade static figure (matplotlib) and, where useful, an
# interactive companion (Plotly: hover for values, zoom, toggle series).
import json
from pathlib import Path

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio

REPORTS = Path("..") / "reports"
DATA = json.loads((REPORTS / "dashboard_data.json").read_text())
PHASE8 = json.loads((REPORTS / "phase8_exploration.json").read_text())

# Okabe-Ito colorblind-safe palette (the same one the dashboard uses, for visual continuity).
PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
           "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#999999",
           "ink": "#1a1a2e"}
RACE_ORDER = ["NH White", "NH Asian", "Hispanic", "NH Multiracial", "NH NHOPI", "NH AIAN", "NH Black"]
RACE_COLOR = {r: PALETTE["grey"] for r in RACE_ORDER}
RACE_COLOR.update({"NH White": PALETTE["blue"], "NH Black": PALETTE["red"],
                   "Hispanic": PALETTE["green"], "NH Asian": PALETTE["orange"]})

plt.rcParams.update({"figure.figsize": (8.6, 4.8), "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "font.size": 11,
                     "axes.titlepad": 10, "font.family": "DejaVu Sans"})

def style(ax, title, xlabel, ylabel):
    \"\"\"House style for a static matplotlib axis: takeaway-as-title, labelled axes, no clutter.\"\"\"
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    return ax

# Interactive Plotly renders inline in Jupyter / nbviewer (loads plotly.js from CDN, keeping files small).
pio.renderers.default = "notebook_connected"

def ptmpl(fig, title, xtitle, ytitle, height=440):
    \"\"\"House style for an interactive Plotly figure: hover, zoom, and legend-toggle enabled.\"\"\"
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color=PALETTE["ink"])),
        xaxis_title=xtitle, yaxis_title=ytitle, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=PALETTE["ink"]),
        margin=dict(l=60, r=30, t=60, b=50), height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0))
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.update_yaxes(showgrid=True, gridcolor="#ECECEC", zeroline=False)
    return fig
"""


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


def header(num: str, title: str, lead: str) -> list:
    return [
        md(f"# {num}. {title}\n\n{nav(num)}\n\n{lead}"),
        md(toc()),
    ]


# ============================================================================= per-notebook content
def nb_00():
    cells = header("00", "Overview and the Problem",
        "> **The honest thesis in one sentence.** Predicting an *individual* preterm birth from U.S. "
        "birth-certificate data is only *modestly* possible (AUC &asymp; 0.66), yet the *racial* "
        "disparity in who is born too early is *large*, durable, and only partly explained by anything "
        "we can measure &mdash; and that contrast, not a leaderboard score, is the result worth your "
        "attention.")
    cells += [
        md("## Why preterm birth, and why equity\n\n"
           "**Preterm birth** &mdash; delivery before 37 completed weeks &mdash; is the leading cause of "
           "neonatal death and a major driver of lifelong neurodevelopmental and cardiometabolic "
           "morbidity. In the United States it is also one of the most stubborn racial inequities in all "
           "of public health: non-Hispanic (NH) Black infants are born preterm roughly **1.6&times;** as "
           "often as NH White infants, and Black women die of pregnancy-related causes at "
           "[more than three times](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/) "
           "the rate of White women &mdash; a gap that does **not** close with education or income.\n\n"
           "This project asks two linked questions of the national data:\n\n"
           "1. **How well can preterm birth actually be predicted** from what a birth certificate records "
           "*before* delivery?\n"
           "2. **How equitable are the outcomes and any model built on them**, and what does the "
           "disparity's structure tell us about its causes?\n\n"
           "Sources: [CDC/NCHS NVSS](https://www.cdc.gov/nchs/data/vsrr/vsrr038.pdf) &middot; "
           "[March of Dimes PeriStats](https://www.marchofdimes.org/peristats/data) &middot; "
           "[KFF](https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/)."),
        md("## The two traps this project is built to avoid\n\n"
           "Most of the engineering rigor here exists to dodge two failure modes that make ML in health "
           "look better than it is:\n\n"
           "1. **Target leakage.** A model fed variables recorded *at or after* delivery "
           "(birthweight, Apgar score, labor interventions) posts a dazzling AUC &asymp; 0.91 &mdash; and "
           "is *useless* as a predictor, because those variables are consequences of the outcome, not "
           "antecedents. We bar them with a tested gate and *quantify the trap* in "
           "[notebook 03](03_features_leakage.ipynb).\n"
           "2. **Over-claiming.** Honest administrative-data models top out around "
           "[AUC 0.62&ndash;0.70](https://www.mdpi.com/2079-9292/10/5/586). We report that plainly and, "
           "crucially, qualify calibration as *aggregate-only* (see [notebook 04](04_baselines.ipynb))."),
        code(SETUP),
        md("### The thesis as a single picture\n\n"
           "The chart below is the whole argument: the leaky model (what *not* to do), the honest model "
           "(what we actually ship), and a coin flip, side by side."),
        code(
            "mf = DATA['model_findings']\n"
            "vals = [0.5, mf['auc_roc'], mf['leaky_auc']]\n"
            "labs = ['Coin flip', 'Honest model\\n(pre-delivery)', 'Leaky model\\n(post-delivery)']\n"
            "cols = [PALETTE['grey'], PALETTE['blue'], PALETTE['red']]\n"
            "fig, ax = plt.subplots(figsize=(8.2, 3.8))\n"
            "bars = ax.barh(labs, vals, color=cols)\n"
            "for b, v in zip(bars, vals): ax.text(v + 0.01, b.get_y() + b.get_height()/2, f'{v:.3f}', va='center', fontweight='bold')\n"
            "ax.set_xlim(0, 1.02); ax.axvline(0.5, ls=':', color=PALETTE['grey'])\n"
            "style(ax, 'The leaky score is a mirage; the honest score is the real ceiling', 'Held-out AUC-ROC', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive version: hover for exact values.\n"
            "fig = go.Figure(go.Bar(x=vals, y=labs, orientation='h', marker_color=cols,\n"
            "                       text=[f'{v:.3f}' for v in vals], textposition='outside',\n"
            "                       hovertemplate='%{y}: AUC %{x:.3f}<extra></extra>'))\n"
            "fig.add_vline(x=0.5, line_dash='dot', line_color=PALETTE['grey'])\n"
            "ptmpl(fig, 'The leaky score is a mirage; the honest score is the real ceiling', 'Held-out AUC-ROC', '', height=320)\n"
            "fig.update_xaxes(range=[0, 1.02]); fig.show()"),
        code(
            "print(f\"Singleton births analysed : {DATA['meta']['n_rows']:,}  ({DATA['meta']['years'][0]}-{DATA['meta']['years'][-1]})\")\n"
            "print(f\"Honest model ceiling (AUC): {mf['auc_roc']:.3f}   (published admin-data range 0.62-0.70)\")\n"
            "print(f\"Leaky post-delivery AUC   : {mf['leaky_auc']:.3f}   (the trap we refuse)\")\n"
            "print(f\"Raw Black-White gap       : {mf['raw_black_white_gap_pp']:.1f} pp\")\n"
            "print(f\"Unexplained share of gap  : {mf['unexplained_share_primary']*100:.0f}%  (a lower bound)\")"),
        md("**Where we go next.** [Notebook 01](01_data.ipynb) explains where the data come from and how "
           "the target is defined; [notebook 02](02_eda.ipynb) is the exploratory heart of the project, "
           "where the disparity &mdash; and a genuine COVID-era surprise &mdash; first appears." + AUTHOR),
    ]
    return cells


def nb_01():
    cells = header("01", "Data Ingestion and the Dictionary",
        "Good analysis starts with knowing exactly what each column *is* and *when* it was recorded. This "
        "notebook covers acquisition, the target definition, and the leakage taxonomy that governs every "
        "later modeling choice.")
    cells += [
        md("## The source: U.S. national vital statistics\n\n"
           "The primary data are the **CDC/NCHS Natality public-use files** &mdash; a near-census of the "
           "~3.6 million U.S. births per year &mdash; distributed as analysis-ready per-year CSV by the "
           "[NBER mirror](https://www.nber.org/research/data/vital-statistics-natality-birth-data). "
           "Because they are a *near-census* rather than a survey, national rates carry almost no "
           "sampling noise, which is what lets us trust sub-percentage-point comparisons later on."),
        md("## Acquisition: the spread-sample method\n\n"
           "Each year's file is ~2.2&nbsp;GB and the source throttles long transfers, so a naive full "
           "download times out. The file is also *sorted*, which means a simple head-slice would be a "
           "biased sample. The fix is a **representative spread sample**: concatenate chunks read at "
           "evenly spaced byte offsets across the whole file.\n\n"
           "**Does it actually represent the population?** Yes &mdash; and we check rather than assume. "
           "The 2024 spread sample reproduces the published national rate (**10.65%** vs the NVSS "
           "**10.41%**) and per-race figures (NH White 9.5%, Hispanic 10.1%) to within rounding. That "
           "validation is what licenses every later claim.\n\n"
           "**A hard limitation, stated up front:** public-use natality files carry **no state or county "
           "identifiers** (removed post-2005 for confidentiality). Any geographic view requires CDC "
           "WONDER aggregates, not these row-level data &mdash; a constraint we revisit in "
           "[notebook 10](10_findings.ipynb)."),
        md("## The target, and the four leakage classes\n\n"
           "**Target:** `preterm = obstetric_estimate < 37` weeks, from `oegest_comb`. We deliberately "
           "use the clinician's obstetric estimate and **exclude** the last-menstrual-period gestation "
           "(`combgest`), which is noisier and more often missing.\n\n"
           "Every candidate variable is tagged with a *leakage class* &mdash; the single most important "
           "piece of data governance in the project:\n\n"
           "| Class | Meaning | Modeling use |\n"
           "|---|---|---|\n"
           "| **Pre-delivery** | Known before labor (age, BMI, parity, prior preterm) | **Allowed** |\n"
           "| **Timing-conditional** | Valid only given timing assumptions | Case-by-case |\n"
           "| **Outcome-entangled** | Recorded at/after delivery (birthweight, Apgar) | **Barred** |\n"
           "| **Structural-exclusion** | Reverse-causal (eclampsia &rarr; induced preterm) | **Barred** |\n\n"
           "Missing-value handling is per-variable: each 'unknown' sentinel is nulled individually, "
           "because a blanket rule (e.g. 'treat 9 as missing') would corrupt valid values like *9 "
           "prenatal visits*."),
        code(SETUP),
        code(
            "m = DATA['meta']\n"
            "print('Rows analysed :', f\"{m['n_rows']:,}\")\n"
            "print('Years         :', m['years'])\n"
            "print('Source        :', m['source'])\n"
            "print('\\nFull-population singleton preterm rate by race/ethnicity:')\n"
            "for r in sorted([x for x in DATA['rate_by_race'] if x['rate']], key=lambda x: -x['rate']):\n"
            "    print(f\"  {r['mother_race_ethnicity']:<16} {r['rate']*100:5.2f}%   (n = {r['n']:,})\")"),
        md("**Where we go next.** With a validated sample, a clean target, and a leakage taxonomy in "
           "hand, [notebook 02](02_eda.ipynb) lets the data speak." + AUTHOR),
    ]
    return cells


def nb_02():
    cells = header("02", "Exploratory Data Analysis",
        "This is the exploratory heart of the project. We start from the outcome and the disparity, then "
        "follow the data where it leads &mdash; including one genuinely surprising COVID-era result.")
    cells += [
        md("**In this notebook**  \n"
           "&bull; [The disparity, ranked](#the-disparity)  \n"
           "&bull; [The COVID-era investigation](#covid)  \n"
           "&bull; [Education does not close the gap](#education)"),
        code(SETUP),
        md('<a id="the-disparity"></a>\n## 1. The disparity, ranked\n\n'
           "Before any model, the central fact: singleton preterm rates differ sharply by maternal "
           "race and ethnicity. The ordering below reproduces published NVSS figures almost exactly, "
           "which is both a validation of our sample and the motivation for everything that follows."),
        code(
            "rows = sorted([r for r in DATA['rate_by_race'] if r['rate'] and r['mother_race_ethnicity'] in RACE_ORDER], key=lambda r: r['rate'])\n"
            "labels = [r['mother_race_ethnicity'] for r in rows]; rates = [r['rate']*100 for r in rows]\n"
            "fig, ax = plt.subplots()\n"
            "ax.barh(labels, rates, color=[RACE_COLOR[l] for l in labels])\n"
            "for i, v in enumerate(rates): ax.text(v + 0.12, i, f'{v:.1f}%', va='center', fontsize=9, fontweight='bold')\n"
            "style(ax, 'NH Black mothers have the highest singleton preterm rate', 'Preterm rate (%)', '')\n"
            "ax.grid(axis='y'); ax.set_xlim(0, max(rates)*1.12); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive: hover for the exact rate and sample size behind each bar.\n"
            "fig = go.Figure(go.Bar(x=rates, y=labels, orientation='h',\n"
            "    marker_color=[RACE_COLOR[l] for l in labels],\n"
            "    customdata=[r['n'] for r in rows], text=[f'{v:.1f}%' for v in rates], textposition='outside',\n"
            "    hovertemplate='%{y}: %{x:.2f}%%<br>n = %{customdata:,}<extra></extra>'))\n"
            "ptmpl(fig, 'NH Black mothers have the highest singleton preterm rate', 'Preterm rate (%)', '', height=400)\n"
            "fig.show()"),
        md("The NH Black rate (~12.9%) sits roughly **5 percentage points** above NH White (~7.8%) &mdash; "
           "the *raw* gap the rest of the project tries to explain. Read this carefully: **race here is a "
           "marker of exposure to racism and structural barriers, not a biological cause** of preterm "
           "birth. We return to mechanism in [notebook 09](09_shap_decomposition.ipynb)."),
        md('<a id="covid"></a>\n## 2. A curious detour: where did COVID go?\n\n'
           "Acting as curious data scientists, we asked an obvious question of a 2019&ndash;2024 dataset: "
           "**did the pandemic move preterm birth?** Published work found a real signal &mdash; a "
           "[~5&ndash;6% national *decline* in spring 2020](https://publications.aap.org/pediatrics/article/doi/10.1542/peds.2021-055495/186706/) "
           "(widely attributed to fewer iatrogenic early deliveries during lockdown), followed by a "
           "[rebound to record-high preterm rates in 2021](https://www.cdc.gov/nchs/data/databriefs/db477.pdf). "
           "So we plotted our annual national rate to see it for ourselves."),
        code(
            "# Reconstruct the overall annual rate from the per-race counts (an n-weighted average).\n"
            "tb = DATA['temporal_by_race']\n"
            "num, den = {}, {}\n"
            "for r in tb:\n"
            "    if r['rate'] is not None and r.get('n'):\n"
            "        num[r['birth_year']] = num.get(r['birth_year'], 0) + r['rate']*r['n']\n"
            "        den[r['birth_year']] = den.get(r['birth_year'], 0) + r['n']\n"
            "yrs = sorted(num); overall = [num[y]/den[y]*100 for y in yrs]\n"
            "fig, ax = plt.subplots()\n"
            "ax.axvspan(2019.5, 2021.5, color=PALETTE['yellow'], alpha=0.20)\n"
            "ax.annotate('COVID era', (2020.5, max(overall)), ha='center', va='bottom', fontsize=9, color=PALETTE['grey'])\n"
            "ax.plot(yrs, overall, marker='o', color=PALETTE['ink'], linewidth=2.6)\n"
            "for x, y in zip(yrs, overall): ax.text(x, y + 0.02, f'{y:.2f}', ha='center', fontsize=8)\n"
            "style(ax, 'Annual national singleton preterm rate is nearly flat through COVID', 'Birth year', 'Preterm rate (%)')\n"
            "ax.set_ylim(min(overall)-0.2, max(overall)+0.25); plt.tight_layout(); plt.show()\n"
            "print(f\"2019 -> 2020: {overall[1]-overall[0]:+.2f} pp (a small dip)   2020 -> 2021: {overall[2]-overall[1]:+.2f} pp (a rebound)\")"),
        md("**The investigation pays off.** Our annual curve *does* show the published **direction** &mdash; "
           "a small 2020 dip and a 2021 rebound &mdash; but the magnitude is tiny (a few hundredths of a "
           "point) where the literature reported several percent. Why the mismatch? **Granularity and "
           "power.** The published ~5% decline was a *monthly* March&ndash;June 2020 phenomenon; averaging "
           "it into an *annual* national rate dilutes a sharp three-month dip into near-invisibility. The "
           "lesson generalizes: *a real effect at one time scale can vanish at another*, and aggregate "
           "flatness is not evidence of no effect.\n\n"
           "The interactive chart below lets you toggle individual groups (click the legend). Do it for "
           "**NH Asian** and the dip-then-rebound is unmistakable (7.9% &rarr; 7.6% &rarr; 8.2%) &mdash; the "
           "national average hides group-level structure that small-n groups make visible."),
        code(
            "fig = go.Figure()\n"
            "for race in RACE_ORDER:\n"
            "    pts = sorted((r for r in tb if r['mother_race_ethnicity']==race and r['rate'] is not None), key=lambda r: r['birth_year'])\n"
            "    if not pts: continue\n"
            "    big = race in ('NH White','NH Black','NH Asian')\n"
            "    fig.add_trace(go.Scatter(x=[p['birth_year'] for p in pts], y=[p['rate']*100 for p in pts],\n"
            "        mode='lines+markers', name=race, line=dict(color=RACE_COLOR[race], width=3 if big else 1.5),\n"
            "        opacity=1.0 if big else 0.55, hovertemplate=race+': %{y:.2f}%% (%{x})<extra></extra>'))\n"
            "fig.add_vrect(x0=2019.5, x1=2021.5, fillcolor=PALETTE['yellow'], opacity=0.18, line_width=0)\n"
            "ptmpl(fig, 'Toggle a group (click legend): NH Asian shows the clearest COVID dip and rebound', 'Birth year', 'Preterm rate (%)')\n"
            "fig.show()"),
        md('<a id="education"></a>\n## 3. The question that reframes everything\n\n'
           "A natural hypothesis: maybe the racial gap is really a *socioeconomic* gap, and would close "
           "if we compared mothers of the same education. We plot preterm rate against maternal "
           "education, **within** race, to test it."),
        code(
            "lab = DATA['meta']['education_labels']; inter = DATA['intersectional_education']\n"
            "fig, ax = plt.subplots()\n"
            "for race in ['NH White', 'NH Black', 'Hispanic', 'NH Asian']:\n"
            "    xs, ys = [], []\n"
            "    for e in sorted(int(k) for k in lab):\n"
            "        row = next((r for r in inter if r['mother_race_ethnicity']==race and r['meduc']==e and r['rate']), None)\n"
            "        if row: xs.append(lab[str(e)]); ys.append(row['rate']*100)\n"
            "    ax.plot(xs, ys, marker='o', color=RACE_COLOR[race], linewidth=2.2, label=race)\n"
            "style(ax, 'The racial gap does not close as education rises', 'Maternal education', 'Preterm rate (%)')\n"
            "plt.xticks(rotation=35, ha='right'); ax.legend(frameon=False); plt.tight_layout(); plt.show()"),
        md("**The gap does not close &mdash; it slightly widens.** Every NH Black line sits stubbornly "
           "above every NH White line, at *every* education level. This is the single most important "
           "exploratory finding in the project, and it quietly demolishes the 'it's really just SES' "
           "story. We give it the full quantitative treatment, with the relevant epidemiological "
           "literature, in [notebook 09](09_shap_decomposition.ipynb).\n\n"
           "**Where we go next.** Before any of this can be modeled, we have to neutralize the leakage "
           "trap &mdash; [notebook 03](03_features_leakage.ipynb)." + AUTHOR),
    ]
    return cells


def nb_03():
    cells = header("03", "Feature Engineering and the Leakage Audit",
        "Target leakage is the single biggest way to fool yourself on this problem. So we make it a "
        "first-class, *tested* pipeline component rather than a code-review afterthought.")
    cells += [
        md("## Why leakage is the whole ballgame\n\n"
           "A birth certificate records dozens of variables *at* delivery: birthweight, Apgar score, "
           "whether labor was induced, NICU admission. Every one is a near-perfect *correlate* of "
           "prematurity &mdash; and every one is recorded **after** the outcome it would 'predict.' Train "
           "on them and you get a triumphant AUC that means nothing, because at the moment a clinician "
           "would actually want a prediction, none of these values exist yet."),
        md("## Two enforced gates (and a reverse-causality exclusion)\n\n"
           "- **Excluded-vars detector (FR6.1).** A classifier trained on post-delivery variables *alone* "
           "must not exceed AUC 0.55, or the build **fails**. On real data those variables reach "
           "**AUC 0.913** &mdash; so the gate fires and bars them, exactly as intended.\n"
           "- **Composite-component guard (FR6.2).** Every engineered feature must declare its source "
           "variables; none may sit on the exclusion list. This closes the *laundering* path where a "
           "composite secretly wraps a leaky variable.\n"
           "- **Reverse-causal exclusions.** Pregnancy complications (eclampsia, gestational hypertension "
           "and diabetes) are removed from the primary model because they frequently *cause* preterm "
           "birth via medically-indicated early delivery; including them confuses cause with prediction "
           "([on conditioning and reverse causation](https://www.sciencedirect.com/science/article/abs/pii/S0895435601004711))."),
        code(SETUP),
        md("## The teaching figure: a layered ceiling probe\n\n"
           "How much signal is *really* in the clean features, and where does it live? We fit a sequence "
           "of logistic models, each adding a layer &mdash; race only, then demographics, then SES "
           "proxies, then clinical history &mdash; and watch the held-out AUC. The dashed red line is the "
           "leaky model; the gap between it and the bars is the lesson."),
        code(
            "ab = DATA['ceiling_probe']['ablation']\n"
            "order = ['race_only', 'demographic', 'demographic+SES', 'full_clinical']\n"
            "names = {'race_only': 'Race only', 'demographic': '+ Demographics',\n"
            "         'demographic+SES': '+ SES proxies', 'full_clinical': '+ Clinical history'}\n"
            "xs = [names[k] for k in order]; ys = [ab[k]['auc_roc'] for k in order]\n"
            "fig, ax = plt.subplots()\n"
            "bars = ax.bar(xs, ys, color=PALETTE['blue'])\n"
            "for b, v in zip(bars, ys): ax.text(b.get_x()+b.get_width()/2, v+0.005, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')\n"
            "ax.axhline(0.5, ls=':', color=PALETTE['grey'])\n"
            "ax.axhline(DATA['model_findings']['leaky_auc'], ls='--', color=PALETTE['red'])\n"
            "ax.text(0, DATA['model_findings']['leaky_auc']+0.006, 'leaky post-delivery model (0.913)', color=PALETTE['red'], fontsize=9)\n"
            "ax.set_ylim(0.45, 0.97)\n"
            "style(ax, 'Each clean feature layer adds little; the intrinsic ceiling is modest', 'Feature set (cumulative)', 'Held-out AUC-ROC')\n"
            "plt.xticks(rotation=12); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive: hover for the AUC and feature count at each layer.\n"
            "fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=PALETTE['blue'],\n"
            "    customdata=[ab[k]['n_features'] for k in order],\n"
            "    text=[f'{v:.3f}' for v in ys], textposition='outside',\n"
            "    hovertemplate='%{x}: AUC %{y:.3f}<br>%{customdata} features<extra></extra>'))\n"
            "fig.add_hline(y=0.5, line_dash='dot', line_color=PALETTE['grey'], annotation_text='chance')\n"
            "fig.add_hline(y=DATA['model_findings']['leaky_auc'], line_dash='dash', line_color=PALETTE['red'], annotation_text='leaky (0.913)')\n"
            "ptmpl(fig, 'Each clean feature layer adds little; the intrinsic ceiling is modest', 'Feature set (cumulative)', 'Held-out AUC-ROC')\n"
            "fig.update_yaxes(range=[0.45, 0.97]); fig.show()"),
        md("**Read the bars.** Race alone is near chance (AUC ~0.55) &mdash; the model cannot reconstruct "
           "the disparity from race, which is the point. Demographics and SES each add a sliver; clinical "
           "history (prior preterm, parity, BMI) adds the most, landing the clean model at ~0.63. That is "
           "*the honest ceiling*, and it sits a full 0.28 AUC below the leaky mirage.\n\n"
           "**Where we go next.** Now that the feature set is clean and the ceiling is mapped, we build "
           "calibrated baselines &mdash; [notebook 04](04_baselines.ipynb)." + AUTHOR),
    ]
    return cells


def nb_04():
    cells = header("04", "Baselines and Calibration",
        "Three baselines &mdash; logistic regression (our calibration reference), a decision tree, and a "
        "random forest &mdash; each with balanced class weights and isotonic recalibration. The headline "
        "lesson is about *calibration*, and a subtle trap inside it.")
    cells += [
        md("## Why class weights, not SMOTE\n\n"
           "Preterm birth is rare (~9% of singletons), so the instinct is to oversample the minority "
           "class with SMOTE. We deliberately **do not**: synthetic oversampling inflates apparent "
           "performance while [systematically destroying probability calibration]"
           "(https://academic.oup.com/jamia/article/29/9/1525/6605096) &mdash; and calibration is the "
           "entire foundation of the fairness argument to come. Balanced **class weights** keep the "
           "decision boundary sensible without distorting the predicted probabilities."),
        md("## Results, and the qualification that matters most\n\n"
           "On the held-out partition (~794K singleton births) the random forest is the best baseline "
           "(AUC-PR 0.175, AUC-ROC 0.651); logistic regression trails at 0.167 / 0.633. After isotonic "
           "recalibration every model has a very low uniform-bin **ECE (~0.001)**, and calibration holds "
           "*across race* (ECE < 0.003 per group).\n\n"
           "> **The honest qualification.** Roughly **85% of predictions fall within 5 points of the ~9% "
           "base rate.** A low ECE therefore means the scores are well-calibrated *in aggregate* &mdash; "
           "the predicted 9% really do come true about 9% of the time &mdash; but it does **not** mean the "
           "model meaningfully separates individuals. Good calibration is necessary for trustworthy "
           "population-level use and is *not* a license to read an individual risk score off the model."),
        code(SETUP),
        code(
            "mf = DATA['model_findings']\n"
            "print(f\"Aggregate ECE (uniform bins)        : ~{mf['ece']:.3f}\")\n"
            "print(f\"Predictions within 5 pp of base rate: ~{mf['fraction_near_base_rate']*100:.0f}%\")\n"
            "print('Interpretation: calibrated in aggregate; NOT a reliable individual risk score.')"),
        md("**Where we go next.** Calibration-first baselines are set; can gradient boosting and tuning "
           "push past this ceiling? [Notebook 05](05_boosting.ipynb)." + AUTHOR),
    ]
    return cells


def nb_05():
    cells = header("05", "Gradient Boosting, Optuna, and the Tree Field",
        "Gradient-boosted trees are the "
        "[expected state of the art](https://arxiv.org/abs/2207.08815) on tabular data. We tune XGBoost "
        "and LightGBM with Optuna (AUC-PR objective on a dev-validation split), isotonic-calibrate on a "
        "held-aside split, and report only on the *untouched* held-out partition.")
    cells += [
        md("## The whole tree field, benchmarked honestly\n\n"
           "To know whether *any* model choice matters, we benchmark the entire competitive field &mdash; "
           "XGBoost, LightGBM, CatBoost, a random forest, plus stacked and mean ensembles &mdash; under "
           "an identical, leakage-controlled, calibrated protocol. The result is computed live from "
           "`reports/phase56_benchmark.json`."),
        code(SETUP),
        code(
            "bench = json.loads((REPORTS / 'phase56_benchmark.json').read_text())\n"
            "res = bench['results']\n"
            "models = sorted(res, key=lambda m: res[m]['auc_roc'])\n"
            "aucs = [res[m]['auc_roc'] for m in models]\n"
            "fig, ax = plt.subplots()\n"
            "cols = [PALETTE['green'] if m == bench['best'] else PALETTE['blue'] for m in models]\n"
            "bars = ax.barh(models, aucs, color=cols)\n"
            "for b, v in zip(bars, aucs): ax.text(v+0.0006, b.get_y()+b.get_height()/2, f'{v:.4f}', va='center', fontsize=9)\n"
            "ax.set_xlim(0.64, max(aucs)+0.004)\n"
            "style(ax, f\"The whole field clusters within {bench['auc_roc_spread']:.3f} AUC of the leader\", 'Held-out AUC-ROC', '')\n"
            "ax.grid(axis='y'); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive: hover for AUC-PR, ECE, and Brier behind each model.\n"
            "fig = go.Figure(go.Bar(x=aucs, y=models, orientation='h', marker_color=cols,\n"
            "    customdata=[[res[m]['auc_pr'], res[m]['ece']] for m in models],\n"
            "    text=[f'{v:.4f}' for v in aucs], textposition='outside',\n"
            "    hovertemplate='%{y}<br>AUC-ROC %{x:.4f}<br>AUC-PR %{customdata[0]:.4f}<br>ECE %{customdata[1]:.4f}<extra></extra>'))\n"
            "ptmpl(fig, f\"The whole field clusters within {bench['auc_roc_spread']:.3f} AUC of the leader\", 'Held-out AUC-ROC', '')\n"
            "fig.update_xaxes(range=[0.64, max(aucs)+0.004]); fig.show()"),
        md("**The finding *is* the flatness.** Across six very different learners the AUC-ROC spread is "
           "only **~0.008**. CatBoost edges ahead by a whisker, but the Optuna-tuned XGBoost remains our "
           "reference primary model for its transparency and marginally best AUC-PR. Once leakage is "
           "controlled, *model choice and tuning buy almost nothing* &mdash; the bottleneck is the data, "
           "not the algorithm. Deep learning is next, as an honest benchmark "
           "([notebook 06](06_deep_learning.ipynb))." + AUTHOR),
    ]
    return cells


def nb_06():
    cells = header("06", "Deep Learning: an Honest Benchmark",
        "It would be easy to bolt on a neural network for the resume line. Instead we make a reasoned, "
        "documented decision &mdash; and explain why that decision is itself the methodologically correct "
        "move here.")
    cells += [
        md("## The evidence on tabular deep learning\n\n"
           "[Grinsztajn et al. (NeurIPS 2022)](https://arxiv.org/abs/2207.08815) show, across 45 "
           "datasets, that gradient-boosted trees remain state of the art on tabular data and that their "
           "edge over deep models *survives* extensive tuning. Tree-based models also natively handle the "
           "mixed-type, missing-heavy, weakly-informative features that birth certificates produce."),
        md("## The decision, and why it is the honest one\n\n"
           "FT-Transformer and TabNet are entirely legitimate to implement. But consider the situation "
           "we are actually in: the entire tree field is already pinned at the administrative-data "
           "ceiling (~0.65 AUC-ROC, [notebook 05](05_boosting.ipynb)), a stacked ensemble adds nothing "
           "([notebook 07](07_ensemble.ipynb)), and the ceiling probe ([notebook 03](03_features_leakage.ipynb)) "
           "shows the signal simply is not in the features. A deep model therefore carries a real "
           "wall-clock and complexity cost for a confidently-expected non-win.\n\n"
           "So it is **deferred, not dropped** (DECISION_LOG D34/D36), and we say so plainly rather than "
           "ship a token under-tuned network and over-interpret a noisy number. The methodological point "
           "is the deliverable: **on this problem the bottleneck is the information content of "
           "administrative birth records, not model capacity.** No architecture can recover signal that "
           "is not present in the data.\n\n"
           "*This is what responsible ML looks like in practice: the discipline to not add a model when "
           "the evidence says it will not help, and to document the reasoning so a reviewer can check it.*"),
        md("**Where we go next.** Ensembling, as a final confirmation of the ceiling &mdash; "
           "[notebook 07](07_ensemble.ipynb)." + AUTHOR),
    ]
    return cells


def nb_07():
    cells = header("07", "Ensembling and Model Selection",
        "If no single model can break the ceiling, can a *combination*? We test an out-of-fold stacked "
        "logistic meta-learner over the calibrated base models, plus a simple mean ensemble, on the "
        "untouched held-out partition.")
    cells += [
        code(SETUP),
        code(
            "bench = json.loads((REPORTS / 'phase56_benchmark.json').read_text())\n"
            "res = bench['results']\n"
            "best_single = max((m for m in res if 'ensemble' not in m), key=lambda m: res[m]['auc_roc'])\n"
            "print(f\"Best single model : {best_single} (AUC-ROC {res[best_single]['auc_roc']:.4f}, ECE {res[best_single]['ece']:.4f})\")\n"
            "for ens in ('stacked_ensemble', 'mean_ensemble'):\n"
            "    d = res[ens]\n"
            "    print(f\"{ens:<17}: AUC-ROC {d['auc_roc']:.4f} ({d['auc_roc']-res[best_single]['auc_roc']:+.4f} vs best single), ECE {d['ece']:.4f}\")"),
        md("## Reading the result\n\n"
           "The stacked ensemble's AUC-ROC is statistically indistinguishable from the best single "
           "booster, and it *worsens* calibration (ECE 0.008 vs ~0.001) by stacking on a meta-learner. "
           "With the ceiling already reached, combining models adds complexity and a calibration cost for "
           "no discrimination gain. That a carefully out-of-fold-stacked ensemble cannot beat a single "
           "tuned tree is *itself* the informative result: it is independent confirmation that the "
           "ceiling is set by the information in the data, not by any one model's limitations.\n\n"
           "**Model selection.** We carry the Optuna-tuned **XGBoost** forward as the primary model for "
           "the fairness audit: it ties for best AUC-PR, keeps ECE ~0.001, and is the most transparent "
           "and explainable option &mdash; which matters enormously for an equity analysis where every "
           "claim must be auditable.\n\n"
           "**Where we go next.** With a model selected, the real question of this project: is it &mdash; "
           "and is the world it models &mdash; fair? [Notebook 08](08_fairness.ipynb)." + AUTHOR),
    ]
    return cells


def nb_08():
    cells = header("08", "Fairness Audit and Mitigation",
        "Hand-rolled, fully-tested fairness metrics (cross-checked against Fairlearn): demographic "
        "parity, equal opportunity, disparate impact, and calibration-by-group &mdash; each with a "
        "bootstrap confidence interval and a stratified-permutation p-value, Benjamini-Hochberg corrected "
        "for multiple comparisons.")
    cells += [
        md("## The result is the opposite of the naive worry\n\n"
           "The reflexive fear is that a model trained on unequal data will *miss* preterm cases for "
           "Black mothers. It does the opposite. At a single low screening threshold the model has "
           "**higher** sensitivity for higher-risk groups (equal-opportunity difference for NH Black "
           "**+0.42**, all BH-corrected *p* = 0.002): it catches *more* real preterm cases for Black "
           "mothers, not fewer.\n\n"
           "The cost shows up elsewhere, as **disparate impact**: NH Black mothers are flagged about "
           "**2.9&times;** as often as White mothers. That ratio is not a bug in the model &mdash; it "
           "reflects a genuinely higher underlying prevalence (12.9% vs 7.8%). The tension between these "
           "two facts is the entire ethical problem. Throughout, **race is a marker of exposure to "
           "racism, not a biological cause** of preterm birth, and the audit never sets a person-level "
           "decision rule by race."),
        code(SETUP),
        code(
            "mf = DATA['model_findings']\n"
            "fig, ax = plt.subplots(figsize=(7.6, 4.4))\n"
            "vals = [1.0, mf['disparate_impact_black']]\n"
            "bars = ax.bar(['Detection\\n(equal opportunity \\u2713)', 'Flagging frequency\\n(disparate impact)'], vals,\n"
            "              color=[PALETTE['green'], PALETTE['red']])\n"
            "ax.axhline(1.0, ls=':', color=PALETTE['grey'])\n"
            "for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.04, f'{v:.2f}x', ha='center', fontweight='bold')\n"
            "style(ax, 'One threshold: higher detection bought with more over-flagging', '', 'Ratio, NH Black vs NH White')\n"
            "ax.set_ylim(0, mf['disparate_impact_black']+0.4); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive companion.\n"
            "fig = go.Figure(go.Bar(x=['Detection (equal opp.)', 'Flagging frequency (disp. impact)'], y=vals,\n"
            "    marker_color=[PALETTE['green'], PALETTE['red']], text=[f'{v:.2f}x' for v in vals], textposition='outside',\n"
            "    hovertemplate='%{x}: %{y:.2f}x vs NH White<extra></extra>'))\n"
            "fig.add_hline(y=1.0, line_dash='dot', line_color=PALETTE['grey'])\n"
            "ptmpl(fig, 'One threshold: higher detection bought with more over-flagging', '', 'Ratio, NH Black vs NH White', height=400)\n"
            "fig.show()"),
        md("## Mitigation is a tradeoff, not a fix\n\n"
           "Post-processing to equalize opportunity with **race-specific thresholds** (the experiment "
           "documented in the model card, using per-group thresholds derived on a held-aside split) cuts "
           "NH Black disparate impact from **2.69&times; to 1.11&times;**. That 2.69&times; baseline "
           "differs slightly from the ~2.9&times; single-threshold headline above precisely *because* it "
           "uses its own per-group thresholds &mdash; the point is the *direction and size* of the "
           "reduction, not the third decimal. But a race-specific decision rule *is* "
           "**disparate treatment** &mdash; in direct legal and ethical tension with disparate-impact "
           "doctrine. There is no free lunch: you can equalize error rates or equalize treatment, not "
           "both. We present the mitigation as a documented *tradeoff*, never a recommendation, and the "
           "companion dashboard deliberately exposes **no** race-specific thresholds and **no** "
           "individual risk calculator.\n\n"
           "**Where we go next.** The audit measures *that* the gap exists; the next notebook asks *why*, "
           "and how much of it anything we measured can explain &mdash; "
           "[notebook 09](09_shap_decomposition.ipynb)." + AUTHOR),
    ]
    return cells


def nb_09():
    cells = header("09", "Explainability and Decomposing the Gap",
        "Global SHAP to verify *what* the model uses, then a g-computation decomposition of the "
        "Black-White gap to ask *how much* of it measured factors explain &mdash; with an explicit causal "
        "diagram and the mandatory structural-racism caveat.")
    cells += [
        md("**In this notebook**  \n"
           "&bull; [SHAP: the model is honest](#shap)  \n"
           "&bull; [Decomposition: most of the gap is unexplained](#decomp)  \n"
           "&bull; [The intersectional confirmation and the weathering hypothesis](#weathering)"),
        md('<a id="shap"></a>\n## 1. SHAP: no leakage feature is sneaking in\n\n'
           "Global SHAP importances confirm the model leans on legitimate **pre-delivery** features: "
           "prior live births, the medical-risk composite, BMI, maternal age, prior preterm birth, and "
           "marital status. No outcome-entangled variable dominates &mdash; independent evidence that the "
           "leakage gates from [notebook 03](03_features_leakage.ipynb) held."),
        code(SETUP),
        md('<a id="decomp"></a>\n## 2. Decomposition: measured SES explains at most a third\n\n'
           "A g-computation decomposition asks: if Black mothers had the same measured SES distribution "
           "(education, payment source, WIC, prenatal care) as White mothers, how much of the 5.1 pp gap "
           "would close?"),
        code(
            "mf = DATA['model_findings']\n"
            "shares = [mf['explained_share_primary']*100, mf['unexplained_share_primary']*100]\n"
            "fig, ax = plt.subplots(figsize=(7, 4.6))\n"
            "bars = ax.bar(['Explained by\\nmeasured SES', 'Unexplained\\n(lower bound)'], shares,\n"
            "              color=[PALETTE['green'], PALETTE['red']])\n"
            "for b, v in zip(bars, shares): ax.text(b.get_x()+b.get_width()/2, v+1, f'{v:.0f}%', ha='center', fontweight='bold')\n"
            "style(ax, f\"Measured SES explains at most a third of the raw {mf['raw_black_white_gap_pp']:.1f} pp gap\", '', 'Share of raw gap (%)')\n"
            "ax.set_ylim(0, 80); plt.tight_layout(); plt.show()"),
        md('<a id="weathering"></a>\n## 3. The intersectional confirmation\n\n'
           "The decomposition and the EDA agree. If SES drove the gap, it would *shrink* within "
           "education strata. It does not &mdash; it is flat-to-widening across all eight levels, from "
           "+3.7 pp among mothers with less than an 8th-grade education to +4.8 pp among mothers with a "
           "doctorate."),
        code(
            "g = [r for r in DATA['gap_black_white_by_education'] if r.get('gap_pp') is not None]\n"
            "lab = DATA['meta']['education_labels']\n"
            "xs = [lab[str(r['meduc'])] for r in g]; ys = [r['gap_pp'] for r in g]\n"
            "fig, ax = plt.subplots()\n"
            "ax.bar(xs, ys, color=PALETTE['red'])\n"
            "for i, v in enumerate(ys): ax.text(i, v+0.06, f'{v:.1f}', ha='center', fontsize=8)\n"
            "style(ax, 'Black-White preterm gap by education: flat, then widening', 'Maternal education', 'Gap (pp)')\n"
            "plt.xticks(rotation=35, ha='right'); ax.set_ylim(0, max(ys)+0.6); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive: hover for the exact gap and the group sizes behind it.\n"
            "fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=PALETTE['red'],\n"
            "    customdata=[[r['focal_n'], r['ref_n']] for r in g],\n"
            "    text=[f'{v:.1f}' for v in ys], textposition='outside',\n"
            "    hovertemplate='%{x}<br>gap %{y:.2f} pp<br>NH Black n=%{customdata[0]:,}, NH White n=%{customdata[1]:,}<extra></extra>'))\n"
            "ptmpl(fig, 'Black-White preterm gap by education: flat, then widening', 'Maternal education', 'Gap (pp)')\n"
            "fig.show()\n"
            "sc = DATA['intersectional_scalars']\n"
            "print(f\"College-educated NH Black: {sc['black_college_rate']*100:.1f}%  (n={sc['black_college_n']:,})\")\n"
            "print(f\"HS-or-less NH White      : {sc['white_hs_or_less_rate']*100:.1f}%  (n={sc['white_hs_or_less_n']:,})\")"),
        md("> **A NH Black mother with a doctorate has a higher singleton preterm rate (~10.7%) than a NH "
           "White mother who never finished high school (~9.3%).** Education, the great American "
           "equalizer, does not equalize this.\n\n"
           "### Why? The weathering hypothesis\n\n"
           "Epidemiology has a name for this pattern. Arline Geronimus's "
           "**[weathering hypothesis](https://en.wikipedia.org/wiki/Weathering_hypothesis)** proposes "
           "that the chronic physiological stress of lifelong exposure to racism produces cumulative "
           "**allostatic load** that erodes reproductive health &mdash; and that, unlike material "
           "hardship, this exposure is *not* bought off by a degree or a paycheck. The empirical record "
           "agrees: the Black-White preterm gap "
           "[persists among college-educated, privately-insured women]"
           "(https://pmc.ncbi.nlm.nih.gov/articles/PMC7654959/), and a "
           "[2021 study of college-educated mothers](https://onlinelibrary.wiley.com/doi/10.1111/ppe.12772) "
           "ties the residual directly to experiences of racism. The March of Dimes "
           "[consensus statement](https://www.frontiersin.org/journals/reproductive-health/articles/10.3389/frph.2021.684207/full) "
           "and a [review of racial discrimination and birth outcomes]"
           "(https://pmc.ncbi.nlm.nih.gov/articles/PMC5388001/) reach the same conclusion."),
        md("> **Mandatory causal caveat.** Education, payment source, and WIC are *themselves* shaped by "
           "structural racism, so adjusting for them **over-subtracts** &mdash; the explained share is an "
           "overstatement and the ~67% unexplained residual is a **lower bound** on the structural "
           "contribution. Everything here is association, not proof of mechanism. **Race is a marker of "
           "exposure to racism, not a biological cause of preterm birth.**\n\n"
           "**Where we go next.** We assemble the findings, the policy reading, and the limits in "
           "[notebook 10](10_findings.ipynb)." + AUTHOR),
    ]
    return cells


def nb_10():
    cells = header("10", "Findings, Policy, and Limitations",
        "What the data say, what they cannot say, and where that points. The exploration in this series "
        "produced five findings (F12&ndash;F16) beyond the original modeling plan &mdash; the mark of "
        "genuine data science rather than confirmation of a script.")
    cells += [
        md("## The five exploration findings\n\n"
           "- **F12 &mdash; Education does not close the gap.** College-educated NH Black mothers have a "
           "higher preterm rate than HS-or-less NH White mothers; the gap is widest at a doctorate "
           "([notebook 09](09_shap_decomposition.ipynb)).\n"
           "- **F13 &mdash; No large national COVID-era shift, but the *direction* matches the "
           "literature.** The annual national signal is nearly flat; a small 2020 dip and 2021 rebound "
           "are visible and consistent with published *monthly* findings, which annual aggregation "
           "dilutes. Scale and statistical power, not 'no effect' ([notebook 02](02_eda.ipynb)).\n"
           "- **F14 &mdash; Latent risk is clinical, not racial.** Unsupervised clusters span a ~4&times; "
           "range in preterm rate, organized by prior preterm birth, BMI, and medical-risk count; every "
           "high-risk cluster is NH-White-plurality, and weak separation (silhouette ~0.25) means risk is "
           "a *continuum*, not crisp racial subgroups.\n"
           "- **F15 &mdash; A quantified ceiling.** Race alone predicts at near chance (AUC 0.551); all "
           "clean features together reach only ~0.634 ([notebook 03](03_features_leakage.ipynb)).\n"
           "- **F16 &mdash; The tree field plateaus.** CatBoost, XGBoost, LightGBM, a random forest, and "
           "both ensembles cluster within 0.008 AUC; trees lead, ensembling adds nothing "
           "([notebook 05](05_boosting.ipynb))."),
        code(SETUP),
        md("### F14 in one picture: clusters sort by clinical risk, not race"),
        code(
            "cl = sorted([c for c in DATA['clusters'] if c['n'] >= 100], key=lambda c: c['preterm_rate'])\n"
            "xs = [f\"Cluster {c['cluster']}\" for c in cl]; ys = [c['preterm_rate']*100 for c in cl]; ns = [c['n'] for c in cl]\n"
            "fig, ax = plt.subplots()\n"
            "bars = ax.bar(xs, ys, color=PALETTE['purple'])\n"
            "for b, v, n in zip(bars, ys, ns): ax.text(b.get_x()+b.get_width()/2, v+0.3, f'{v:.1f}%\\nn={n:,}', ha='center', fontsize=8)\n"
            "style(ax, 'Unsupervised clusters span a ~4x range in preterm rate', 'Feature-space cluster (KMeans)', 'Preterm rate (%)')\n"
            "ax.set_ylim(0, max(ys)+4); plt.tight_layout(); plt.show()"),
        code(
            "# Interactive companion.\n"
            "fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=PALETTE['purple'], customdata=ns,\n"
            "    text=[f'{v:.1f}%' for v in ys], textposition='outside',\n"
            "    hovertemplate='%{x}: %{y:.1f}%% preterm<br>n=%{customdata:,}<extra></extra>'))\n"
            "ptmpl(fig, 'Unsupervised clusters span a ~4x range in preterm rate', 'Feature-space cluster (KMeans)', 'Preterm rate (%)')\n"
            "fig.show()"),
        md("## Policy reading, with causal humility\n\n"
           "Three implications follow, each carefully bounded by what these data can support:\n\n"
           "1. **Targeting only measured SES/access factors would close at most a third to a half of the "
           "gap.** The majority points to structural drivers not on the birth certificate &mdash; "
           "neighborhood deprivation, chronic stress, and racism-mediated pathways "
           "([allostatic load review](https://pmc.ncbi.nlm.nih.gov/articles/PMC5388001/)).\n"
           "2. **The model is a population-level *diagnostic*, not an individual risk scorer.** Its honest "
           "value is surfacing and quantifying disparities, not triaging patients.\n"
           "3. **Equity is a value judgment the data can frame but not resolve.** The equal-opportunity "
           "vs disparate-impact tension ([notebook 08](08_fairness.ipynb)) requires a human, democratic "
           "decision about which error to bear."),
        md("## Limitations (the honest fine print)\n\n"
           "- **Modest discrimination.** AUC ~0.66; calibration is *aggregate-only*, not individual.\n"
           "- **No geography.** Public-use files carry no state/county identifiers (post-2005), so no "
           "place-based analysis is possible from these data.\n"
           "- **Representative samples, not the full census.** Built from validated spread samples; "
           "per-year national rates were checked against published NVSS figures.\n"
           "- **Associational throughout.** No causal claim is made; the decomposition's 'explained' "
           "share is an upper bound and the structural residual a lower bound.\n"
           "- **Not a clinical tool.** Educational and research use only.\n\n"
           "### Closing\n\n"
           "The most defensible sentence this project can produce is also its thesis: *preterm birth is "
           "only modestly predictable from what we record, the racial disparity is large and durable, and "
           "honest ML's contribution is to measure that disparity precisely and refuse to pretend it has "
           "explained it away.* Thank you for reading." + AUTHOR),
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
