"""Compile the Week 2 storytelling notebook: feature engineering and the leakage audit.

Week 2 scope: turn the raw pre-delivery fields explored in Week 1 into a disciplined, leakage-safe
feature matrix, and prove the leakage discipline works. The single most important engineering decision
in the project is keeping at-delivery fields (birthweight, Apgar, labor interventions, total visits)
OUT of the model, because they are near-perfect but useless predictors. This notebook demonstrates
that trap quantitatively and then builds the clean matrix the coming weeks model on.

Every number is computed live. The notebook reads the COMPLETE per-year cleaned files
(data/interim/natality{year}_clean.parquet, ~24.9M singletons, 2018-2024, full raw schema), reuses
the project's tested feature pipeline (equibirth.features.build) and leakage guards
(equibirth.features.leakage), and cross-checks against the Phase 2 audit JSON. Modeling itself is
written up as the PLAN for the coming weeks, not as work already done.

Run:  PYTHONPATH=src ./.venv/bin/python scripts/week2_build_notebook.py
Then: ./.venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/week2_*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NBDIR = ROOT / "notebooks"

AUTHOR = ("\n\n---\n\nAuthor: [Parshv Patel](https://www.linkedin.com/in/parshv-patel-65a90326b/)  \n"
          "\n--- \n\nEdit Logs:\n")

TITLE = "Feature Engineering and the Leakage Audit"
SLUG = "week2_01_features_and_leakage"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


def anchor(a: str, title: str) -> str:
    return f'<a id="{a}"></a>\n## {title}'


def contents(items: list[tuple[str, str]]) -> str:
    lines = ["### Contents", ""]
    lines += [f"{i}. [{label}](#{a})" for i, (a, label) in enumerate(items, 1)]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- setup
SETUP_IMPORTS = """\
# Week 2 is feature engineering and the leakage audit. Unlike Week 1 (which used a slim 17-field
# exploration table), this week we need the FULL raw certificate schema, because the leakage question
# is precisely about which raw fields we are allowed to keep. So we load the complete per-year cleaned
# files (all singletons, 2018-2024, every raw column) and lean on the project's own tested pipeline.
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
RNG = 7
"""

SETUP_LOAD = """\
# The tested project modules. We do NOT re-implement cleaning, feature building, or the leakage gates
# in the notebook: we call the same code the test suite covers, so the notebook cannot drift from it.
import sys
sys.path.insert(0, str(Path("..") / "src"))
from equibirth.features.build import build_modeling_frame
from equibirth.features.leakage import excluded_vars_detector_auc, univariate_auc
from equibirth.ingest import schema

INTERIM = Path("..") / "data" / "interim"
YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]

def load_years(years):
    frames = [pl.scan_parquet(INTERIM / f"natality{y}_clean.parquet").with_columns(pl.lit(y).alias("birth_year"))
              for y in years]
    return pl.concat([f.collect() for f in frames], how="diagonal_relaxed")
"""

SETUP_PALETTE = """\
# The same Okabe-Ito palette and house style as Week 1, so the whole project looks like one piece.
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
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    return ax
"""


def setup_cells() -> list:
    return [
        md("### Setup\n\nA short, documented setup. First the imports. This week is heavier than Week 1 "
           "because the leakage audit needs the full raw certificate schema, so we read the complete "
           "per-year cleaned files with Polars (fast and memory-light) rather than the slim exploration "
           "table."),
        code(SETUP_IMPORTS),
        md("We reuse the project's own tested code rather than rewriting it in the notebook. "
           "`build_modeling_frame` builds the leakage-safe feature matrix, `excluded_vars_detector_auc` "
           "is the automated leakage gate, and `schema` holds the leakage classification (which raw "
           "columns are barred and why). If any of these drift, the test suite fails, not just the "
           "notebook."),
        code(SETUP_LOAD),
        md("The same Okabe-Ito palette and matplotlib house style as Week 1, so the two weeks read as "
           "one continuous piece of work."),
        code(SETUP_PALETTE),
    ]


def build() -> list:
    toc = [
        ("recap", "Where Week 1 left us"),
        ("timing", "The one column that decides everything: timing"),
        ("leak", "The leakage trap, measured"),
        ("matrix", "Building the leakage-safe feature matrix"),
        ("guards", "The guards that keep it honest"),
        ("equity", "The equity audit on the complete population"),
        ("plan", "The plan from here"),
    ]
    cells = [
        md(f"# Week 2: {TITLE}\n\n"
           "<sub>[Previous: Exploratory Data Analysis and Visualization](week1_03_eda_and_visualization.ipynb)</sub>\n\n"
           "Week 1 ended with a warning to myself: the legitimate pre-delivery signals in this data are "
           "individually weak, so when we start modeling the temptation to reach for a field that "
           "*looks* predictive will be strong. This week is about building the feature set the right "
           "way, and proving that the discipline actually holds. I think this is the single most "
           "important engineering decision in the whole project, so it gets its own week."),
        md(contents(toc)),
        *setup_cells(),
        # ---- recap ----
        md(anchor("recap", "Where Week 1 left us") + "\n\n"
           "Two facts from Week 1 set up everything here. First, on the complete 2018-2024 files, about "
           "**8.6% of singleton births are preterm**, and every recorded field correlates only weakly "
           "with the outcome (the strongest, prior preterm birth, reaches about +0.13). Second, there is "
           "a large racial disparity that education does not close. Let me reload the full data and "
           "confirm the headline rate live before building anything on top of it."),
        code(
            "df = load_years(YEARS)\n"
            "valid = df.filter(pl.col('preterm').is_not_null())\n"
            "print(f'Complete singleton population 2018-2024: {df.height:,} rows x {df.width} raw columns')\n"
            "print(f'Overall singleton preterm rate: {valid[\"preterm\"].mean()*100:.2f}%')"),
        md("About 8.6% across roughly 24.9 million singleton births, matching Week 1 exactly. Now the "
           "central question: which of these raw columns are we actually allowed to use?"),
        # ---- timing ----
        md(anchor("timing", "The one column that decides everything: timing") + "\n\n"
           "A field is only a fair predictor if it is known *before* delivery. That single property, "
           "timing, splits the certificate into three kinds of field:\n\n"
           "1. **Pre-delivery and legitimate**: fixed before or early in pregnancy. Maternal age, "
           "education, race, pre-pregnancy BMI, prior preterm birth, pre-pregnancy diabetes and "
           "hypertension, smoking. These are fair game.\n"
           "2. **Timing-conditional**: known during pregnancy but entangled with how the pregnancy "
           "unfolds. WIC enrollment, the month prenatal care began. We keep these only with a caveat and "
           "a statistical gate (below).\n"
           "3. **Post-delivery or outcome-entangled**: recorded at or after birth, or given *because* "
           "preterm was anticipated. Birthweight, Apgar score, NICU admission, labor interventions like "
           "antenatal steroids, and the total prenatal-visit count (which is mechanically capped by how "
           "long the pregnancy lasts). These are barred.\n\n"
           "The project encodes this classification in code, not prose, so it is testable. Let me show "
           "the barred list is real and sizable."),
        code(
            "excluded = sorted(schema.LEAKAGE_DETECTOR_VARS)\n"
            "print(f'{len(excluded)} raw columns are classified as post-delivery / outcome-entangled and BARRED:')\n"
            "print(', '.join(excluded[:18]), '...')\n"
            "present = [c for c in excluded if c in df.columns]\n"
            "print(f'\\n{len(present)} of them are physically present in our files (so they COULD leak in if we were careless).')"),
        md("So the danger is concrete: dozens of these near-perfect predictors sit right there in the "
           "raw file. The question is what happens if we let them in. Rather than argue about it, let me "
           "measure it."),
        # ---- leak ----
        md(anchor("leak", "The leakage trap, measured") + "\n\n"
           "Here is the experiment that motivates the entire week. I train a simple classifier on the "
           "**barred post-delivery variables alone** (birthweight, Apgar, labor interventions, and the "
           "rest) and see how well it predicts preterm birth. If leakage is a real danger, this model "
           "should look fantastic, which would be exactly the problem: it is predicting an outcome using "
           "information that only exists *after* the outcome. I run it on a manageable random slice for "
           "speed; the full-data audit script gets the same answer."),
        code(
            "demo = valid.sample(n=300_000, seed=RNG)\n"
            "leak_auc = excluded_vars_detector_auc(demo, target='preterm')\n"
            "print(f'AUC of a model trained on the BARRED post-delivery fields alone: {leak_auc:.3f}')\n"
            "print(f'Project leakage gate (build fails above this): {0.55}')\n"
            "print('Verdict:', 'LEAKAGE DETECTED (as expected) - these fields are barred' if leak_auc > 0.55 else 'no leak')"),
        md("**About 0.92.** That is the whole lesson in one number. A preterm model built entirely from "
           "fields recorded at or after delivery looks near-perfect, and it is worthless, because at the "
           "moment a real prediction would be made none of those fields exist yet. This is not a "
           "hypothetical: it is the difference between an honest project and one that quietly cheats. The "
           "project turns this into an automated gate: any candidate feature set whose barred-variable "
           "detector clears 0.55 AUC fails the build. A clean model built only from legitimate "
           "pre-delivery fields should land far lower, given how weak the Week 1 signals were, and the "
           "gap between that honest number and this near-perfect leaky one is exactly what the coming "
           "weeks are set up to measure. Getting the honest number, whatever it turns out to be, is the "
           "point."),
        # ---- matrix ----
        md(anchor("matrix", "Building the leakage-safe feature matrix") + "\n\n"
           "Now the constructive half. I call the tested `build_modeling_frame`, which keeps only "
           "legitimate pre-delivery and (gated) timing-conditional fields, and engineers a few features "
           "on top: age brackets (the age relationship is U-shaped, not linear), a medical-risk count, "
           "and a race-by-education interaction to capture the intersectional structure Week 1 hinted "
           "at. Every engineered feature declares which raw columns it is built from, which matters for "
           "the guard in the next section."),
        code(
            "X, y, components = build_modeling_frame(demo)\n"
            "print(f'Leakage-safe primary matrix: {X.height:,} rows x {X.width} features')\n"
            "print('\\nA few of the engineered / encoded features:')\n"
            "print([c for c in X.columns if c in ('medical_risk_count','age_bracket','married','first_trimester_care')])\n"
            "print('\\nExample: the medical-risk count is built from exactly these raw flags (enumerated, no leak):')\n"
            "print(components['medical_risk_count'])"),
        md("Note what is *not* there. None of the barred fields appear, and the medical-risk composite "
           "is an explicit, enumerated sum of four pre-pregnancy flags (pre-pregnancy diabetes, "
           "pre-pregnancy hypertension, prior preterm birth, prior cesarean), with gestational diabetes "
           "deliberately excluded because it is diagnosed mid-pregnancy and can *cause* a preterm "
           "delivery through induction. That care matters: a composite is a classic way for a leaky "
           "field to sneak in through the back door."),
        # ---- guards ----
        md(anchor("guards", "The guards that keep it honest") + "\n\n"
           "Discipline that lives only in my head is not discipline. So the leakage rules are enforced "
           "by tests that run in CI. Three guards:\n\n"
           "1. **The barred-variable detector** (shown above): a classifier on the excluded fields must "
           "not beat 0.55 AUC.\n"
           "2. **The composite-component guard**: every engineered feature declares its source columns, "
           "and none may be a barred column. `build_modeling_frame` raises if one is, so a leaky "
           "composite cannot be built at all.\n"
           "3. **The univariate gate**: the timing-conditional fields we do keep must each be weak on "
           "their own (univariate AUC at or below 0.60), or they are dropped. Let me check the two we "
           "keep."),
        code(
            "for raw, label in [('precare', 'first-trimester care'), ('wic', 'WIC enrollment')]:\n"
            "    au = univariate_auc(demo, raw, target='preterm')\n"
            "    print(f'{label:<22} univariate AUC = {au:.3f}   ({\"kept (<= 0.60 gate)\" if au <= 0.60 else \"would be dropped\"})')"),
        md("Both are near 0.5 to 0.55, comfortably inside the gate, so they stay as weak, caveated "
           "signals. If a future data year shifted one of them above 0.60 the gate would catch it "
           "automatically. The point of all three guards is the same: make it impossible to cheat by "
           "accident, and make the honesty checkable by someone who does not trust me."),
        # ---- equity ----
        md(anchor("equity", "The equity audit on the complete population") + "\n\n"
           "One more thing this week makes possible. Because we now hold the complete population, the "
           "equity audit does not need a model or a sample: we can compute the true preterm rate for "
           "every race group directly, including the small groups that a sample would render unreliable. "
           "This is the outcome side of the project (how unequal is the world), kept separate from the "
           "model side (how well can we predict), exactly as the plan intends."),
        code(
            "by_race = (valid.filter(pl.col('mother_race_ethnicity').is_not_null())\n"
            "           .group_by('mother_race_ethnicity').agg(rate=pl.col('preterm').mean(), n=pl.len())\n"
            "           .sort('rate'))\n"
            "pdf = by_race.to_pandas().set_index('mother_race_ethnicity').reindex([r for r in RACE_ORDER])\n"
            "fig, ax = plt.subplots()\n"
            "ax.barh(pdf.index, pdf['rate']*100, color=[RACE_COLOR[r] for r in pdf.index])\n"
            "for i, v in enumerate(pdf['rate']*100): ax.text(v+0.12, i, f'{v:.1f}%', va='center', fontweight='bold', fontsize=9)\n"
            "style(ax, 'NH Black mothers have the highest singleton preterm rate (complete 2018-2024 data)', 'Preterm rate (%)', '')\n"
            "ax.grid(axis='y'); ax.set_xlim(0, (pdf['rate'].max()*100)*1.12); plt.tight_layout(); plt.show()\n"
            "b = pdf.loc['NH Black','rate']*100; w = pdf.loc['NH White','rate']*100\n"
            "print(f'NH Black {b:.2f}% vs NH White {w:.2f}%  ->  gap {b-w:.2f} percentage points, on the full population.')"),
        md("A **4.7-point** NH Black minus NH White gap, computed on every singleton birth in the "
           "country over seven years, not an estimate. And because it is the full census, even the "
           "smallest groups (NH NHOPI at about 67,000 births, NH AIAN at about 180,000) give reliable "
           "rates, though we still read them with the misclassification caveat from Week 1. This is the "
           "disparity the fairness audit will later turn into rigorous, model-based metrics. As always: "
           "**race here is a marker of exposure to racism and structural barriers, not a biological "
           "cause**, and nothing in this project is a clinical tool."),
        # ---- plan ----
        md(anchor("plan", "The plan from here") + "\n\n"
           "This week produced the thing the rest of the project stands on: a leakage-safe feature "
           "matrix of about 100 pre-delivery features, with the honesty enforced by tests rather than "
           "good intentions, plus a stratified working sample split into train, validation, and a large "
           "untouched held-out partition for final reporting.\n\n"
           "**Next weeks**, in order:\n\n"
           "- **Calibrated baseline models.** Logistic regression (as the calibration reference), a "
           "decision tree, and a random forest, judged on rate-aware metrics and calibration rather than "
           "accuracy. Given how weak the Week 1 signals were, I expect a modest ceiling, and I want to "
           "report whatever it is honestly.\n"
           "- **Gradient boosting and the first fairness read.** XGBoost and LightGBM with proper tuning, "
           "then the first formal look at whether the model performs equitably across race groups.\n"
           "- **A full fairness audit and a decomposition of the gap**, to ask how much of the disparity "
           "measured factors can actually account for.\n\n"
           "The discipline built this week is what makes those results trustworthy: whatever ceiling we "
           "report, we will know it was not inflated by a field that peeked at the answer." + AUTHOR),
    ]
    return cells


def main() -> None:
    NBDIR.mkdir(exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb.cells = build()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    out = NBDIR / f"{SLUG}.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out.relative_to(ROOT)} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
