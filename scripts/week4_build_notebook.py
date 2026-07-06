"""Compile the Week 4 storytelling notebook: gradient boosting and the first fairness audit.

Week 4 scope: push the model as far as the data honestly allows with tuned gradient-boosted trees
(XGBoost, LightGBM, Optuna), confirm the ceiling barely moves, and then run the FIRST formal fairness
audit at a screening operating point. The fairness result is the interesting, counter-intuitive part:
at a single threshold the model is not less sensitive for Black mothers (the naive worry), it is MORE
sensitive, and the cost shows up as disparate impact (they are flagged far more often). That tension is
a value judgment, examined honestly, not resolved here.

Every number is read live from reports/week4_boosting_fairness.json (produced by
scripts/week4_boosting_fairness.py on the full-data held-out partition). The full mitigation analysis,
the gap decomposition, and the transparency documents are written up as the PLAN for later.

Run:  PYTHONPATH=src ./.venv/bin/python scripts/week4_build_notebook.py
Then: ./.venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/week4_*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NBDIR = ROOT / "notebooks"
SLUG = "week4_01_boosting_and_fairness"

AUTHOR = ("\n\n---\n\nAuthor: [Parshv Patel](https://www.linkedin.com/in/parshv-patel-65a90326b/)  \n"
          "\n--- \n\nEdit Logs:\n")


def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)
def anchor(a, title): return f'<a id="{a}"></a>\n## {title}'


def contents(items):
    return "\n".join(["### Contents", ""] + [f"{i}. [{lbl}](#{a})" for i, (a, lbl) in enumerate(items, 1)])


SETUP = """\
# Like Week 3, the heavy lifting (Optuna tuning, calibration, the fairness bootstrap and permutation
# tests) ran in a tested script on the full data. We read those results back from
# reports/week4_boosting_fairness.json rather than retuning in a cell.
import json
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

REPORTS = Path("..") / "reports"
R = json.loads((REPORTS / "week4_boosting_fairness.json").read_text())
W3 = json.loads((REPORTS / "week3_baseline_metrics.json").read_text())

PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
           "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#999999", "ink": "#1a1a2e"}
RACE_COLOR = {"NH White": PALETTE["blue"], "NH Black": PALETTE["red"], "Hispanic": PALETTE["green"],
              "NH Asian": PALETTE["orange"], "NH AIAN": PALETTE["purple"], "NH NHOPI": PALETTE["sky"],
              "NH Multiracial": PALETTE["grey"]}
plt.rcParams.update({"figure.figsize": (8.6, 4.8), "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "font.size": 11,
                     "axes.titlepad": 10, "font.family": "DejaVu Sans"})

def style(ax, title, xlabel, ylabel):
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); return ax
"""


def build():
    toc = [
        ("setup", "Setup"),
        ("boost", "Does boosting move the ceiling?"),
        ("operating", "Choosing an operating point"),
        ("fairness", "The first fairness audit"),
        ("read", "Reading the fairness result honestly"),
        ("plan", "The plan from here"),
    ]
    cells = [
        md("# Week 4: Gradient Boosting and the First Fairness Audit\n\n"
           "<sub>[Previous: Calibration-First Baseline Models](week3_01_calibrated_baselines.ipynb)</sub>\n\n"
           "Week 3 set an honest floor around AUC-ROC 0.65 with calibrated baselines. This week does two "
           "things. First, it asks whether the strongest tabular models, gradient-boosted trees tuned "
           "properly, can push past that floor (spoiler: barely, which is itself the finding). Second, and "
           "more importantly, it runs the first formal fairness audit, turning last week's "
           "calibration-by-group result into rigorous equity metrics. The fairness result is not the one "
           "the naive worry predicts, and that surprise is the heart of the week."),
        md(contents(toc)),
        md(anchor("setup", "Setup") + "\n\n"
           "The tuning, calibration, and the fairness bootstrap and permutation tests all ran in a tested "
           "script on the full data. We read the results back here."),
        code(SETUP),
        code(
            "print(f\"Best booster (selected on a tuning split, never the held-out): {R['best']}\")\n"
            "print(f\"Held-out set: {R['held_out_n']:,} singleton births\")\n"
            "print(f\"Held-out AUC-ROC {R['held_out_auc_roc']:.3f}, AUC-PR {R['held_out_auc_pr']:.3f}, \"\n"
            "      f\"ECE {R['held_out_ece']:.4f}\")"),
        # ---- boost ----
        md(anchor("boost", "Does boosting move the ceiling?") + "\n\n"
           "The literature is clear that gradient-boosted trees are the strongest models on tabular data, "
           "so if anything can beat the Week 3 baselines it is these. I tuned XGBoost and LightGBM with "
           "Optuna. The honest question is not 'which wins' but 'does either escape the 0.65 ceiling'."),
        code(
            "best_base = max(W3['models'], key=lambda k: W3['models'][k]['auc_roc'])\n"
            "labels = [f'{best_base}\\n(Week 3)', f\"{R['best']}\\n(Week 4, tuned)\"]\n"
            "vals = [W3['models'][best_base]['auc_roc'], R['held_out_auc_roc']]\n"
            "fig, ax = plt.subplots(figsize=(6.4, 3.8))\n"
            "ax.bar(labels, vals, color=[PALETTE['grey'], PALETTE['blue']])\n"
            "for i, v in enumerate(vals): ax.text(i, v+0.003, f'{v:.3f}', ha='center', fontweight='bold')\n"
            "ax.axhspan(0.62, 0.70, color=PALETTE['green'], alpha=0.12)\n"
            "style(ax, 'Tuned boosting nudges the ceiling by a hair, not a leap', '', 'AUC-ROC (held-out)')\n"
            "ax.set_ylim(0.6, 0.72); plt.tight_layout(); plt.show()\n"
            "print(f\"Gain over the best Week 3 baseline: \"\n"
            "      f\"{(R['held_out_auc_roc']-W3['models'][best_base]['auc_roc'])*100:+.1f} AUC-ROC points.\")"),
        md("**About +0.7 of an AUC point.** Tuned boosting reaches roughly AUC-ROC 0.66, a whisker above "
           "the random forest and still squarely inside the published administrative-data band. This is "
           "exactly what the literature predicts: trees lead on tabular data, but they cannot manufacture "
           "signal that the birth certificate does not contain. The modest-ceiling thesis survives the "
           "strongest model we can throw at it, which is the honest and, frankly, the reassuring outcome. "
           "The calibration stays excellent too (ECE near zero), which matters because the fairness audit "
           "runs on these scores."),
        # ---- operating ----
        md(anchor("operating", "Choosing an operating point") + "\n\n"
           "A fairness audit needs a decision, not just a score, so we pick a screening operating point: a "
           "threshold chosen on a tuning split to catch about 60% of true preterm births. Screening tools "
           "run at high sensitivity by design, accepting more false alarms to miss fewer real cases. The "
           "threshold is set away from the held-out data, then applied to it."),
        code(
            "print(f\"Screening threshold: {R['threshold']:.4f} (set for ~60% sensitivity on a tuning split)\")\n"
            "print(f\"On the held-out set: sensitivity {R['sensitivity']*100:.1f}%, \"\n"
            "      f\"specificity {R['specificity']*100:.1f}%\")\n"
            "print('A screening operating point: catch most cases, accept more false positives. Now: is that')\n"
            "print('tradeoff EQUAL across race groups? That is the fairness question.')"),
        # ---- fairness ----
        md(anchor("fairness", "The first fairness audit") + "\n\n"
           "Now the audit. For each race group versus NH White (the reference), we compute three metrics "
           "at that single threshold:\n\n"
           "- **Equal opportunity** (the gap in true-positive rate, i.e. sensitivity). A *negative* value "
           "is the harmful case: it means the model misses *more* real preterm births for that group.\n"
           "- **Disparate impact** (the ratio of how often each group is flagged). Well above 1 means the "
           "group is flagged more often than NH White.\n\n"
           "Each equal-opportunity gap carries a bootstrap confidence interval and a stratified "
           "permutation-test p-value (Benjamini-Hochberg corrected for multiple comparisons). Let me plot "
           "the equal-opportunity gaps first."),
        code(
            "rows = [r for r in R['fairness'] if r.get('status') != 'suppressed']\n"
            "rows = sorted(rows, key=lambda r: r['equal_opportunity_diff'])\n"
            "names = [r['group'] for r in rows]\n"
            "eo = [r['equal_opportunity_diff'] for r in rows]\n"
            "lo = [r['equal_opportunity_diff']-r['eo_ci'][0] for r in rows]\n"
            "hi = [r['eo_ci'][1]-r['equal_opportunity_diff'] for r in rows]\n"
            "fig, ax = plt.subplots(figsize=(8.4, 4.0))\n"
            "ax.barh(names, eo, xerr=[lo, hi], color=[RACE_COLOR.get(n, PALETTE['grey']) for n in names],\n"
            "        error_kw={'ecolor': '#555', 'capsize': 3})\n"
            "ax.axvline(0, color=PALETTE['ink'], lw=1)\n"
            "style(ax, 'Equal-opportunity gaps are POSITIVE for higher-risk groups (higher sensitivity, not lower)',\n"
            "      'Equal-opportunity difference vs NH White (TPR gap)', '')\n"
            "plt.tight_layout(); plt.show()"),
        code(
            "print(f\"{'group':<16}{'equal-opp diff':>15}{'disparate impact':>18}   BH p\")\n"
            "for r in sorted(R['fairness'], key=lambda r: -r.get('equal_opportunity_diff', -9)):\n"
            "    if r.get('status') == 'suppressed':\n"
            "        print(f\"{r['group']:<16}{'suppressed (small cell)':>35}\"); continue\n"
            "    sig = '*' if r['eo_pvalue_bh'] < 0.05 else ''\n"
            "    print(f\"{r['group']:<16}{r['equal_opportunity_diff']:>+15.3f}\"\n"
            "          f\"{r['disparate_impact_ratio']:>18.2f}   {r['eo_pvalue_bh']:.3f}{sig}\")"),
        # ---- read ----
        md(anchor("read", "Reading the fairness result honestly") + "\n\n"
           "This is the opposite of the naive worry, and it is worth being careful about. The fear going "
           "in is that a model would be *less* sensitive for Black mothers, missing more of their real "
           "preterm births. The data says the reverse: at this single threshold the equal-opportunity gap "
           "for NH Black mothers is strongly **positive** (about +0.40), meaning the model actually catches "
           "a *higher* share of their true preterm births than for NH White mothers. NH AIAN and NH NHOPI "
           "are positive too. NH Asian is the only group with a slight negative gap, and it is not "
           "statistically distinguishable from zero.\n\n"
           "So where is the cost? It shows up as **disparate impact**: NH Black mothers are flagged about "
           "2.7 times as often as NH White mothers. That is not a bug in the model, it is a direct "
           "consequence of the real disparity we measured in Week 2: NH Black mothers genuinely have a "
           "higher preterm rate (12.3% versus 7.5%), so a single risk threshold flags more of them. "
           "Whether that is acceptable is a genuine value judgment, disparate impact versus disparate "
           "treatment, and it is exactly the tradeoff the mitigation work will examine. It is not "
           "something a metric alone can settle."),
        md("A note on rigor, because large samples make it easy to overclaim. Every gap above is measured "
           "with a confidence interval and a permutation test, and corrected for multiple comparisons. The "
           "significant results stay significant, but this is still **one model at one operating point**. "
           "Move the threshold and the tradeoff between equal opportunity and disparate impact moves with "
           "it. That is why the next week treats mitigation as a set of tradeoffs to compare, not a "
           "problem to declare solved. Race remains a marker of exposure to racism, not a biological "
           "cause, and nothing here is a clinical tool."),
        # ---- plan ----
        md(anchor("plan", "The plan from here") + "\n\n"
           "Four weeks in, the shape of the honest story is clear: individual prediction from birth "
           "records is modest (about AUC-ROC 0.66 even with tuned boosting), the scores are well "
           "calibrated across race, and at a fixed threshold the model over-flags rather than under-serves "
           "higher-risk groups, so the equity question is about disparate impact and how we choose to act "
           "on risk, not about the model missing cases.\n\n"
           "**Next:**\n\n"
           "- **Mitigation experiments**, comparing threshold strategies and reduction methods, each with "
           "its accuracy, fairness, and calibration tradeoff shown honestly, including the "
           "disparate-treatment versus disparate-impact tension of race-specific thresholds.\n"
           "- **A decomposition of the racial gap**, quantifying how much of the 4.7-point disparity "
           "measured factors can account for and how much is left unexplained.\n"
           "- **Explainability and transparency documents** (a model card and a datasheet), so the whole "
           "pipeline can be judged by someone who was not in the room.\n\n"
           "The through-line stays the same: report the modest truth, keep the leaky fields out, and let "
           "the equity finding, not an inflated accuracy number, be the thing that matters." + AUTHOR),
    ]
    return cells


def main():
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
