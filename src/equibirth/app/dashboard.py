"""EquiBirth AI: interactive equity dashboard (educational, NOT a clinical tool).

Tells one coherent story from verified numbers (reports/dashboard_data.json): preterm birth is only
modestly predictable from birth-certificate data, the Black-White gap is large and does not close with
education, and careful, calibrated, transparently-audited ML still yields population-level equity
insight. Guardrails (SPEC FR11): prominent not-a-clinical-tool disclaimer, race-as-social-construct
framing, and deliberately NO individual risk calculator, NO race-specific thresholds, and NO race as a
modifiable what-if input.

Run: ./.venv/Scripts/streamlit run src/equibirth/app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "reports" / "dashboard_data.json"

# Okabe-Ito colorblind-safe palette.
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#999999",
     "ink": "#1a1a2e", "paper": "#FAFAFA"}
RACE_ORDER = ["NH White", "NH Asian", "Hispanic", "NH Multiracial", "NH NHOPI", "NH AIAN", "NH Black"]
RACE_COLOR = {r: C["grey"] for r in RACE_ORDER}
RACE_COLOR.update({"NH White": C["blue"], "NH Black": C["red"], "Hispanic": C["green"],
                   "NH Asian": C["orange"]})


@st.cache_data
def load() -> dict:
    return json.loads(DATA.read_text())


def _layout(fig: go.Figure, title: str, xtitle: str, ytitle: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color=C["ink"]), x=0.02),
        xaxis_title=xtitle, yaxis_title=ytitle,
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=C["ink"]),
        margin=dict(l=60, r=30, t=60, b=50), height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor=C["grey"])
    fig.update_yaxes(showgrid=True, gridcolor="#ECECEC", zeroline=False)
    return fig


def disclaimer_banner() -> None:
    st.markdown(
        f"""<div style="background:{C['red']}1A;border-left:6px solid {C['red']};
        padding:14px 18px;border-radius:6px;margin-bottom:10px">
        <b style="color:{C['red']}">Educational and research demonstration, NOT a clinical tool.</b>
        Nothing here should be used to screen, ration, prioritize, or deny care to any person.
        It illustrates measured population-level disparities and the limits of prediction.</div>""",
        unsafe_allow_html=True,
    )


def race_construct_note() -> None:
    with st.expander("On race in this analysis (read me)", expanded=False):
        st.markdown(
            "Race and ethnicity are **social constructs and markers of exposure to racism and "
            "structural barriers, not biological causes** of preterm birth. Where race appears below "
            "it documents measured disparities and the unequal distribution of risk, it does not imply "
            "a genetic or innate difference. Race is never used here as a modifiable input or to set "
            "person-level decision thresholds.")


def section_problem(d: dict) -> None:
    st.header("1. The problem")
    st.markdown(
        "**Preterm birth** (delivery before 37 weeks) is a leading driver of infant mortality and "
        "lifelong morbidity. In the United States it is also deeply unequal by race. This dashboard "
        "uses **{:,} singleton births (2019-2024)** from the CDC/NCHS natality public-use files to ask "
        "two questions: how well can we predict preterm birth from birth-certificate data, and how "
        "equitable are the outcomes?".format(d["meta"]["n_rows"]))
    c1, c2, c3 = st.columns(3)
    mf = d["model_findings"]
    c1.metric("Honest model ceiling (AUC-ROC)", f"{mf['auc_roc']:.3f}",
              help="Clean pre-delivery features. Published admin-data range 0.62-0.70.")
    c2.metric("Leaky model AUC (the trap)", f"{mf['leaky_auc']:.3f}",
              help="Built from post-delivery variables; looks great, means nothing.")
    c3.metric("Black-White gap (raw)", f"{mf['raw_black_white_gap_pp']:.1f} pp",
              help="Singleton preterm rate, NH Black minus NH White.")
    st.caption("Sources: CDC NVSS; March of Dimes; KFF. See the Findings & limitations section.")


def section_rate_by_race(d: dict) -> None:
    st.header("2. Preterm rate by race and ethnicity")
    rows = [r for r in d["rate_by_race"] if r["rate"] is not None
            and r["mother_race_ethnicity"] in RACE_ORDER]
    rows.sort(key=lambda r: r["rate"])
    labels = [r["mother_race_ethnicity"] for r in rows]
    rates = [r["rate"] * 100 for r in rows]
    fig = go.Figure(go.Bar(
        x=rates, y=labels, orientation="h",
        marker_color=[RACE_COLOR[l] for l in labels],
        text=[f"{v:.1f}%" for v in rates], textposition="outside"))
    fig = _layout(fig, "NH Black mothers have the highest singleton preterm rate",
                  "Preterm rate (%)", "")
    fig.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig, width='stretch')
    st.caption("Each bar is the full-population singleton rate; the ordering reproduces published "
               "NVSS figures. Race is a marker of exposure to racism, not a cause.")


def section_intersectional(d: dict) -> None:
    st.header("3. Education does not close the gap")
    st.markdown(
        "If the disparity were driven by socioeconomic status, it should shrink as education rises. "
        "**It does not.** The Black-White gap is flat-to-widening across every education level.")
    labels = d["meta"]["education_labels"]
    inter = d["intersectional_education"]
    fig = go.Figure()
    for race in ["NH White", "NH Black", "Hispanic", "NH Asian"]:
        xs, ys = [], []
        for e in sorted(int(k) for k in labels):
            row = next((r for r in inter if r["mother_race_ethnicity"] == race
                        and r["meduc"] == e and r["rate"] is not None), None)
            if row:
                xs.append(labels[str(e)])
                ys.append(row["rate"] * 100)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=race,
                                 line=dict(color=RACE_COLOR[race], width=3)))
    fig = _layout(fig, "Preterm rate by maternal education, within race",
                  "Maternal education", "Preterm rate (%)")
    st.plotly_chart(fig, width='stretch')

    sc = d["intersectional_scalars"]
    if sc.get("black_college_rate") and sc.get("white_hs_or_less_rate"):
        st.markdown(
            f"""<div style="background:{C['yellow']}33;border-radius:8px;padding:16px;margin-top:6px">
            <b>The starkest comparison.</b> College-educated (bachelor's+) <b>NH Black</b> mothers have
            a preterm rate of <b>{sc['black_college_rate']*100:.1f}%</b> (n={sc['black_college_n']:,}),
            <b>higher</b> than <b>NH White</b> mothers with a high-school education or less
            (<b>{sc['white_hs_or_less_rate']*100:.1f}%</b>, n={sc['white_hs_or_less_n']:,}). A Black
            mother with a doctorate has a higher preterm rate than a White mother who never finished
            high school.</div>""", unsafe_allow_html=True)
    st.caption("Consistent with KFF and a 2.1M-birth-certificate analysis: the gap persists across "
               "education and insurance, pointing to structural rather than purely SES drivers.")


def section_temporal(d: dict) -> None:
    st.header("4. The COVID-era trend (a lesson in scale)")
    temporal = d["temporal_by_race"]
    fig = go.Figure()
    for race in RACE_ORDER:
        pts = sorted((r for r in temporal if r["mother_race_ethnicity"] == race),
                     key=lambda r: r["birth_year"])
        if not pts:
            continue
        wide = race in ("NH Black", "NH White")
        fig.add_trace(go.Scatter(
            x=[p["birth_year"] for p in pts], y=[p["rate"] * 100 for p in pts],
            mode="lines+markers", name=race,
            line=dict(color=RACE_COLOR[race], width=3 if wide else 1.4),
            opacity=1.0 if wide else 0.6))
    fig.add_vrect(x0=2019.5, x1=2021.5, fillcolor=C["yellow"], opacity=0.18, line_width=0,
                  annotation_text="COVID-era", annotation_position="top")
    fig = _layout(fig, "No meaningful national COVID-era shift in singleton preterm rate",
                  "Birth year", "Preterm rate (%)")
    st.plotly_chart(fig, width='stretch')
    st.caption("Localized hospital studies reported sharp lockdown-period decreases; the national "
               "administrative signal is flat (every large group within +/-0.1 pp). A real-looking "
               "local effect can vanish in the national aggregate. Causal claims withheld.")


def section_clusters(d: dict) -> None:
    st.header("5. Latent risk is clinical, not racial")
    clusters = [c for c in d["clusters"] if c["n"] >= 100]
    clusters.sort(key=lambda c: c["preterm_rate"])
    labels = [f"Cluster {c['cluster']}" for c in clusters]
    rates = [c["preterm_rate"] * 100 for c in clusters]
    ns = [c["n"] for c in clusters]
    fig = go.Figure(go.Bar(
        x=labels, y=rates, marker_color=C["purple"],
        text=[f"{v:.1f}%<br><span style='font-size:10px'>n={n:,}</span>" for v, n in zip(rates, ns)],
        textposition="outside"))
    fig = _layout(fig, "Unsupervised clusters span a 4x range in preterm rate",
                  "Feature-space cluster (KMeans)", "Preterm rate (%)")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width='stretch')
    st.caption("Clusters are defined by clinical and behavioral profiles (prior preterm birth, BMI, "
               "medical-risk count, parity), and every high-risk cluster is NH-White-plurality. The "
               "measured feature space sorts people by clinical risk, and that sorting does not "
               "reconstruct the racial gap, which stays diffuse. Weak separation (silhouette ~0.25) "
               "means risk is a continuum, not crisp subpopulations.")


def section_model(d: dict) -> None:
    st.header("6. Why prediction is modest (the ceiling)")
    cp = d.get("ceiling_probe", {}).get("ablation", {})
    if cp:
        order = ["race_only", "demographic", "demographic+SES", "full_clinical"]
        names = {"race_only": "Race only", "demographic": "+ Demographics",
                 "demographic+SES": "+ SES proxies", "full_clinical": "+ Clinical history"}
        xs = [names[k] for k in order if k in cp]
        ys = [cp[k]["auc_roc"] for k in order if k in cp]
        fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=C["blue"],
                               text=[f"{v:.3f}" for v in ys], textposition="outside"))
        fig.add_hline(y=0.5, line_dash="dot", line_color=C["grey"],
                      annotation_text="chance (0.50)")
        fig = _layout(fig, "Each feature layer adds little; the ceiling is intrinsic",
                      "Feature set (cumulative)", "Held-out AUC-ROC")
        fig.update_layout(showlegend=False, yaxis_range=[0.45, 0.70])
        st.plotly_chart(fig, width='stretch')
    mf = d["model_findings"]
    st.markdown(
        f"Race alone is barely better than a coin flip (AUC {cp.get('race_only', {}).get('auc_roc', 0):.3f}); "
        f"even all recorded features together reach only **{cp.get('full_clinical', {}).get('auc_roc', 0):.3f}**, "
        f"squarely in the published 0.62-0.70 administrative-data range. After isotonic calibration the "
        f"scores are well-calibrated **in aggregate** (ECE ~{mf['ece']:.3f}), but about "
        f"**{mf['fraction_near_base_rate']*100:.0f}%** of predictions sit within 5 points of the base "
        f"rate, so this supports population-level diagnosis, **not reliable individual risk scoring**.")


def section_fairness(d: dict) -> None:
    st.header("7. The fairness tradeoff and the unexplained gap")
    mf = d["model_findings"]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Decomposition of the gap")
        fig = go.Figure(go.Bar(
            x=["Explained by\nmeasured SES", "Unexplained\n(lower bound)"],
            y=[mf["explained_share_primary"] * 100, mf["unexplained_share_primary"] * 100],
            marker_color=[C["green"], C["red"]],
            text=[f"{mf['explained_share_primary']*100:.0f}%",
                  f"{mf['unexplained_share_primary']*100:.0f}%"], textposition="outside"))
        fig = _layout(fig, "About two-thirds of the gap is unexplained",
                      "", "Share of raw gap (%)")
        fig.update_layout(showlegend=False, height=380, yaxis_range=[0, 80])
        st.plotly_chart(fig, width='stretch')
    with c2:
        st.subheader("The screening-threshold tension")
        st.markdown(
            f"At a single screening threshold the model **detects more** real preterm cases in "
            f"higher-risk groups (equal opportunity satisfied), but **flags NH Black mothers about "
            f"{mf['disparate_impact_black']:.1f}x as often** as White mothers (disparate impact). "
            f"Race-specific thresholds would equalize this, but that is **disparate treatment**, in "
            f"legal and ethical tension. No single mitigation is presented as correct.")
    st.caption(
        f"The {mf['adjusted_gap_pp']:.1f} pp gap remaining after adjusting for measured SES is a "
        "**lower bound** on the structural contribution: education, payment, and WIC are themselves "
        "products of structural racism, so even the explained share is an overstatement. Association, "
        f"not proof of mechanism. Source: {mf['source']}.")


def section_limits() -> None:
    st.header("8. Findings and limitations")
    st.markdown(
        "- **Honest thesis.** Individual prediction from birth-certificate data is modest (AUC ~0.66); "
        "the racial disparity is large and only partly explained by measured factors.\n"
        "- **Calibration is aggregate-only.** Low ECE does not mean reliable individual risk scores.\n"
        "- **No geography.** Public-use natality files carry no state or county identifiers (post-2005).\n"
        "- **Associational.** Nothing here establishes causation; race is a marker of exposure to "
        "racism, not a cause.\n"
        "- **Representative samples.** Built from spread samples of the full NBER files; per-year "
        "national rates validated against published NVSS figures.\n"
        "- **Not a clinical tool.** Educational and research use only.")
    st.markdown("---")
    st.markdown(
        "Author: **Parshv Patel** &nbsp;|&nbsp; "
        "[LinkedIn](https://www.linkedin.com/in/parshv-patel-65a90326b/)")


def main() -> None:
    st.set_page_config(page_title="EquiBirth AI", page_icon="*", layout="wide")
    st.title("EquiBirth AI")
    st.markdown("##### Predicting preterm birth and auditing racial equity in U.S. maternal health")
    disclaimer_banner()
    race_construct_note()
    if not DATA.exists():
        st.error("reports/dashboard_data.json not found. Run scripts/build_dashboard_data.py first.")
        return
    d = load()
    sections = {
        "1. The problem": section_problem,
        "2. Rate by race": section_rate_by_race,
        "3. Education & the gap": section_intersectional,
        "4. COVID-era trend": section_temporal,
        "5. Latent risk clusters": section_clusters,
        "6. The modest ceiling": section_model,
        "7. Fairness & decomposition": section_fairness,
        "8. Findings & limits": lambda _d: section_limits(),
    }
    choice = st.sidebar.radio("Sections", list(sections), index=0)
    st.sidebar.markdown("---")
    st.sidebar.caption("Educational demo. Not a clinical tool. Race is a social construct.")
    sections[choice](d)


if __name__ == "__main__":
    main()
