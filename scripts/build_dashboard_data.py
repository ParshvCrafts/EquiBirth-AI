"""Precompute the dashboard's data bundle so the Streamlit app loads verified JSON (and runs on a
clone where the gitignored parquet is absent). All descriptive numbers are regenerated here from the
modeling parquet; model-performance scalars are carried from the committed phase reports with their
source noted. No raw rows are shipped, only aggregates.

Run: PYTHONPATH=src ./.venv/Scripts/python.exe scripts/build_dashboard_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from equibirth.explore import analysis as ea
from equibirth.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
DATA = ROOT / "data" / "processed" / "modeling_2019_2024.parquet"
OUT = ROOT / "reports" / "dashboard_data.json"
PHASE8 = ROOT / "reports" / "phase8_exploration.json"

EDUCATION_LABELS = {
    1: "<8th grade", 2: "9-12, no diploma", 3: "HS grad/GED", 4: "Some college",
    5: "Associate", 6: "Bachelor", 7: "Master", 8: "Doctorate/Prof",
}


def main() -> None:
    df = pl.read_parquet(DATA)

    rate_by_race = ea.preterm_rate_by(df, "mother_race_ethnicity").to_dicts()
    inter_edu = ea.intersectional_rate(df, "mother_race_ethnicity", "meduc").to_dicts()
    gap_edu = ea.gap_within_strata(
        df, "mother_race_ethnicity", "meduc", focal="NH Black", reference="NH White").to_dicts()
    temporal = ea.temporal_rates(df, group_col="mother_race_ethnicity").to_dicts()

    phase8 = json.loads(PHASE8.read_text()) if PHASE8.exists() else {}

    bundle = {
        "meta": {
            "n_rows": df.height,
            "years": sorted(df["birth_year"].unique().to_list()),
            "education_labels": EDUCATION_LABELS,
            "source": "data/processed/modeling_2019_2024.parquet (singleton 2019-2024)",
        },
        "rate_by_race": rate_by_race,
        "intersectional_education": inter_edu,
        "gap_black_white_by_education": gap_edu,
        "temporal_by_race": temporal,
        "clusters": phase8.get("unsupervised", {}).get("cluster_profiles", []),
        "ceiling_probe": phase8.get("ceiling_probe", {}),
        "covid_period_shift": phase8.get("temporal", {}).get("covid_period_shift", []),
        "intersectional_scalars": {
            "black_college_rate": phase8.get("intersectional", {}).get("black_college_rate"),
            "black_college_n": phase8.get("intersectional", {}).get("black_college_n"),
            "white_hs_or_less_rate": phase8.get("intersectional", {}).get("white_hs_or_less_rate"),
            "white_hs_or_less_n": phase8.get("intersectional", {}).get("white_hs_or_less_n"),
        },
        # Verified model-performance headlines (sources noted; see FINDINGS F9-F11, reports/*.md).
        "model_findings": {
            "best_model": "XGBoost (Optuna)",
            "auc_roc": 0.657, "auc_pr": 0.182, "ece": 0.001,
            "leaky_auc": 0.913,
            "fraction_near_base_rate": 0.85,
            "raw_black_white_gap_pp": 5.1,
            "adjusted_gap_pp": 3.4,
            "explained_share_primary": 0.33,
            "unexplained_share_primary": 0.67,
            "disparate_impact_black": 2.86,
            "source": "FINDINGS F9-F11; reports/phase4_boosting_fairness.md, model_card.md",
        },
    }
    OUT.write_text(json.dumps(bundle, indent=2))
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
