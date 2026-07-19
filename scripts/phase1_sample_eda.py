"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Phase 1 smoke run on the real 2023 development sample.

Loads the sample, records a manifest entry, emits a few captioned EDA plots, and prints real
preterm rates by race/ethnicity and SES proxy. The sample is a head slice of the NBER CSV and is
NOT nationally representative, so every number here is for code validation, not headline reporting.

Run: ./.venv/Scripts/python.exe scripts/phase1_sample_eda.py
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from equibirth.ingest import download, load
from equibirth.viz import eda
from equibirth.viz.eda import EDUCATION_LABELS, PAYMENT_LABELS

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "raw" / "natality2023_sample.csv"
FIG = ROOT / "reports" / "figures"


def main() -> None:
    if not SAMPLE.is_file():
        raise SystemExit("Run the sample download first; see DECISION_LOG / README.")

    download.write_manifest_entry(
        ROOT / "data" / "raw" / "manifest.json", SAMPLE,
        year=2023, url=download.build_url(2023), is_sample=True,
    )

    df = load.load_natality_csv(SAMPLE)
    print(f"loaded rows={df.height} cols={df.width}")

    valid = df.filter(pl.col("preterm").is_not_null())
    print(f"overall preterm rate (sample, non-representative): {valid['preterm'].mean():.4f}")

    by_race = (
        valid.filter(pl.col("mother_race_ethnicity").is_not_null())
        .group_by("mother_race_ethnicity")
        .agg(rate=pl.col("preterm").mean(), n=pl.len())
        .sort("rate", descending=True)
    )
    print("\npreterm rate by race/ethnicity (sample):")
    for row in by_race.iter_rows(named=True):
        print(f"  {row['mother_race_ethnicity']:<16} {row['rate']*100:5.1f}%  (n={row['n']})")

    eda.plot_preterm_rate_by_group(
        df, "mother_race_ethnicity", FIG / "sample_preterm_by_race.png",
        title="Preterm rate by race/ethnicity",
    )
    eda.plot_preterm_rate_by_group(
        df, "meduc", FIG / "sample_preterm_by_education.png",
        title="Preterm rate by maternal education", label_map=EDUCATION_LABELS,
    )
    eda.plot_preterm_rate_by_group(
        df, "pay", FIG / "sample_preterm_by_payment.png",
        title="Preterm rate by payment source (SES proxy)", label_map=PAYMENT_LABELS,
    )
    eda.plot_missingness(
        df, ["meduc", "pay", "wic", "bmi", "previs", "precare", "rf_pdiab", "oegest_comb"],
        FIG / "sample_missingness.png",
    )
    print(f"\nfigures written to {FIG}")


if __name__ == "__main__":
    main()
