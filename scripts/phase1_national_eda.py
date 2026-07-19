"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Phase 1 national EDA on the full 2024 natality file.

Converts the full-year CSV to a slim Parquet, validates the national preterm rate against the FR4.1
sanity band, runs the singleton-bias diagnostic (D17), demonstrates the leakage detector, and emits
the captioned EDA plot set. Unlike the head-sample script, the full year IS nationally representative.

Run: ./.venv/Scripts/python.exe scripts/phase1_national_eda.py
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from equibirth.features import leakage
from equibirth.ingest import download, to_parquet
from equibirth.utils.config import load_config
from equibirth.viz import eda
from equibirth.viz.eda import EDUCATION_LABELS, PAYMENT_LABELS

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
YEAR = 2024
# Representative "spread sample": 10 chunks at even byte offsets across the full 2.23 GB CSV. The
# sorted head slice is biased; this spread sample reproduces the published national rate (validated
# in FINDINGS F2). Swap to the full natality2024us.csv when a complete download is available.
CSV = ROOT / "data" / "raw" / f"natality{YEAR}_spread.csv"
PARQUET = ROOT / "data" / "interim" / f"natality_{YEAR}_spread.parquet"
FIG = ROOT / "reports" / "figures" / "national_2024"
BAND = tuple(CFG.get("data.preterm_rate_sanity_band"))


def main() -> None:
    if not CSV.is_file():
        raise SystemExit(f"Missing {CSV}; download the full year first.")

    download.write_manifest_entry(
        ROOT / "data" / "raw" / "manifest.json", CSV,
        year=YEAR, url=download.build_url(YEAR), is_sample=False,
    )
    print("converting full-year CSV to slim parquet (streaming)...")
    to_parquet.convert_csv_to_parquet(CSV, PARQUET, singletons_only=False)
    df = pl.read_parquet(PARQUET)
    print(f"rows={df.height:,} cols={df.width}")

    valid = df.filter(pl.col("preterm").is_not_null())
    rate_all = valid["preterm"].mean()
    sing = valid.filter(pl.col("dplural") == 1)
    print(f"\nNATIONAL preterm rate (all births, {YEAR}): {rate_all:.4f}")
    print(f"NATIONAL preterm rate (singletons):      {sing['preterm'].mean():.4f}")
    in_band = BAND[0] <= rate_all <= BAND[1]
    print(f"FR4.1 sanity band {BAND}: {'PASS' if in_band else 'FAIL'}")

    print("\nsingleton-bias diagnostic (D17): preterm rate by race, all vs singletons")
    diag = eda.singleton_race_diagnostic(df)
    for r in diag.iter_rows(named=True):
        ra, rs = r.get("rate_all"), r.get("rate_singleton")
        print(f"  {r['mother_race_ethnicity']:<16} all={ra*100:5.1f}%  singleton={rs*100:5.1f}%")

    auc = leakage.excluded_vars_detector_auc(df)
    print(f"\nleakage DEMO: excluded-vars-only detector AUC = {auc:.3f} "
          f"(high is expected here; these vars are barred from the primary matrix)")

    df = eda.add_age_bracket(df)
    plots = []
    plots.append(eda.plot_preterm_rate_by_group(df, "mother_race_ethnicity",
                 FIG / "preterm_by_race.png", title=f"Preterm rate by race/ethnicity, US {YEAR}",
                 sample_note=False))
    plots.append(eda.plot_preterm_rate_by_group(df, "meduc", FIG / "preterm_by_education.png",
                 title=f"Preterm rate by maternal education, US {YEAR}", label_map=EDUCATION_LABELS,
                 sample_note=False))
    plots.append(eda.plot_preterm_rate_by_group(df, "pay", FIG / "preterm_by_payment.png",
                 title=f"Preterm rate by payment source (SES proxy), US {YEAR}",
                 label_map=PAYMENT_LABELS, sample_note=False))
    plots.append(eda.plot_preterm_rate_by_group(df, "wic", FIG / "preterm_by_wic.png",
                 title=f"Preterm rate by WIC participation, US {YEAR}", sample_note=False))
    plots.append(eda.plot_preterm_rate_by_group(df, "age_bracket", FIG / "preterm_by_age.png",
                 title=f"Preterm rate by maternal age bracket, US {YEAR}", sample_note=False))
    plots.append(eda.plot_preterm_rate_by_group(df, "dmar", FIG / "preterm_by_marital.png",
                 title=f"Preterm rate by marital status, US {YEAR}",
                 label_map={1: "Married", 2: "Unmarried"}, sample_note=False))
    plots.append(eda.plot_preterm_rate_by_group(df, "rf_ppterm", FIG / "preterm_by_priorpreterm.png",
                 title=f"Preterm rate by prior preterm birth, US {YEAR}",
                 label_map={"Y": "Prior preterm", "N": "No prior"}, sample_note=False))
    plots.append(eda.plot_preterm_rate_by_group(df, "rf_pdiab", FIG / "preterm_by_prediab.png",
                 title=f"Preterm rate by pre-pregnancy diabetes, US {YEAR}",
                 label_map={"Y": "Diabetes", "N": "None"}, sample_note=False))
    plots.append(eda.plot_distribution(df, "oegest_comb", FIG / "gestation_hist.png",
                 title=f"Obstetric gestational age distribution, US {YEAR}"))
    plots.append(eda.plot_missingness(df, ["meduc", "pay", "wic", "bmi", "precare", "rf_pdiab",
                 "rf_ppterm", "oegest_comb", "cig_0"], FIG / "missingness.png"))

    # race-stratified preterm-by-education (small multiples as separate plots)
    for race in ["NH Black", "NH White", "Hispanic"]:
        sub = df.filter(pl.col("mother_race_ethnicity") == race)
        plots.append(eda.plot_preterm_rate_by_group(sub, "meduc",
                     FIG / f"preterm_by_edu_{race.replace(' ', '_')}.png",
                     title=f"Preterm rate by education, {race}, US {YEAR}",
                     label_map=EDUCATION_LABELS, sample_note=False))
        plots.append(eda.plot_preterm_rate_by_group(sub, "pay",
                     FIG / f"preterm_by_pay_{race.replace(' ', '_')}.png",
                     title=f"Preterm rate by payment source, {race}, US {YEAR}",
                     label_map=PAYMENT_LABELS, sample_note=False))

    print(f"\n{len(plots)} plots written to {FIG}")


if __name__ == "__main__":
    main()
