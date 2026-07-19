"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Acquire representative spread samples for every natality year (2019-2024).

Each full-year CSV is ~2.2 GB and the link throttles, so a full pull times out. A spread sample
(chunks at evenly spaced byte offsets) is representative (FINDINGS F2). This builds one per year,
records a manifest entry, and prints row counts. Run in the background; it is bandwidth-bound.

Run: ./.venv/Scripts/python.exe scripts/acquire_spread_samples.py
"""

from __future__ import annotations

from pathlib import Path

from equibirth.ingest import download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "manifest.json"
YEARS = [2019, 2020, 2021, 2022, 2023, 2024]


def main() -> None:
    for year in YEARS:
        out = RAW / f"natality{year}_spread.csv"
        if out.is_file():
            print(f"{year}: already present, skipping")
        else:
            print(f"{year}: downloading spread sample...", flush=True)
            out = download.build_spread_sample(year, RAW)
        entry = download.write_manifest_entry(
            MANIFEST, out, year=year, url=download.build_url(year), is_sample=True
        )
        print(f"{year}: rows={entry['rows']:,} bytes={entry['bytes']:,}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
