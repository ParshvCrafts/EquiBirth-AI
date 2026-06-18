"""Download natality CSVs from the NBER mirror and record integrity metadata.

The full per-year CSV is large (roughly 2.5 GB). For development and CI we support a byte-range
sample download that is trimmed to the last complete line so it parses cleanly. The manifest records
a SHA-256, byte size, row count, source URL, and download date per file so a silently revised remote
file is detected (NFR6).
"""

from __future__ import annotations

import datetime as _dt
import json
import urllib.request
from pathlib import Path

from equibirth.utils.io import ensure_dir, sha256sum

CSV_URL_TEMPLATE = "https://data.nber.org/nvss/natality/csv/{year}/natality{year}us.csv"


def build_url(year: int, template: str = CSV_URL_TEMPLATE) -> str:
    """Return the NBER CSV URL for a given year."""
    return template.format(year=year)


def _trim_to_last_newline(data: bytes) -> bytes:
    """Drop a trailing partial line (range downloads cut mid-row)."""
    cut = data.rfind(b"\n")
    return data[:cut] if cut != -1 else data


def download_csv(
    year: int,
    out_dir: str | Path,
    *,
    max_bytes: int | None = None,
    template: str = CSV_URL_TEMPLATE,
    timeout: int = 600,
) -> Path:
    """Download a year's CSV to ``out_dir``.

    ``max_bytes`` requests only the first N bytes via an HTTP Range header (a representativeness-free
    sample for code validation; see load.load_natality_csv caveat). Without it, the full file is
    downloaded. Returns the written path.
    """
    out_dir = ensure_dir(out_dir)
    url = build_url(year, template)
    suffix = "_sample" if max_bytes else ""
    out_path = out_dir / f"natality{year}{suffix}.csv"

    req = urllib.request.Request(url)
    if max_bytes:
        req.add_header("Range", f"bytes=0-{max_bytes - 1}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if max_bytes:
        data = _trim_to_last_newline(data)
    out_path.write_bytes(data)
    return out_path


def count_csv_rows(path: str | Path) -> int:
    """Count data rows (excluding the header) without loading the file into memory."""
    path = Path(path)
    with path.open("rb") as f:
        total = sum(1 for _ in f)
    return max(total - 1, 0)


def write_manifest_entry(
    manifest_path: str | Path,
    path: str | Path,
    *,
    year: int,
    url: str,
    is_sample: bool,
) -> dict:
    """Add or update a file's integrity record in the JSON manifest and return the entry."""
    manifest_path = Path(manifest_path)
    path = Path(path)
    entry = {
        "year": year,
        "file": path.name,
        "url": url,
        "is_sample": is_sample,
        "sha256": sha256sum(path),
        "bytes": path.stat().st_size,
        "rows": count_csv_rows(path),
        "downloaded": _dt.date.today().isoformat(),
    }
    manifest: dict = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[path.name] = entry
    ensure_dir(manifest_path.parent)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return entry


def verify_manifest(manifest_path: str | Path, data_dir: str | Path) -> list[str]:
    """Re-hash files referenced by the manifest; return a list of mismatch messages (empty = ok)."""
    manifest_path = Path(manifest_path)
    data_dir = Path(data_dir)
    problems: list[str] = []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, entry in manifest.items():
        fpath = data_dir / name
        if not fpath.is_file():
            problems.append(f"{name}: missing on disk")
            continue
        if sha256sum(fpath) != entry["sha256"]:
            problems.append(f"{name}: sha256 mismatch")
    return problems
