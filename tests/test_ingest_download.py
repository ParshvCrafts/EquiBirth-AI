"""Tests for download URL building and manifest integrity (no network required)."""

from equibirth.ingest import download


def test_build_url():
    assert download.build_url(2024) == "https://data.nber.org/nvss/natality/csv/2024/natality2024us.csv"


def test_trim_to_last_newline():
    assert download._trim_to_last_newline(b"a\nb\nc") == b"a\nb"
    assert download._trim_to_last_newline(b"a\nb\n") == b"a\nb"


def test_count_csv_rows(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("header\n1\n2\n3\n", encoding="utf-8")
    assert download.count_csv_rows(f) == 3


def test_manifest_write_and_verify_roundtrip(tmp_path):
    data = tmp_path / "natality2099_sample.csv"
    data.write_text("header\n1\n2\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    entry = download.write_manifest_entry(
        manifest, data, year=2099, url="http://x", is_sample=True
    )
    assert entry["rows"] == 2
    assert entry["year"] == 2099
    assert download.verify_manifest(manifest, tmp_path) == []

    # Corrupt the file -> verify reports a mismatch.
    data.write_text("header\n1\n2\n3\n", encoding="utf-8")
    problems = download.verify_manifest(manifest, tmp_path)
    assert any("sha256 mismatch" in p for p in problems)
