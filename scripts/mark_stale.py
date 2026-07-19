"""Mark the superseded sample-era notebooks (00-10) and phase scripts as stale.

The pre-rebuild artifacts were computed on a ~2M-row spread sample and are superseded by the
canonical full-data weekly track (week1_01 onward). This tool prepends a banner so nobody cites a
sample-era number by mistake. Idempotent: running twice adds nothing.

Run: ./.venv/bin/python scripts/mark_stale.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "SUPERSEDED (sample-era)"
NB_BANNER = (
    "> **" + MARK + ":** this notebook was computed on the superseded ~2M-row spread sample. "
    "Its numbers are NOT canonical and must not be cited. The canonical full-data (2018-2024, "
    "~24.9M singletons) track lives in the `week*_*.ipynb` notebooks, starting at "
    "[week1_01_problem_and_acquisition.ipynb](week1_01_problem_and_acquisition.ipynb)."
)
PY_BANNER = (
    MARK + ": computed on the superseded ~2M-row spread sample; not canonical. "
    "The canonical full-data pipeline lives in scripts/week*_*.py."
)
NOTEBOOKS = [f"{i:02d}" for i in range(11)]
SCRIPTS = ["phase1_national_eda.py", "phase1_sample_eda.py", "phase2_build_dataset.py",
           "phase2_ceiling_check.py", "phase3_baselines.py", "phase4_boosting_fairness.py",
           "phase56_benchmark.py", "phase7_responsible_ai.py", "phase8_exploration.py",
           "acquire_spread_samples.py", "build_notebooks.py", "build_dashboard_data.py"]


def main() -> None:
    for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        if nb_path.name[:2] not in NOTEBOOKS or "_" not in nb_path.name[:3]:
            continue
        nb = json.loads(nb_path.read_text())
        first = "".join(nb["cells"][0].get("source", [])) if nb["cells"] else ""
        if MARK in first:
            continue
        nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": NB_BANNER})
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print(f"banner -> {nb_path.name}")
    for name in SCRIPTS:
        p = ROOT / "scripts" / name
        text = p.read_text()
        if MARK in text:
            continue
        if text.startswith('"""'):
            p.write_text(text.replace('"""', '"""' + PY_BANNER + "\n\n", 1))
        else:
            p.write_text('"""' + PY_BANNER + '"""\n' + text)
        print(f"banner -> scripts/{name}")


if __name__ == "__main__":
    main()
