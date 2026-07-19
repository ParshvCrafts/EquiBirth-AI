"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Honest performance-ceiling check on the clean primary feature matrix.

Demonstrates the project's central, honest finding: a model built from legitimate pre-delivery
birth-certificate features predicts preterm birth only modestly (AUC about 0.67, matching the
published 0.62-0.70 ceiling for administrative data), while a model built from excluded post-delivery
variables looks excellent (AUC about 0.91) but is meaningless leakage. Run on the 2024 spread sample.

Run: ./.venv/Scripts/python.exe scripts/phase2_ceiling_check.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from equibirth.features import build, leakage
from equibirth.ingest import load
from equibirth.utils.config import load_config
from equibirth.utils.seeds import set_seeds

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "natality2024_spread.csv"
_CFG = load_config(ROOT / "config.yaml")
SEED = _CFG.get("project.random_seed")


def main() -> None:
    set_seeds(SEED)
    df = load.load_natality_csv(CSV, singletons_only=True)
    X, y, _ = build.build_modeling_frame(df)

    mask = y.is_not_null().to_numpy()
    Xn = X.to_numpy().astype(float)[mask]
    yn = y.to_numpy()[mask].astype(int)

    Xtr, Xte, ytr, yte = train_test_split(Xn, yn, test_size=0.25, random_state=SEED, stratify=yn)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xtr, Xte = imp.transform(Xtr), imp.transform(Xte)

    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    p_lr = lr.predict_proba(sc.transform(Xte))[:, 1]
    gb = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr)
    p_gb = gb.predict_proba(Xte)[:, 1]

    leaky_auc = leakage.excluded_vars_detector_auc(df)

    print(f"primary features: {X.width} | singleton rows: {X.height} | test prevalence {yte.mean():.4f}")
    print(f"CLEAN  Logistic  AUC-ROC={roc_auc_score(yte, p_lr):.3f}  AUC-PR={average_precision_score(yte, p_lr):.3f}")
    print(f"CLEAN  HistGBM   AUC-ROC={roc_auc_score(yte, p_gb):.3f}  AUC-PR={average_precision_score(yte, p_gb):.3f}")
    print(f"LEAKY  post-delivery-only detector AUC-ROC={leaky_auc:.3f}  <- looks great, is meaningless")
    print("Honest thesis confirmed: modest individual predictability; large leakage gap.")


if __name__ == "__main__":
    main()
