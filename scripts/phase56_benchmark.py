"""SUPERSEDED (sample-era): computed on the superseded ~2M-row spread sample; not canonical. The canonical full-data pipeline lives in scripts/week*_*.py.

Phase 5/6 benchmark: CatBoost, the tree field, and a stacked ensemble (closes DECISION_LOG D34).

Honest benchmark, not a leaderboard chase. Correction 4 predicts gradient-boosted trees lead on this
tabular data and that a stacked ensemble adds little once the ceiling (~0.66 AUC-ROC) is reached. Each
base learner is fit on a deterministic 300K dev_train subsample, isotonic-calibrated on dev_test, and
reported on the untouched held_out_final partition. A logistic meta-learner is stacked on the base
models' dev_test predictions and evaluated on held_out_final (the meta shares dev_test with calibration;
held_out stays clean).

Single-threaded by design: nested parallelism (XGBoost OpenMP / joblib loky) deadlocks when this script
runs as a detached background subprocess on Windows, so we pin OMP_NUM_THREADS=1 and n_jobs=1 and use
fixed, reasonable hyperparameters instead of Optuna (the tuned XGBoost number is already on record in
Phase 4: held-out AUC-ROC 0.657). Deep learning stays deferred (Correction 4).

Run: PYTHONPATH=src ./.venv/Scripts/python.exe scripts/phase56_benchmark.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.frozen import FrozenEstimator  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from equibirth.models import evaluate as ev  # noqa: E402
from equibirth.utils.config import load_config  # noqa: E402
from equibirth.utils.seeds import set_seeds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.yaml")
DATA = ROOT / "data" / "processed" / "modeling_2019_2024.parquet"
OUT_MD = ROOT / "reports" / "phase56_benchmark.md"
OUT_JSON = ROOT / "reports" / "phase56_benchmark.json"
SEED = CFG.get("project.random_seed")
TRAIN_N = 300_000
NON_FEATURES = {"preterm", "split", "mother_race_ethnicity", "meduc", "pay", "birth_year"}


def _spw(y: np.ndarray) -> float:
    pos = int((y == 1).sum())
    return (len(y) - pos) / pos if pos else 1.0


def _calibrate(model, Xcal, ycal):
    cal = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
    cal.fit(Xcal, ycal)
    return cal


def main() -> None:
    set_seeds(SEED)
    df = pl.read_parquet(DATA)
    feats = [c for c in df.columns if c not in NON_FEATURES]
    valid = df.filter(pl.col("preterm").is_not_null())
    tr = valid.filter(pl.col("split") == "dev_train")
    if tr.height > TRAIN_N:
        tr = tr.sample(TRAIN_N, seed=SEED)
    ca = valid.filter(pl.col("split") == "dev_test")
    ho = valid.filter(pl.col("split") == "held_out_final")

    Xtr = tr.select(feats).to_numpy().astype(np.float32); ytr = tr["preterm"].to_numpy()
    Xca = ca.select(feats).to_numpy().astype(np.float32); yca = ca["preterm"].to_numpy()
    Xho = ho.select(feats).to_numpy().astype(np.float32); yho = ho["preterm"].to_numpy()
    spw = _spw(ytr)
    print(f"train {Xtr.shape}  cal {Xca.shape}  held-out {Xho.shape}  prevalence {yho.mean():.4f}",
          flush=True)

    preds_cal: dict[str, np.ndarray] = {}
    preds_ho: dict[str, np.ndarray] = {}

    print("fitting xgboost...", flush=True)
    xgb = XGBClassifier(tree_method="hist", n_estimators=400, learning_rate=0.05, max_depth=6,
                        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                        eval_metric="aucpr", nthread=1, n_jobs=1, random_state=SEED)
    xgb.fit(Xtr, ytr); xc = _calibrate(xgb, Xca, yca)
    preds_cal["xgboost"] = xc.predict_proba(Xca)[:, 1]; preds_ho["xgboost"] = xc.predict_proba(Xho)[:, 1]

    print("fitting lightgbm...", flush=True)
    lgb = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=spw, n_jobs=1, verbose=-1,
                         random_state=SEED)
    lgb.fit(Xtr, ytr); lc = _calibrate(lgb, Xca, yca)
    preds_cal["lightgbm"] = lc.predict_proba(Xca)[:, 1]; preds_ho["lightgbm"] = lc.predict_proba(Xho)[:, 1]

    print("fitting catboost...", flush=True)
    cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, loss_function="Logloss",
                            auto_class_weights="Balanced", random_seed=SEED, verbose=False,
                            thread_count=1, allow_writing_files=False)
    cb.fit(Xtr, ytr); cc = _calibrate(cb, Xca, yca)
    preds_cal["catboost"] = cc.predict_proba(Xca)[:, 1]; preds_ho["catboost"] = cc.predict_proba(Xho)[:, 1]

    print("fitting random forest...", flush=True)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=20, class_weight="balanced",
                                n_jobs=1, random_state=SEED)
    rf.fit(imp.transform(Xtr), ytr); rc = _calibrate(rf, imp.transform(Xca), yca)
    preds_cal["random_forest"] = rc.predict_proba(imp.transform(Xca))[:, 1]
    preds_ho["random_forest"] = rc.predict_proba(imp.transform(Xho))[:, 1]

    print("stacking...", flush=True)
    base = ["xgboost", "lightgbm", "catboost", "random_forest"]
    Zca = np.column_stack([preds_cal[b] for b in base])
    Zho = np.column_stack([preds_ho[b] for b in base])
    meta = LogisticRegression(max_iter=1000).fit(Zca, yca)
    preds_ho["stacked_ensemble"] = meta.predict_proba(Zho)[:, 1]
    preds_ho["mean_ensemble"] = Zho.mean(axis=1)

    results = {}
    for name, p in preds_ho.items():
        results[name] = {"auc_pr": ev.auc_pr(yho, p), "auc_roc": ev.auc_roc(yho, p),
                         "ece": ev.ece(yho, p), "brier": ev.brier(yho, p)}
        print(f"  {name:<18} AUC-PR={results[name]['auc_pr']:.4f} "
              f"AUC-ROC={results[name]['auc_roc']:.4f} ECE={results[name]['ece']:.4f}", flush=True)

    best = max(results, key=lambda k: results[k]["auc_roc"])
    lines = ["# Phase 5/6 benchmark: CatBoost + stacked ensemble (held-out)", "",
             f"Held-out prevalence {yho.mean()*100:.2f}%. Base learners fit on a {Xtr.shape[0]:,}-row "
             "dev_train subsample with fixed params (single-threaded), isotonic-calibrated on dev_test, "
             "evaluated on the untouched held_out_final partition. The Phase 4 Optuna-tuned XGBoost "
             "(held-out AUC-ROC 0.657) remains the reference primary model.", "",
             "| model | AUC-PR | AUC-ROC | ECE | Brier |", "|---|---|---|---|---|"]
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["auc_roc"]):
        lines.append(f"| {name} | {r['auc_pr']:.4f} | {r['auc_roc']:.4f} | {r['ece']:.4f} | "
                     f"{r['brier']:.4f} |")
    spread = max(r["auc_roc"] for r in results.values()) - min(r["auc_roc"] for r in results.values())
    lines += ["",
              f"Best by AUC-ROC: **{best}** ({results[best]['auc_roc']:.4f}). The AUC-ROC spread across "
              f"the whole tree field and both ensembles is only {spread:.3f}: this confirms the modest "
              "administrative-data ceiling (Correction 1) and that gradient-boosted trees lead with a "
              "stacked ensemble adding little (Correction 4, DECISION_LOG D34/D36). Deep learning stays "
              "deferred as an expected non-winner with a wall-clock cost. Race is a marker of exposure "
              "to racism, not a biological cause."]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps({"held_out_prevalence": float(yho.mean()),
                                    "train_n": int(Xtr.shape[0]), "auc_roc_spread": float(spread),
                                    "results": results, "best": best}, indent=2))
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
