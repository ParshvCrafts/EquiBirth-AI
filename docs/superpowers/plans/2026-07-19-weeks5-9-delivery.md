# Weeks 5-9 End-to-End Delivery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver weeks 5-9 of EquiBirth AI to publication grade: deep-learning benchmark + final model selection, fairness mitigation, SHAP + gap decomposition, out-of-time robustness + race-stratified models, and transparency artifacts (Model Card, Datasheet, Streamlit demo, external context), all computed live on the canonical full-data track.

**Architecture:** Each week = one run script (computes live, serializes tracked JSON+MD into `reports/`) + one nbformat notebook generator + one executed notebook, identical to the weeks 1-4 pattern. New reusable logic goes into small TDD-tested `src/equibirth/` modules first. Notebooks read the serialized JSON, never retrain.

**Tech Stack:** Python 3.9, polars, numpy, sklearn, lightgbm, xgboost, optuna, pytorch-tabnet, rtdl+torch, shap, fairlearn, streamlit, nbformat/nbconvert, pytest.

**Spec:** `docs/superpowers/specs/2026-07-19-weeks5-9-delivery-design.md` (read it first; its Section 2 rules are binding).

---

## Verified baseline facts (do not re-derive; validated 2026-07-19)

- Canonical parquet: `data/processed/modeling_full_2018_2024.parquet`, 3,000,000 rows, 108 cols.
  Splits: dev_train 1,050,000 / dev_val 225,000 / dev_test 225,000 / held_out_final 1,500,000.
  Prevalence ~8.57% in every split. `birth_year` int col covers 2018-2024 (each ~420-442K rows).
- Non-feature cols: `{"preterm", "split", "mother_race_ethnicity", "pay", "birth_year"}` (see
  `scripts/week4_boosting_fairness.py:46`). Feature count after exclusion: 103.
- Week-4 champion: LightGBM, held-out AUC-PR 0.1736, AUC-ROC 0.6568, threshold 0.0784 (target
  sensitivity 0.60), tuned params in `reports/week4_boosting_fairness.json["params"]["lightgbm"]`.
- Fairness reference group: `config.yaml fairness.reference_group` (NH White). Suppression floor:
  `evaluation.cell_suppression_floor`. Seed: `project.random_seed` (42).
- Test baseline: `122 passed, 4 skipped` via `rtk proxy .venv/bin/python -m pytest -p no:warnings`.
- Machine: ~18GB RAM. Heavy scripts run FOREGROUND with `POLARS_MAX_THREADS=4`, float32,
  `del`+`gc.collect()`. Deep nets: CPU torch (no MPS assumptions), small configs, capped epochs.
- Existing helpers to REUSE (do not reinvent): `equibirth.models.boosting`
  (`tune/fit_calibrated/fit_predict/scale_pos_weight`), `equibirth.models.evaluate`
  (`auc_roc/auc_pr/brier/ece/calibration_curve/sensitivity_specificity/bootstrap_ci/stratified_report`),
  `equibirth.fairness.metrics` (`fairness_table`, `FairnessRow`, `benjamini_hochberg`),
  `equibirth.fairness.mitigation` (thresholds + reweighting), `equibirth.fairness.decomposition`
  (`decompose_gap`, g-computation), `equibirth.explain.shap_analysis`
  (`shap_values_for/mean_abs_importance/top_features_by_group`), `equibirth.features.splits`
  (`stratified_subsample`), `equibirth.utils.config.load_config`, `equibirth.utils.seeds.set_seeds`.
- Notebook house style: copy the SETUP cell pattern from `scripts/week3_build_notebook.py` (PALETTE,
  rcParams, `style()`, self-contained slim `mdf` load + `mdf.sample(5, seed=RNG)` early). Footer
  constant `AUTHOR` exactly as in week3 generator. NO EM DASHES anywhere (source or output). Anchors +
  contents() TOC. Every chart's exact values printed in code. Kernel metadata exactly:
  `{"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}`.
- Run commands: generator `PYTHONPATH=src ./.venv/bin/python scripts/<gen>.py`, then
  `./.venv/bin/jupyter nbconvert --execute --to notebook --inplace notebooks/<slug>.ipynb`
  (add `--ExecutePreprocessor.timeout=1800` for heavy notebooks). Heavy run scripts:
  `POLARS_MAX_THREADS=4 PYTHONPATH=src ./.venv/bin/python scripts/<run>.py` FOREGROUND.
- Notebook integrity gate after each execution (0 errors, 0 em dashes):

```bash
.venv/bin/python - <<'EOF'
import json, sys
nb = json.load(open(sys.argv[1]))
errs = sum(1 for c in nb['cells'] if c['cell_type']=='code'
           for o in c.get('outputs',[]) if o.get('output_type')=='error')
def txt(c):
    s = ''.join(c.get('source',[]))
    for o in c.get('outputs',[]) or []:
        v = o.get('text',''); s += ''.join(v) if isinstance(v,list) else str(v)
        for d in (o.get('data') or {}).values():
            s += ''.join(d) if isinstance(d,list) else str(d) if isinstance(d,str) else ''
    return s
em = sum(txt(c).count('—') for c in nb['cells'])
print(f"errors={errs} emdashes={em}"); sys.exit(1 if errs or em else 0)
EOF
notebooks/<slug>.ipynb
```

- Voice: first person Parshv, curious-scientist storytelling, associational language only, race as a
  social construct / marker of exposure to racism, "not a clinical tool" prominent, later weeks read
  as PLANNED from earlier weeks. Cite real sources with working links.
- Git: commits authored as Parshv Patel (already the repo default), no Claude attribution, no
  Co-Authored-By. Never `git add` CLAUDE.md/RTK.md/.claude/plan.md/vision.md/initial_plan.md/data.

---

### Task 0: Branch cut + STALE banners on sample-era artifacts

**Files:**
- Modify: `notebooks/00_overview.ipynb` ... `notebooks/10_findings.ipynb` (11 notebooks, first cell insert)
- Modify: `scripts/phase1_national_eda.py`, `phase1_sample_eda.py`, `phase2_build_dataset.py`,
  `phase2_ceiling_check.py`, `phase3_baselines.py`, `phase4_boosting_fairness.py`,
  `phase56_benchmark.py`, `phase7_responsible_ai.py`, `phase8_exploration.py`,
  `acquire_spread_samples.py`, `build_notebooks.py`, `build_dashboard_data.py` (docstring banner)
- Create: `scripts/mark_stale.py` (idempotent banner tool, tracked so the operation is reproducible)

- [ ] **Step 1: Create the branch**

```bash
cd /Users/parshvmp/Personal/EquiBirth-AI
git checkout -b weeks-5plus-modeling-fairness-delivery phase-0-1-bootstrap-ingest
```

- [ ] **Step 2: Write `scripts/mark_stale.py`**

```python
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
```

NOTE: the notebook filename filter must match exactly `00_overview.ipynb` through `10_findings.ipynb`
and must NOT touch `week*.ipynb`. Verify the glob result before writing (print matched names first if
unsure). The banner cell "source" may be a plain string (nbformat accepts both str and list).

- [ ] **Step 3: Run it and verify**

```bash
./.venv/bin/python scripts/mark_stale.py
./.venv/bin/python scripts/mark_stale.py   # idempotency: second run prints nothing
git diff --stat | tail -3                  # only 00-10 notebooks + phase scripts changed
.venv/bin/python -c "
import json
nb = json.load(open('notebooks/00_overview.ipynb'))
assert 'SUPERSEDED' in ''.join(nb['cells'][0]['source']); print('banner OK')"
```

- [ ] **Step 4: Run the suite (banners must not break imports)**

Run: `rtk proxy .venv/bin/python -m pytest -p no:warnings -q 2>&1 | tail -2`
Expected: `122 passed, 4 skipped`

- [ ] **Step 5: Commit**

```bash
git add scripts/mark_stale.py notebooks/0*.ipynb notebooks/10_findings.ipynb scripts/phase*.py \
  scripts/acquire_spread_samples.py scripts/build_notebooks.py scripts/build_dashboard_data.py
git commit -m "Mark the sample-era notebooks and phase scripts as superseded by the full-data track"
```

---

### Task 1: `src/equibirth/models/deep.py` (TDD)

Thin wrappers exposing the boosting-style contract for TabNet and FT-Transformer. Honest, small,
CPU-friendly, deterministic.

**Files:**
- Create: `src/equibirth/models/deep.py`
- Test: `tests/test_models_deep.py`

- [ ] **Step 1: Write the failing test**

```python
"""Deep tabular wrappers: same fit/predict contract as boosting, deterministic, probs in [0,1]."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from equibirth.models import deep


def _toy(n=600, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    logit = 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    idx = np.arange(n)
    return X, y, idx < 300, (idx >= 300) & (idx < 450), idx >= 450


@pytest.mark.parametrize("name", ["tabnet", "ft_transformer"])
def test_fit_predict_returns_valid_probs(name):
    X, y, tr, val, ho = _toy()
    p = deep.fit_predict(name, X, y, tr, val, ho, max_epochs=3, seed=42)
    assert p.shape == (int(ho.sum()),)
    assert np.all((p >= 0) & (p <= 1))
    assert len(np.unique(np.round(p, 6))) > 1  # not degenerate/constant


def test_deterministic_across_runs():
    X, y, tr, val, ho = _toy()
    p1 = deep.fit_predict("tabnet", X, y, tr, val, ho, max_epochs=3, seed=42)
    p2 = deep.fit_predict("tabnet", X, y, tr, val, ho, max_epochs=3, seed=42)
    np.testing.assert_allclose(p1, p2, atol=1e-6)


def test_unknown_name_raises():
    X, y, tr, val, ho = _toy(n=100)
    with pytest.raises(ValueError):
        deep.fit_predict("mlp9000", X, y, tr, val, ho)
```

- [ ] **Step 2: Run to verify it fails**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_models_deep.py -q 2>&1 | tail -2`
Expected: FAIL / errors with `cannot import name 'deep'`.

- [ ] **Step 3: Implement `src/equibirth/models/deep.py`**

```python
"""Deep tabular benchmarks: TabNet and FT-Transformer behind the boosting-style contract (D41).

These exist as HONEST BENCHMARKS expected to lose to the gradient-boosted trees on this
weak-signal administrative data (max |corr| with the target ~0.13, prevalence ~8.6%; Grinsztajn
et al., NeurIPS 2022). No custom architecture (DECISION_LOG D41): proven libraries, small honest
configs, deterministic seeds, CPU-safe. The interpretability side-product (TabNet feature masks)
is the real deliverable of the deep-learning week, not a leaderboard win.

Contract mirrors ``equibirth.models.boosting.fit_predict``:
``fit_predict(name, X, y, tr, val, ho, ...) -> held-out probabilities``. Predictions are
isotonic-recalibrated on ``val`` (same calibration-first discipline as every other model here).

NaN policy: unlike the boosters, neural nets cannot ingest NaN; features are median-imputed
(fit on train only) and standardized. That is disclosed wherever these models are reported.
"""

from __future__ import annotations

import numpy as np

VALID = ("tabnet", "ft_transformer")


def _set_torch_determinism(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _prep(X: np.ndarray, y: np.ndarray, tr: np.ndarray):
    """Median-impute (train-fit) + standardize (train-fit). Returns transformed X (float32)."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    imp = SimpleImputer(strategy="median").fit(X[tr])
    sc = StandardScaler().fit(imp.transform(X[tr]))
    return sc.transform(imp.transform(X)).astype(np.float32)


def _fit_tabnet(Xp, y, tr, val, *, max_epochs: int, seed: int, verbose: int = 0):
    from pytorch_tabnet.tab_model import TabNetClassifier

    clf = TabNetClassifier(
        n_d=16, n_a=16, n_steps=3, gamma=1.5, seed=seed, verbose=verbose,
        optimizer_params={"lr": 2e-2}, device_name="cpu",
    )
    clf.fit(
        Xp[tr], y[tr], eval_set=[(Xp[val], y[val])], eval_metric=["auc"],
        max_epochs=max_epochs, patience=max(3, max_epochs // 4),
        batch_size=4096, virtual_batch_size=512, num_workers=0, drop_last=False,
        weights=1,  # inverse-frequency class weighting for the ~9% imbalance
    )
    return clf


class _FTWrapper:
    """Minimal rtdl FT-Transformer binary classifier with an sklearn-ish predict_proba."""

    def __init__(self, n_features: int, seed: int):
        import rtdl
        import torch

        _set_torch_determinism(seed)
        self.torch = torch
        self.model = rtdl.FTTransformer.make_default(
            n_num_features=n_features, cat_cardinalities=None, d_out=1,
        )
        self.device = torch.device("cpu")
        self.model.to(self.device)

    def fit(self, X, y, X_val, y_val, *, max_epochs: int, lr: float = 1e-3,
            batch_size: int = 1024, pos_weight: float = 1.0):
        torch = self.torch
        opt = self.model.make_default_optimizer()
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
        Xt = torch.tensor(X); yt = torch.tensor(y, dtype=torch.float32)
        n = len(Xt)
        best_val, best_state, patience_left = -np.inf, None, max(3, max_epochs // 4)
        for _ in range(max_epochs):
            self.model.train()
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad()
                out = self.model(Xt[idx], None).squeeze(-1)
                loss_fn(out, yt[idx]).backward()
                opt.step()
            val_auc = self._val_auc(X_val, y_val)
            if val_auc > best_val:
                best_val, patience_left = val_auc, max(3, max_epochs // 4)
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def _val_auc(self, X_val, y_val) -> float:
        from sklearn.metrics import roc_auc_score

        p = self.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, p)) if len(np.unique(y_val)) > 1 else 0.0

    def predict_proba(self, X) -> np.ndarray:
        torch = self.torch
        self.model.eval()
        outs = []
        with torch.no_grad():
            Xt = torch.tensor(np.asarray(X, dtype=np.float32))
            for i in range(0, len(Xt), 8192):
                logits = self.model(Xt[i:i + 8192], None).squeeze(-1)
                outs.append(torch.sigmoid(logits).numpy())
        p1 = np.concatenate(outs)
        return np.column_stack([1 - p1, p1])


def fit_predict(name: str, X: np.ndarray, y: np.ndarray, tr: np.ndarray, val: np.ndarray,
                ho: np.ndarray, *, max_epochs: int = 20, seed: int = 42,
                calibrate: bool = True) -> np.ndarray:
    """Fit a deep tabular model on ``tr`` (early-stop on ``val``), isotonic-recalibrate on
    ``val``, and return held-out probabilities on ``ho``."""
    name = name.lower()
    if name not in VALID:
        raise ValueError(f"Unknown deep model {name!r}; expected one of {VALID}.")
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    tr = np.asarray(tr); val = np.asarray(val); ho = np.asarray(ho)
    _set_torch_determinism(seed)
    np.random.seed(seed)

    Xp = _prep(X, y, tr)
    if name == "tabnet":
        est = _fit_tabnet(Xp, y, tr, val, max_epochs=max_epochs, seed=seed)
        raw_val = est.predict_proba(Xp[val])[:, 1]
        raw_ho = est.predict_proba(Xp[ho])[:, 1]
    else:
        pos = max(int(y[tr].sum()), 1)
        spw = float((len(y[tr]) - pos) / pos)
        est = _FTWrapper(Xp.shape[1], seed).fit(
            Xp[tr], y[tr], Xp[val], y[val], max_epochs=max_epochs, pos_weight=spw)
        raw_val = est.predict_proba(Xp[val])[:, 1]
        raw_ho = est.predict_proba(Xp[ho])[:, 1]

    if not calibrate or len(np.unique(y[val])) < 2:
        return raw_ho
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_val, y[val])
    return np.asarray(iso.predict(raw_ho))


def tabnet_feature_masks(est, Xp: np.ndarray, feature_names: list) -> list:
    """Global TabNet importance from its built-in explain masks (associational, leakage-check
    before reporting). Returns [(feature, weight)] descending."""
    imp = np.asarray(est.feature_importances_, dtype=float)
    order = np.argsort(imp)[::-1]
    return [(feature_names[i], float(imp[i])) for i in order]
```

IMPLEMENTATION NOTES:
- rtdl 0.14.0.dev5: `FTTransformer.make_default` requires `n_num_features`, `cat_cardinalities`,
  `d_out`; the forward signature is `model(x_num, x_cat)`. If `make_default` demands extra kwargs on
  this version, use `rtdl.FTTransformer.make_baseline(n_num_features=..., cat_cardinalities=None,
  d_token=64, n_blocks=2, attention_dropout=0.1, ffn_d_hidden=128, ffn_dropout=0.1,
  residual_dropout=0.0, d_out=1)` instead; keep it small either way.
- pytorch-tabnet 4.1.0: `weights=1` enables automatic inverse-class-frequency sampling weights.
- If TabNet's internal RNG makes the exact-determinism test flaky even with `seed=`, relax the
  determinism test to `ft_transformer` only and document why in the test docstring; do NOT delete
  the test.
- Python 3.9: no `|` union syntax in annotations outside `from __future__ import annotations` files
  (the import is present; fine).

- [ ] **Step 4: Run tests until green**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_models_deep.py -p no:warnings -q 2>&1 | tail -2`
Expected: `4 passed` (or 3 passed if determinism narrowed, with docstring justification).

- [ ] **Step 5: Full suite + commit**

```bash
rtk proxy .venv/bin/python -m pytest -p no:warnings -q 2>&1 | tail -1   # 126+ passed, 4 skipped
git add src/equibirth/models/deep.py tests/test_models_deep.py
git commit -m "Add deterministic TabNet and FT-Transformer benchmark wrappers behind the boosting contract"
```

---

### Task 2: `src/equibirth/models/ensemble.py` (TDD)

**Files:**
- Create: `src/equibirth/models/ensemble.py`
- Test: `tests/test_models_ensemble.py`

- [ ] **Step 1: Write the failing test**

```python
"""Out-of-fold stacking: meta-learner recovers a dominant base model, stays calibrated."""
import numpy as np
import pytest

from equibirth.models import ensemble


def _preds(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    good = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.15, n), 0.001, 0.999)   # informative
    noise = np.clip(rng.random(n), 0.001, 0.999)                            # useless
    return y, {"good": good, "noise": noise}


def test_stack_weights_favor_informative_model():
    y, base = _preds()
    meta, p = ensemble.oof_stack(base, y, n_folds=5, seed=42)
    w = dict(zip(sorted(base), meta.coef_[0]))
    assert w["good"] > w["noise"]
    assert p.shape == (len(y),)
    assert np.all((p >= 0) & (p <= 1))


def test_stack_beats_or_matches_worst_base():
    from sklearn.metrics import roc_auc_score
    y, base = _preds()
    _, p = ensemble.oof_stack(base, y, n_folds=5, seed=42)
    assert roc_auc_score(y, p) > roc_auc_score(y, base["noise"])


def test_predict_stack_on_new_data():
    y, base = _preds()
    meta, _ = ensemble.oof_stack(base, y, n_folds=5, seed=42)
    y2, base2 = _preds(seed=2)
    p2 = ensemble.predict_stack(meta, base2)
    assert p2.shape == (len(y2),)
    assert np.all((p2 >= 0) & (p2 <= 1))


def test_requires_at_least_two_models():
    y, base = _preds()
    with pytest.raises(ValueError):
        ensemble.oof_stack({"only": base["good"]}, y)
```

- [ ] **Step 2: Run to verify it fails**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_models_ensemble.py -q 2>&1 | tail -2`
Expected: import error.

- [ ] **Step 3: Implement `src/equibirth/models/ensemble.py`**

```python
"""Out-of-fold stacked logistic meta-learner over base-model probabilities (roadmap item 2).

Stacking discipline: the meta-learner must never see a base prediction that was produced by a
model trained on the same row (that is meta-leakage). Here the BASE probabilities arriving are
already out-of-sample for the rows they score (each base model was fit on dev_train and scored
on dev_val/dev_test/held_out), so the remaining risk is the META fit itself; we still fit the
logistic stack with internal K-fold cross-fitting and report the cross-fitted probabilities.
Logit-transformed inputs (standard for probability stacking) keep the meta-model linear in
log-odds space. The stack is deliberately simple: with base models this correlated and signal
this weak, anything fancier overfits.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _design(base: dict) -> tuple[list, np.ndarray]:
    names = sorted(base)
    return names, np.column_stack([_logit(base[k]) for k in names])


def oof_stack(base: dict, y: np.ndarray, *, n_folds: int = 5, seed: int = 42):
    """Cross-fitted logistic stack.

    ``base``: {model_name: probs} on a COMMON row set (e.g. dev_val). Returns
    ``(meta_model, oof_probs)`` where ``oof_probs[i]`` comes from the fold whose training
    excluded row i, and ``meta_model`` is refit on all rows for downstream scoring.
    """
    if len(base) < 2:
        raise ValueError("stacking needs at least two base models")
    y = np.asarray(y).astype(int)
    names, Z = _design(base)
    oof = np.zeros(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr_idx, te_idx in skf.split(Z, y):
        m = LogisticRegression(max_iter=2000, random_state=seed).fit(Z[tr_idx], y[tr_idx])
        oof[te_idx] = m.predict_proba(Z[te_idx])[:, 1]
    meta = LogisticRegression(max_iter=2000, random_state=seed).fit(Z, y)
    meta.feature_names_ = names  # so weights are reportable by name
    return meta, oof


def predict_stack(meta, base: dict) -> np.ndarray:
    """Score the fitted stack on a new partition's base probabilities."""
    names, Z = _design(base)
    if getattr(meta, "feature_names_", names) != names:
        raise ValueError(f"base model set mismatch: expected {meta.feature_names_}, got {names}")
    return meta.predict_proba(Z)[:, 1]
```

- [ ] **Step 4: Run tests, then full suite**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_models_ensemble.py -p no:warnings -q 2>&1 | tail -2`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/equibirth/models/ensemble.py tests/test_models_ensemble.py
git commit -m "Add cross-fitted out-of-fold logistic stacking over base-model probabilities"
```

---

### Task 3: `src/equibirth/eval/robustness.py` (TDD)

**Files:**
- Create: `src/equibirth/eval/__init__.py` (empty docstring module)
- Create: `src/equibirth/eval/robustness.py`
- Test: `tests/test_eval_robustness.py`

- [ ] **Step 1: Write the failing test**

```python
"""Out-of-time split masks: disjoint, year-correct; drift table shape sane."""
import numpy as np
import pytest

from equibirth.eval import robustness


def test_out_of_time_masks_disjoint_and_correct():
    years = np.array([2018, 2019, 2020, 2021, 2022, 2023, 2024] * 10)
    m = robustness.out_of_time_masks(years)
    assert set(np.unique(years[m["train_precovid"]])) == {2018, 2019}
    assert set(np.unique(years[m["test_covid"]])) == {2020, 2021}
    assert set(np.unique(years[m["test_recent"]])) == {2022, 2023, 2024}
    stacked = m["train_precovid"].astype(int) + m["test_covid"].astype(int) + m["test_recent"].astype(int)
    assert stacked.max() == 1  # disjoint


def test_yearly_drift_table():
    rng = np.random.default_rng(0)
    years = np.repeat([2018, 2019, 2020], 200)
    y = (rng.random(600) < 0.1).astype(int)
    p = np.clip(0.1 + 0.4 * y + rng.normal(0, 0.2, 600), 0.001, 0.999)
    rows = robustness.yearly_drift(y, p, years)
    assert [r["year"] for r in rows] == [2018, 2019, 2020]
    for r in rows:
        assert set(r) == {"year", "n", "prevalence", "auc_roc", "auc_pr", "ece"}
        assert 0 <= r["prevalence"] <= 1


def test_yearly_drift_skips_degenerate_years():
    years = np.array([2018] * 50 + [2019] * 50)
    y = np.array([0] * 50 + [1] * 25 + [0] * 25)   # 2018 has no positives
    p = np.linspace(0.01, 0.99, 100)
    rows = robustness.yearly_drift(y, p, years)
    y18 = [r for r in rows if r["year"] == 2018][0]
    assert np.isnan(y18["auc_roc"])
```

- [ ] **Step 2: Run to verify it fails**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_eval_robustness.py -q 2>&1 | tail -2`
Expected: import error.

- [ ] **Step 3: Implement**

`src/equibirth/eval/__init__.py`:

```python
"""Robustness and temporal-validation helpers (weeks 8+)."""
```

`src/equibirth/eval/robustness.py`:

```python
"""Out-of-time validation and drift summaries (roadmap item 7).

A model trained on pre-COVID births faces 2020-2021 as a natural distribution shock (care
utilization changed; Week 1 documented per-race preterm-rate deltas). Splitting time this way
answers the deployment question a random split cannot: does performance and calibration survive
a regime change? Era boundaries are fixed by the pandemic timeline, not tuned.
"""

from __future__ import annotations

import numpy as np

PRECOVID_YEARS = (2018, 2019)
COVID_YEARS = (2020, 2021)
RECENT_YEARS = (2022, 2023, 2024)


def out_of_time_masks(years: np.ndarray) -> dict:
    """Boolean era masks keyed on birth year. Disjoint by construction."""
    years = np.asarray(years)
    return {
        "train_precovid": np.isin(years, PRECOVID_YEARS),
        "test_covid": np.isin(years, COVID_YEARS),
        "test_recent": np.isin(years, RECENT_YEARS),
    }


def yearly_drift(y: np.ndarray, p: np.ndarray, years: np.ndarray) -> list:
    """Per-year n, prevalence, AUC-ROC, AUC-PR, ECE. Degenerate years get NaN AUCs."""
    from equibirth.models import evaluate as ev

    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    years = np.asarray(years)
    rows = []
    for yr in sorted(np.unique(years).tolist()):
        m = years == yr
        yy, pp = y[m], p[m]
        degenerate = len(np.unique(yy)) < 2
        rows.append({
            "year": int(yr), "n": int(m.sum()), "prevalence": float(yy.mean()),
            "auc_roc": float("nan") if degenerate else ev.auc_roc(yy, pp),
            "auc_pr": float("nan") if degenerate else ev.auc_pr(yy, pp),
            "ece": ev.ece(yy, pp),
        })
    return rows
```

- [ ] **Step 4: Tests green, commit**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_eval_robustness.py -p no:warnings -q 2>&1 | tail -1
git add src/equibirth/eval/ tests/test_eval_robustness.py
git commit -m "Add out-of-time era masks and per-year drift summary helpers"
```

---

### Task 4: Fairlearn wrappers in `fairness/mitigation.py` (TDD)

**Files:**
- Modify: `src/equibirth/fairness/mitigation.py` (append two functions)
- Test: `tests/test_fairness_mitigation.py` (append tests; existing tests must keep passing)

- [ ] **Step 1: Append failing tests to `tests/test_fairness_mitigation.py`**

```python
# --- fairlearn-backed mitigations (weeks 6) ---
import pytest

fairlearn = pytest.importorskip("fairlearn")


def _biased_data(n=3000, seed=3):
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "A", "B")
    x1 = rng.normal(size=n) + (g == "B") * 0.8          # feature correlated with group
    x2 = rng.normal(size=n)
    logit = 1.2 * x1 + 0.5 * x2 - 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = np.column_stack([x1, x2]).astype(np.float32)
    return X, y, g


def test_expgrad_reduces_tpr_gap():
    from equibirth.fairness import mitigation as mt
    X, y, g = _biased_data()
    half = len(y) // 2
    fit, sc = slice(0, half), slice(half, None)
    base_pred, mit_pred = mt.expgrad_predictions(
        X[fit], y[fit], g[fit], X[sc], g[sc], seed=42)

    def tpr(pred, mask):
        m = mask & (y[sc] == 1)
        return pred[m].mean() if m.sum() else 0.0

    gA, gB = g[sc] == "A", g[sc] == "B"
    base_gap = abs(tpr(base_pred, gA) - tpr(base_pred, gB))
    mit_gap = abs(tpr(mit_pred, gA) - tpr(mit_pred, gB))
    assert mit_gap <= base_gap + 0.02   # no worse; typically clearly better


def test_threshold_optimizer_predictions_shape():
    from equibirth.fairness import mitigation as mt
    X, y, g = _biased_data()
    half = len(y) // 2
    fit, sc = slice(0, half), slice(half, None)
    p_fit = np.clip(0.2 + 0.5 * y[fit] + np.random.default_rng(0).normal(0, 0.1, half), 0.01, 0.99)
    p_sc = np.clip(0.2 + 0.5 * y[sc] + np.random.default_rng(1).normal(0, 0.1, len(y) - half), 0.01, 0.99)
    pred = mt.threshold_optimizer_predictions(y[fit], p_fit, g[fit], p_sc, g[sc], seed=42)
    assert pred.shape == (len(y) - half,)
    assert set(np.unique(pred)).issubset({0, 1})
```

(`np` is already imported at the top of the existing test file; confirm before running.)

- [ ] **Step 2: Run to verify new tests fail**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_fairness_mitigation.py -q 2>&1 | tail -2`
Expected: existing tests pass, 2 new FAIL with AttributeError.

- [ ] **Step 3: Append to `src/equibirth/fairness/mitigation.py`**

```python
def expgrad_predictions(X_fit: np.ndarray, y_fit: np.ndarray, g_fit: np.ndarray,
                        X_score: np.ndarray, g_score: np.ndarray, *,
                        constraint: str = "equalized_odds", seed: int = 42,
                        max_iter: int = 30):
    """In-processing mitigation via Fairlearn ExponentiatedGradient reductions.

    Fits a logistic base learner under a fairness constraint ("equalized_odds" or
    "true_positive_rate_parity" for equal opportunity). Returns ``(baseline_pred, mitigated_pred)``
    hard 0/1 predictions on the score partition, so callers can price the tradeoff. The reduction
    yields a randomized classifier; we report its realized decisions (seeded, reproducible).
    Logistic base learner keeps the reduction convex and fast; the point is the constraint's
    cost, not squeezing the last AUC point.
    """
    from fairlearn.reductions import (EqualizedOdds, ExponentiatedGradient,
                                      TruePositiveRateParity)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cons = {"equalized_odds": EqualizedOdds,
            "true_positive_rate_parity": TruePositiveRateParity}[constraint]()
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, random_state=seed))
    base.fit(X_fit, y_fit)
    baseline_pred = base.predict(X_score)

    mitigator = ExponentiatedGradient(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=2000, random_state=seed)),
        constraints=cons, max_iter=max_iter)
    np.random.seed(seed)  # ExponentiatedGradient randomizes over predictors via np.random
    mitigator.fit(X_fit, y_fit, sensitive_features=np.asarray(g_fit, dtype=object))
    mitigated_pred = np.asarray(mitigator.predict(X_score)).astype(int)
    return baseline_pred.astype(int), mitigated_pred


def threshold_optimizer_predictions(y_fit: np.ndarray, p_fit: np.ndarray, g_fit: np.ndarray,
                                    p_score: np.ndarray, g_score: np.ndarray, *,
                                    constraint: str = "true_positive_rate_parity",
                                    seed: int = 42) -> np.ndarray:
    """Post-processing mitigation via Fairlearn ThresholdOptimizer on precomputed scores.

    Learns group-specific thresholds on the fit partition and applies them to the score
    partition. This IS disparate treatment (different rules by group); it is reported as an
    analytical option and never exposed in any deployed artifact.
    """
    from fairlearn.postprocessing import ThresholdOptimizer
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _Precomputed(BaseEstimator, ClassifierMixin):
        """Identity estimator: 'features' are the precomputed probability column."""
        def fit(self, X, y):
            self.classes_ = np.array([0, 1]); return self
        def predict_proba(self, X):
            p = np.asarray(X).ravel()
            return np.column_stack([1 - p, p])

    opt = ThresholdOptimizer(estimator=_Precomputed().fit(p_fit.reshape(-1, 1), y_fit),
                             constraints=constraint, objective="balanced_accuracy_score",
                             prefit=True, predict_method="predict_proba")
    opt.fit(p_fit.reshape(-1, 1), y_fit, sensitive_features=np.asarray(g_fit, dtype=object))
    return np.asarray(opt.predict(p_score.reshape(-1, 1),
                                  sensitive_features=np.asarray(g_score, dtype=object),
                                  random_state=seed)).astype(int)
```

IMPLEMENTATION NOTE (fairlearn 0.13): `TruePositiveRateParity` lives in `fairlearn.reductions`;
`ThresholdOptimizer.predict` takes `random_state`. If the import name differs on 0.13, check
`python -c "import fairlearn.reductions as r; print([n for n in dir(r) if 'Parity' in n or 'Odds' in n])"`
and adapt; do not silently drop the equal-opportunity constraint option.

- [ ] **Step 4: Tests green, full suite, commit**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_fairness_mitigation.py -p no:warnings -q 2>&1 | tail -1
rtk proxy .venv/bin/python -m pytest -p no:warnings -q 2>&1 | tail -1
git add src/equibirth/fairness/mitigation.py tests/test_fairness_mitigation.py
git commit -m "Add Fairlearn ExponentiatedGradient and ThresholdOptimizer mitigation wrappers"
```

---

### Task 5: Week 5 run script (deep benchmark + stack + final selection)

**Files:**
- Create: `scripts/week5_deep_and_ensemble.py`
- Output: `reports/week5_models.json`, `reports/week5_models.md` (tracked)

- [ ] **Step 1: Write the script**

Shape it exactly like `scripts/week4_boosting_fairness.py` (data validation prologue, foreground,
prints progress). Core logic:

```python
"""Week 5: deep-learning benchmark (TabNet, FT-Transformer), stacking, final model selection.

The deep nets are HONEST BENCHMARKS expected to lose (DECISION_LOG D41): weak tabular signal
(max |corr| ~0.13), 8.57% prevalence, admin-data ceiling 0.62-0.70 AUC-ROC that the tuned
boosters already reach. What we buy with this week is evidence, not hope: the same partitions,
the same calibration discipline, one comparable table. The stacked logistic meta-learner then
asks whether COMBINING the models buys anything. The primary model is selected on dev_val and
reported once on the untouched held-out partition.

Deep nets train on a capped, disclosed stratified subsample of dev_train (DEEP_TRAIN_CAP), with
median imputation + standardization fit on train only (the boosters ingest NaN natively; nets
cannot; the notebook discloses this difference). Boosters reuse the Week-4 tuned params from
reports/week4_boosting_fairness.json (no retuning: same search, same folds, reproducible).

Run: POLARS_MAX_THREADS=4 PYTHONPATH=src ./.venv/bin/python scripts/week5_deep_and_ensemble.py
(FOREGROUND; roughly 1-3 hours on CPU)
"""
```

Steps inside `main()` (follow the week-4 file's structure; reuse its loading and validation code
verbatim where possible):

1. Load parquet; assert `len(df) == 3_000_000`, splits exactly the four expected with the counts in
   the plan header, prevalence between 0.084 and 0.088 in each split; assert no leakage columns
   present (import `equibirth.features.leakage` and check its barred set against `df.columns`).
   Fail loudly (raise SystemExit with a message) on any mismatch.
2. Feature matrix exactly as week 4 (same `NON_FEATURES`, float32). Masks tr/val/cal/ho.
   `TRAIN_CAP = 500_000` for boosters (same as week 4), `DEEP_TRAIN_CAP = 300_000` for the nets
   (stratified via `np.random.default_rng(SEED)` subsample of tr indices; record both caps in JSON
   as `train_note`).
3. Boosters: load week-4 params (`json.loads(Path("reports/week4_boosting_fairness.json").read_text())["params"]`),
   `boosting.fit_calibrated(name, X, y, tr, cal, params)`, score p_val/p_cal/p_ho for both boosters.
4. Deep nets: `deep.fit_predict("tabnet"|"ft_transformer", X, y, tr_deep, val, ho, max_epochs=15, seed=SEED)`.
   Also score dev_val and dev_test partitions (call `fit_predict` with `ho=<mask>` per partition OR
   refactor: fit once via the internal helpers and score all three; simplest correct approach is to
   extend `deep.fit_predict` call sites: call it three times is wasteful; instead add to the script a
   small local function that fits once and returns probs for all needed partitions using the same
   internal flow; keep `deep.py` unchanged). Capture TabNet feature masks via
   `deep.tabnet_feature_masks` (top 15 into JSON).
5. Stack: `ensemble.oof_stack({name: p_val for the 4 models}, y[val], n_folds=5, seed=SEED)`;
   report meta weights by name; `ensemble.predict_stack(meta, {name: p_cal})` then isotonic-recalibrate
   the stack on dev_test (`sklearn.isotonic.IsotonicRegression` on p_cal_stack vs y[cal]) and score
   held-out via `predict_stack` + the isotonic map.
6. One table over models {xgboost, lightgbm, tabnet, ft_transformer, stack}: dev_test AUC-PR
   (selection metric), held-out AUC-PR / AUC-ROC / ECE / Brier, bootstrap CIs on held-out AUC-PR via
   `ev.bootstrap_ci(ev.auc_pr, ...)` with n=1000 on a fixed 300K held-out subsample (same trick and
   disclosure as week 4's fairness block).
7. Selection: winner by dev_test AUC-PR (ties break toward the simpler model: booster > stack >
   nets). Write `selected_model`, rationale string, all metrics to `reports/week5_models.json`; human
   summary to `reports/week5_models.md` (mirror the week-4 md format; the "expected to lose"
   framing stated up front, then confirmed or falsified by the numbers, whichever the data says).
8. `train_note` in JSON: "boosters trained on 500K-capped dev_train, deep nets on 300K-capped
   dev_train (disclosed); all models scored on the identical untouched 1.5M held_out_final."

- [ ] **Step 2: Smoke-test on a small slice**

Before the full run, temporarily set caps to 20_000/10_000 and `max_epochs=2` via env override
(add `SMOKE = os.environ.get("EQUIBIRTH_SMOKE") == "1"` gating the caps), run
`EQUIBIRTH_SMOKE=1 POLARS_MAX_THREADS=4 PYTHONPATH=src .venv/bin/python scripts/week5_deep_and_ensemble.py`,
confirm it completes end-to-end and writes both outputs. The SMOKE flag stays in the script
(documented in the docstring) so reviewers can re-verify cheaply.

- [ ] **Step 3: Full run (FOREGROUND)**

Run: `POLARS_MAX_THREADS=4 PYTHONPATH=src ./.venv/bin/python scripts/week5_deep_and_ensemble.py`
Expected: completes; held-out numbers printed; boosters at or near week-4 levels (LightGBM AUC-PR
~0.17); nets plausibly at or below; JSON+MD written. Sanity: every AUC-PR in [0.08, 0.30],
AUC-ROC in [0.5, 0.75]; if outside, STOP and debug (do not commit surprising numbers unverified).

- [ ] **Step 4: Commit**

```bash
git add scripts/week5_deep_and_ensemble.py reports/week5_models.json reports/week5_models.md
git commit -m "Week 5 run: deep-learning benchmark, stacked ensemble, and final model selection on the full working set"
```

---

### Task 6: Week 5 notebook (generator + execute)

**Files:**
- Create: `scripts/week5_build_notebook.py`
- Output: `notebooks/week5_01_deep_learning_and_selection.ipynb`

- [ ] **Step 1: Write the generator**

Copy the skeleton of `scripts/week3_build_notebook.py` (SLUG `week5_01_deep_learning_and_selection`,
same AUTHOR footer, same SETUP conventions reading `reports/week5_models.json` into `M`, slim `mdf`
load + `mdf.sample(5, seed=RNG)`). Narrative arc (each anchor = section; rich what/how/why markdown
with real citations):

1. `setup` - read back verified results; cross-link to week4 (previous) and week1_00 (code reference).
2. `why-deep` - why we benchmark deep learning at all; D41 recap; Grinsztajn et al. NeurIPS 2022
   (https://arxiv.org/abs/2207.08815); Borisov et al. 2022 survey (https://arxiv.org/abs/2110.01889);
   state the pre-registered expectation: trees lead.
3. `contenders` - TabNet (Arik & Pfister 2019, https://arxiv.org/abs/1908.07442) and FT-Transformer
   (Gorishniy et al. 2021, https://arxiv.org/abs/2106.11959): one paragraph each on the mechanism
   (sequential attention masks; feature tokenization + transformer blocks); the imputation disclosure
   (nets cannot ingest NaN, boosters can).
4. `results` - the comparison table printed from `M` (exact values), a horizontal bar chart of
   held-out AUC-PR with CIs (values printed in code before plotting), calibration comparison (ECE
   column), and a verdict paragraph WRITTEN FROM the JSON values via f-strings (e.g. whether the
   expectation held, by how much).
5. `masks` - TabNet feature-mask top features vs the boosters' story; leakage-check sentence; the
   attention/mask caveat (importance is associational, masks are not causal attributions).
6. `stack` - what stacking is, the meta-leakage discipline (cross-fitting), the learned weights
   printed by name, and whether the stack moved anything.
7. `selection` - the final model selection rationale (selection on dev_val/dev_test, one honest
   read of held_out_final), what "primary model" means for the coming weeks.
8. `plan` - PLANNED framing for weeks 6-9 (mitigation, SHAP + decomposition, robustness,
   transparency + demo). Footer AUTHOR.

Every numeric claim in markdown must be an f-string computed from `M` in a code cell directly above
or below it, or phrased qualitatively. NO hardcoded metric numbers in markdown cells.

- [ ] **Step 2: Generate, execute, gate**

```bash
PYTHONPATH=src .venv/bin/python scripts/week5_build_notebook.py
./.venv/bin/jupyter nbconvert --execute --to notebook --inplace \
  --ExecutePreprocessor.timeout=900 notebooks/week5_01_deep_learning_and_selection.ipynb
# integrity gate from the plan header (errors=0 emdashes=0)
```

- [ ] **Step 3: Commit**

```bash
git add scripts/week5_build_notebook.py notebooks/week5_01_deep_learning_and_selection.ipynb
git commit -m "Week 5 notebook: the deep-learning benchmark, stacking, and final model selection story"
```

---

### Task 7: Week 6 run script (fairness mitigation)

**Files:**
- Create: `scripts/week6_mitigation.py`
- Output: `reports/week6_mitigation.json`, `reports/week6_mitigation.md`

- [ ] **Step 1: Write the script**

Docstring: three mitigations, each priced on the SAME table; nothing here "solves" fairness; the
disparate-treatment tension is reported, not decided. Structure:

1. Same load/validation prologue as week 5 (assert rows/splits/prevalence/leakage).
2. Refit the selected model (from `reports/week5_models.json["selected_model"]`; if it is a booster,
   `boosting.fit_calibrated` with the week-4 params; if the stack, rebuild per week 5 - but implement
   the booster path first and assert the selected model is a booster, failing with a clear message
   otherwise, since week 5's expectation is a booster win; handle the alternative only if it occurs).
3. Baseline: held-out probs p_ho, screening threshold from week 4 JSON (`threshold`), baseline hard
   preds. Fairness via `fm.fairness_table` on the same fixed 300K held-out subsample construction as
   week 4 (same seed => same rows).
4. Mitigation A (pre-processing, reweighting): `mitigation.reweight_sample_weights(y[tr], race[tr])`,
   refit the booster with `sample_weight` (LGBMClassifier/XGBClassifier `.fit(..., sample_weight=w)`;
   go through `boosting._make_estimator` + manual isotonic calibration on cal, mirroring
   `fit_calibrated` - add a `sample_weight` passthrough to `boosting.fit_calibrated` as a tiny
   backwards-compatible keyword (`sample_weight: np.ndarray | None = None`) with a one-line test
   added to `tests/test_models_boosting.py` asserting it accepts the kwarg).
5. Mitigation B (in-processing, reductions): `mitigation.expgrad_predictions` with
   constraint="true_positive_rate_parity", fit on a 150K stratified subsample of dev_train
   (ExponentiatedGradient is expensive; cap disclosed), scored on the 300K fairness subsample.
6. Mitigation C (post-processing): `mitigation.threshold_optimizer_predictions` fit on dev_val
   scores, applied to the held-out fairness subsample.
7. For EACH of {baseline, reweight, expgrad, threshopt}: equal-opportunity gap per group vs NH White
   (from `fm.fairness_table` where hard preds allow, else compute TPR gaps directly with
   `fm.true_positive_rate`), demographic parity diff, disparate impact, PLUS accuracy price
   (held-out AUC-PR/AUC-ROC where probabilistic; sensitivity/specificity at the operating point for
   all) and calibration price (ECE, where the mitigation yields probabilities; hard-decision
   mitigations get "n/a (decision-only)").
8. Serialize one `tradeoff` list of dicts (mitigation x group) + a `summary` dict per mitigation
   {auc_pr, auc_roc, ece, sensitivity, specificity, worst_group_eo_gap, mean_abs_eo_gap} to JSON+MD.

- [ ] **Step 2: Smoke, full run, sanity**

Same SMOKE-flag pattern as week 5. Full run FOREGROUND. Sanity: baseline numbers must match week-4
JSON within noise (AUC-PR within 0.01); every mitigation should reduce `mean_abs_eo_gap` OR the md
must say it failed to (honesty over expectation).

- [ ] **Step 3: Commit**

```bash
git add scripts/week6_mitigation.py reports/week6_mitigation.json reports/week6_mitigation.md \
  src/equibirth/models/boosting.py tests/test_models_boosting.py
git commit -m "Week 6 run: reweighting, reductions, and threshold-optimizer mitigations priced on one tradeoff table"
```

---

### Task 8: Week 6 notebook (generator + execute)

**Files:**
- Create: `scripts/week6_build_notebook.py`
- Output: `notebooks/week6_01_fairness_mitigation.ipynb`

- [ ] **Step 1: Write the generator** (same skeleton discipline as Task 6)

Sections: `setup` (read week6_mitigation.json; slim mdf; sample) / `problem` (recap week-4 audit
gaps: which groups the model under-serves; equal-opportunity as the primary lens, citing Hardt et
al. 2016 https://arxiv.org/abs/1610.02413) / `three-levers` (pre-, in-, post-processing taxonomy,
citing Barocas, Hardt & Narayanan, https://fairmlbook.org/; one honest paragraph per method
mechanism) / `tradeoffs` (THE table: all four rows' summary metrics printed exactly; grouped bar
chart of per-group EO gaps by mitigation, values printed first; a Pareto scatter of fairness gain
vs AUC-PR cost, values printed) / `treatment-vs-impact` (the ethics core: race-specific thresholds
are disparate treatment; legal tension (Ricci v. DeStefano as the canonical citation), why the
deployed demo will never expose them; what we would recommend instead: monitoring + structural
interventions upstream) / `plan` (weeks 7-9 PLANNED). Footer AUTHOR. No hardcoded numbers.

- [ ] **Step 2: Generate, execute, gate** (same commands as Task 6, slug `week6_01_fairness_mitigation`)

- [ ] **Step 3: Commit**

```bash
git add scripts/week6_build_notebook.py notebooks/week6_01_fairness_mitigation.ipynb
git commit -m "Week 6 notebook: pricing fairness mitigations and the disparate treatment tension"
```

---

### Task 9: Week 7 run script (SHAP + decomposition)

**Files:**
- Create: `scripts/week7_explain_decompose.py`
- Output: `reports/week7_explain.json`, `reports/week7_explain.md`

- [ ] **Step 1: Write the script**

1. Load/validate prologue. Refit the selected booster (week-4 params, `fit_calibrated`); ALSO keep
   the raw uncalibrated booster (`boosting._make_estimator(...).fit(...)`) because TreeSHAP explains
   the tree model, not the isotonic wrapper (document this in the docstring: SHAP on raw margins,
   metrics on calibrated probs).
2. Global SHAP: `shap_analysis.shap_values_for(raw_booster, X[shap_idx])` on a disclosed fixed 50K
   stratified held-out subsample (`splits.stratified_subsample` or seeded rng choice). Serialize
   top-25 `mean_abs_importance` pairs.
3. Race-stratified SHAP: `top_features_by_group(..., which=[the 7 major groups], top_n=10)` on the
   same subsample using `mother_race_ethnicity`. LEAKAGE CHECK: assert every reported feature is in
   the modeling matrix (definitionally pre-delivery, since week 2 built it that way) and add the
   check output to JSON (`leakage_check: "all reported features are pre-delivery matrix columns"`).
4. Dependence data for the top 4 global features: for each, serialize (feature value decile, mean
   SHAP) pairs so the notebook can draw dependence plots from JSON without re-running SHAP.
5. Decomposition: covariate matrix = modeling features MINUS all race/ethnicity one-hots and
   race-interaction columns (drop any column starting with `mother_race_ethnicity_` or
   `race_education_`); `is_focal` = NH Black, `is_ref` = NH White from `mother_race_ethnicity`.
   Run `decomposition.decompose_gap` on dev partitions (not held-out; this is inference, not model
   eval) THREE ways for the range the spec requires: (a) full covariate set, (b) SES-only covariates
   (education, payment, WIC columns), (c) medical-history-only covariates. Report explained share
   for each; the RANGE across (a)-(c) is the headline. Bootstrap the full-set explained share
   (200 resamples of rows, seeded) for a CI.
6. Serialize: global top-25, per-group top-10, dependence deciles, decomposition
   {raw_gap, adjusted_gap, explained_pct per variant, ci}, ns. MD summary with the mandatory
   caveat paragraph (SES covariates are products of structural racism; unexplained residual is a
   LOWER bound; association not mechanism).

- [ ] **Step 2: Smoke + full run + sanity**

Sanity: raw gap should be near the known NH Black (12.28%) minus NH White (7.54%) difference
(~4.7pp) on dev data; if not, STOP and debug the masks. SHAP top features should be recognizable
risk factors (rf_ppterm, medical_risk_count, mager brackets, previous cesarean); if a nonsense
column tops the list, investigate before committing.

- [ ] **Step 3: Commit**

```bash
git add scripts/week7_explain_decompose.py reports/week7_explain.json reports/week7_explain.md
git commit -m "Week 7 run: global and race-stratified SHAP plus the Black-White gap decomposition range"
```

---

### Task 10: Week 7 notebook (generator + execute)

**Files:**
- Create: `scripts/week7_build_notebook.py`
- Output: `notebooks/week7_01_explainability_and_decomposition.ipynb`

- [ ] **Step 1: Write the generator**

Sections: `setup` / `how-shap` (Shapley values in one honest paragraph; TreeSHAP, Lundberg & Lee
2017 https://arxiv.org/abs/1705.07874, Lundberg et al. 2020 Nature MI
https://www.nature.com/articles/s42256-019-0138-9; the raw-margin vs calibrated-prob disclosure) /
`global` (top-15 bar chart, values printed; narrative on what dominates and why that is medically
plausible, with citations for the top risk factors, e.g. prior preterm birth recurrence risk
https://pubmed.ncbi.nlm.nih.gov/17671254/) / `dependence` (2x2 dependence plots from the decile
JSON, values printed) / `by-race` (per-group top-10 table; differences called out as HYPOTHESES;
leakage-check sentence printed from JSON) / `decomposition` (the DAG stated in words + a simple
matplotlib DAG sketch; raw gap, adjusted gap, explained share as the RANGE across covariate sets
with the CI; the mandatory structural-racism caveat verbatim from the spec; g-computation described,
Fairlie method cited https://doi.org/10.1002/jae.1129 and the kitagawa-blinder-oaxaca lineage) /
`plan` (weeks 8-9 PLANNED). Footer AUTHOR.

- [ ] **Step 2: Generate, execute, gate** (slug `week7_01_explainability_and_decomposition`)

- [ ] **Step 3: Commit**

```bash
git add scripts/week7_build_notebook.py notebooks/week7_01_explainability_and_decomposition.ipynb
git commit -m "Week 7 notebook: what the model uses, and how much of the gap measured factors account for"
```

---

### Task 11: Week 8 run script (robustness + race-stratified models)

**Files:**
- Create: `scripts/week8_robustness.py`
- Output: `reports/week8_robustness.json`, `reports/week8_robustness.md`

- [ ] **Step 1: Write the script**

1. Load/validate prologue (include `birth_year` this time; it is excluded from features as before).
2. Out-of-time: `robustness.out_of_time_masks(birth_year)`. Train the selected booster (week-4
   params) on train_precovid INTERSECT (dev_train|dev_val) rows (cap 500K, disclosed), calibrate on
   a 2018-2019 slice of dev_test, then evaluate on (a) test_covid INTERSECT held_out_final and
   (b) test_recent INTERSECT held_out_final. Compare against the week-5 within-time numbers.
3. Drift: score the WEEK-5-selected model (trained on all years) on held_out_final and run
   `robustness.yearly_drift(y_ho, p_ho, birth_year_ho)`; serialize the 7 rows.
4. Race-stratified models: for each group with >= 10_000 dev_train rows (assert which qualify,
   expect all 7 major + possibly null), fit the booster (same params) on that group's dev_train
   slice (cap 200K), calibrate on the group's dev_test slice, evaluate on the group's held_out
   slice, and record top-10 gain importances (`booster.feature_importances_` on the raw model).
   Frame in JSON as `stratified_models` with an explicit `hypothesis_only: true` flag.
5. Sensitivity: (a) operating threshold +-25% around week-4's 0.0784, report sens/spec/EO-gap
   shifts on held-out; (b) train-cap sensitivity: refit at caps {250K, 500K, 1M} and report
   held-out AUC-PR per cap (shows the cap is past the data ceiling).
6. Serialize + MD (out-of-time table, drift table, per-group model table, sensitivity tables).

- [ ] **Step 2: Smoke + full run + sanity**

Sanity: out-of-time AUC should drop only modestly (literature and week-1 EDA suggest the feature-
outcome relationships are stable; a large drop means a bug); per-year drift ECE stays < 0.02;
per-group AUCs within [0.55, 0.72].

- [ ] **Step 3: Commit**

```bash
git add scripts/week8_robustness.py reports/week8_robustness.json reports/week8_robustness.md
git commit -m "Week 8 run: out-of-time validation, yearly drift, race-stratified models, and sensitivity checks"
```

---

### Task 12: Week 8 notebook (generator + execute)

**Files:**
- Create: `scripts/week8_build_notebook.py`
- Output: `notebooks/week8_01_robustness_and_stratified.ipynb`

- [ ] **Step 1: Write the generator**

Sections: `setup` / `why-time` (random splits flatter models; temporal shift is the deployment
reality; cite Finlayson et al. NEJM 2021 on dataset shift in clinical ML
https://www.nejm.org/doi/full/10.1056/NEJMc2104626) / `oot` (pre-COVID -> COVID and -> recent
tables + line chart of per-year AUC/prevalence from drift JSON, values printed; tie back to the
week-1 COVID findings) / `stratified` (per-group table: n, AUC-PR, AUC-ROC, ECE, top predictors;
differences framed as hypotheses with the leakage-check sentence; the small-group caution) /
`sensitivity` (threshold and train-cap tables; what stability here buys us) / `plan` (week 9
PLANNED: transparency, demo, external context). Footer AUTHOR.

- [ ] **Step 2: Generate, execute, gate** (slug `week8_01_robustness_and_stratified`)

- [ ] **Step 3: Commit**

```bash
git add scripts/week8_build_notebook.py notebooks/week8_01_robustness_and_stratified.ipynb
git commit -m "Week 8 notebook: does the model survive time, and does it behave per group"
```

---

### Task 13: Week 9 run script + Model Card + Datasheet + external context

**Files:**
- Create: `scripts/week9_transparency.py`
- Modify (overwrite): `reports/model_card.md`, `reports/datasheet.md`
- Create: `reports/week9_external_context.json`, `reports/week9_external_context.md`
- Create: `data/external/cdc_wonder_state_preterm_2018_2024.csv` ONLY if a programmatic aggregate
  pull succeeds AND the file is small (<1MB, aggregate-only); otherwise cite published figures.

- [ ] **Step 1: External context research (WebSearch/firecrawl, before writing the script)**

Gather with REAL citations: (a) CDC WONDER natality state-level preterm rates (or March of Dimes
report cards, which republish NCHS state rates: https://www.marchofdimes.org/peristats) for 2-3
recent years: national rate, highest/lowest states, NH Black vs NH White state-level gaps;
(b) NHANES: confirm it has no birth-outcome linkage (it is a health/nutrition survey) and use it
ONLY as directional context on maternal health disparities (e.g. hypertension prevalence by
race/ethnicity from published NHANES analyses), clearly labeled. Record every URL + access date.
If a clean machine-readable aggregate is fetchable (CDC WONDER exports), save to `data/external/`
(tracked; aggregate only, no microdata). Otherwise the JSON stores the cited published figures with
`source: "published aggregate"` per entry. Either path is spec-compliant; label which was taken.

- [ ] **Step 2: Write `scripts/week9_transparency.py`**

1. Read every weekly JSON (week3, week4, week5, week6, week7, week8) and the parquet audit facts.
2. Regenerate `reports/model_card.md` (Google Model Card structure, Mitchell et al. 2019
   https://arxiv.org/abs/1810.03993): model details (selected model + params), intended use
   (population-level equity diagnosis, education), OUT-OF-SCOPE use (clinical decisions, individual
   risk scoring, any prospective use; timing-conditional variables unavailable prospectively),
   metrics (held-out AUC-PR/AUC-ROC/ECE with CIs), stratified evaluation (per-race table from week-3
   stratified + week-8 per-group), fairness (week-4 audit + week-6 mitigation summary), limitations
   (leakage taxonomy, modest ceiling, no geography, social-construct framing), re-validation
   schedule (annual, on each new NCHS release; drift table as the trigger evidence). EVERY number
   pulled from the JSONs programmatically (the script f-strings them in), never typed by hand.
3. Regenerate `reports/datasheet.md` (Gebru et al. 2021 https://arxiv.org/abs/1803.09010):
   motivation, composition (24.9M singletons 2018-2024, 3M working sample, splits), collection
   (birth certificates, 2003 revision), preprocessing (week-1/2 pipeline), uses/distribution
   (public NCHS files, IRB-exempt, no geography post-2005), maintenance.
4. Write `reports/week9_external_context.json` + md from Step-1 research: the state-level table
   (or cited figures), the NHANES directional-context paragraphs, every source URL + access date,
   and an explicit `linkage: "none; aggregate context only"` field.
5. Optional multiclass appendix data: on dev partitions, derive the 4-class severity target from
   the ORIGINAL gestational-age column - NOTE: `oegest_comb` is NOT in the modeling parquet (it
   would be leakage); read it from `data/processed/natality_full_2018_2024.parquet` joined by row
   order is NOT possible; instead read gestation weeks from the interim per-year cleaned files the
   same way `week2_feature_leakage_audit.py` builds its frame, taking a 1M stratified sample; train
   ONE LightGBM multiclass (same params minus objective) with timing-conditional features excluded;
   report per-class AUC-ovr + confusion at a chosen operating rule; serialize into
   `reports/week9_external_context.json` under `multiclass_appendix` with `exploratory: true`.
   If reconstructing the gestation column proves >30 min of work, descope: write the appendix as a
   designed-but-not-run protocol in the notebook (clearly labeled), and log the descope in
   DECISION_LOG. Do not fake numbers.

- [ ] **Step 3: Run + verify + commit**

```bash
POLARS_MAX_THREADS=4 PYTHONPATH=src ./.venv/bin/python scripts/week9_transparency.py
# eyeball model_card.md + datasheet.md; every metric matches its source JSON
git add scripts/week9_transparency.py reports/model_card.md reports/datasheet.md \
  reports/week9_external_context.json reports/week9_external_context.md data/external/ 2>/dev/null
git commit -m "Week 9 run: full-data Model Card, Datasheet, and aggregate external context"
```

(`data/external/` only if created AND not gitignored; check `git check-ignore data/external/` first;
if ignored, keep the aggregates inline in the JSON instead.)

---

### Task 14: Streamlit demo hardening + weeks 5-9 bundle

**Files:**
- Create: `scripts/build_weeks5to9_dashboard_data.py`
- Modify: `src/equibirth/app/dashboard.py` (extend with a "model + fairness" page fed by the bundle)
- Test: `tests/test_dashboard.py` (append guardrail tests)

- [ ] **Step 1: Append failing guardrail tests to `tests/test_dashboard.py`**

```python
def test_bundle_contains_no_race_threshold_controls():
    """Hard guardrail: the app bundle must not carry race-specific thresholds."""
    import json
    from pathlib import Path
    p = Path("reports/weeks5to9_dashboard_data.json")
    if not p.exists():
        import pytest; pytest.skip("bundle not built yet")
    text = p.read_text().lower()
    assert "group_threshold" not in text and "race_threshold" not in text


def test_dashboard_source_has_disclaimer_and_no_race_whatif():
    from pathlib import Path
    src = Path("src/equibirth/app/dashboard.py").read_text()
    assert "not a clinical tool" in src.lower()
    # race must never be a modifiable what-if input:
    assert "st.selectbox" not in src or "race" not in src.lower().split("st.selectbox")[1][:200]
```

(Adapt the second assertion to the actual widget code written; the INVARIANT is: no widget lets a
user vary race to see a risk change. Enforce it however the final code makes checkable, e.g. a
module-level `WHATIF_FEATURES` allowlist that excludes race columns, asserted in the test.)

- [ ] **Step 2: Write `scripts/build_weeks5to9_dashboard_data.py`**

Reads week5-week9 JSONs, assembles `reports/weeks5to9_dashboard_data.json` with: model comparison
table, mitigation tradeoff summary, SHAP top-15, decomposition range, drift rows, model-card
one-liners. NO race-specific thresholds included (the guardrail). Run it; commit the JSON (tracked).

- [ ] **Step 3: Extend `src/equibirth/app/dashboard.py`**

Follow its existing section/chart/callout helpers. New page/sections: model benchmark (bar chart),
fairness tradeoffs (grouped bars), what-drives-risk (SHAP bars), the gap decomposition (range
visual), drift (line). A prominent `callout("warn", "Not a clinical tool", ...)` at top. A module
constant `WHATIF_FEATURES` if any interactive what-if exists; race columns excluded, asserted in
tests. Keep every number sourced from the bundle JSON.

- [ ] **Step 4: Verify: tests + app boots**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_dashboard.py -p no:warnings -q 2>&1 | tail -1
PYTHONPATH=src timeout 30 .venv/bin/python -m streamlit run src/equibirth/app/dashboard.py \
  --server.headless true --server.port 8599 & sleep 12 && curl -sf http://localhost:8599 >/dev/null \
  && echo "APP OK" && kill %1
```

Expected: tests pass; `APP OK`.

- [ ] **Step 5: Commit**

```bash
git add scripts/build_weeks5to9_dashboard_data.py reports/weeks5to9_dashboard_data.json \
  src/equibirth/app/dashboard.py tests/test_dashboard.py
git commit -m "Extend the Streamlit demo with the weeks 5-9 results behind hard guardrails"
```

---

### Task 15: Week 9 notebook (generator + execute)

**Files:**
- Create: `scripts/week9_build_notebook.py`
- Output: `notebooks/week9_01_transparency_and_deployment.ipynb`

- [ ] **Step 1: Write the generator**

Sections: `setup` / `why-transparency` (Model Cards, Mitchell et al. 2019; Datasheets, Gebru et al.
2021; why these artifacts exist and who they protect) / `model-card` (render the generated
model_card.md content inline via a code cell that reads and displays it, plus commentary on the
key entries) / `datasheet` (same pattern) / `external` (the state-level aggregate table + gap
figures from week9_external_context.json, values printed; the no-linkage statement; NHANES
directional context with its labeled sourcing) / `demo` (what the Streamlit app shows, the three
hard guardrails stated verbatim, how to run:
`PYTHONPATH=src streamlit run src/equibirth/app/dashboard.py`) / `multiclass` (the exploratory
appendix: results if run, or the designed protocol if descoped, honestly labeled either way) /
`closing` (the project arc in one page: what we found (modest ceiling, real disparities, priced
mitigations, bounded decomposition), what we did NOT claim, and the standing re-validation
schedule). Footer AUTHOR.

- [ ] **Step 2: Generate, execute, gate** (slug `week9_01_transparency_and_deployment`)

- [ ] **Step 3: Commit**

```bash
git add scripts/week9_build_notebook.py notebooks/week9_01_transparency_and_deployment.ipynb
git commit -m "Week 9 notebook: transparency artifacts, the guarded demo, and external context"
```

---

### Task 16: Reference notebook + FINDINGS + DECISION_LOG updates

**Files:**
- Modify: `scripts/week1_build_reference.py` (add sections for deep, ensemble, robustness,
  mitigation extensions; weeks 5-9 modules now Covered)
- Modify: `FINDINGS.md` (move completed roadmap items 1-10+12 into findings with live numbers as
  F20+; shrink "Planned work" to whatever remains, e.g. the multiclass protocol if descoped)
- Modify: `DECISION_LOG.md` (new decisions: final model selection, mitigation stance,
  external-context sourcing path, multiclass run-or-protocol, stale-banner disposition)

- [ ] **Step 1: Extend the reference generator**

Follow its existing `inspect.getsource` pattern for the new modules (`equibirth.models.deep`,
`equibirth.models.ensemble`, `equibirth.eval.robustness`, the new `mitigation` functions), each
with what/how/why markdown and the module->test map rows. Regenerate + execute + gate
`notebooks/week1_00_project_code_reference.ipynb`.

- [ ] **Step 2: Update FINDINGS.md and DECISION_LOG.md**

Every new finding number MUST be read from a `reports/*.json` (open the file, copy the exact
value, cite the JSON filename in the finding). Keep forward-looking phrasing OUT of findings;
keep the "Planned work" section only for genuinely remaining items.

- [ ] **Step 3: Commit**

```bash
git add scripts/week1_build_reference.py notebooks/week1_00_project_code_reference.ipynb \
  FINDINGS.md DECISION_LOG.md
git commit -m "Cover the weeks 5-9 modules in the code reference and log the new findings and decisions"
```

---

### Task 17: Final verification gate

- [ ] **Step 1: Full suite**

Run: `rtk proxy .venv/bin/python -m pytest -p no:warnings -q 2>&1 | tail -1`
Expected: all passing (>=134 passed given ~12 new tests), 4 skipped, 0 failed.

- [ ] **Step 2: All notebooks integrity**

Run the integrity gate over every `notebooks/week*.ipynb` (loop the checker from the plan header).
Expected: every file `errors=0 emdashes=0`.

- [ ] **Step 3: Repo hygiene**

```bash
git status --short                      # clean
git log --format='%an %s' phase-0-1-bootstrap-ingest..HEAD   # all Parshv Patel, no attribution
git log --format='%b' phase-0-1-bootstrap-ingest..HEAD | grep -ci "claude\|co-authored" # expect 0
```

- [ ] **Step 4: Cross-notebook consistency spot-check**

The selected model name, held-out AUC-PR, and threshold must be IDENTICAL wherever they appear
(week5 JSON, week6-9 notebooks, model card, dashboard bundle). Grep the JSONs and confirm.

- [ ] **Step 5: Final judge**

Dispatch a fresh-context reviewer against the spec's Definition of Done (all 7 items). Fix
anything blocking; re-run affected gates; commit fixes.

---

## Self-review notes (completed)

- Spec coverage: Section 5 infra -> Tasks 1-4; week 5 -> Tasks 5-6; week 6 -> 7-8; week 7 -> 9-10;
  week 8 -> 11-12; week 9 -> 13-15; cross-linking/FINDINGS -> 16; DoD gates -> 17; stale banners +
  branch -> 0. External-context graceful degradation encoded in Task 13. Compute strategy (caps,
  disclosure) encoded per task.
- Type consistency: `deep.fit_predict(name, X, y, tr, val, ho, *, max_epochs, seed, calibrate)`;
  `ensemble.oof_stack(base, y, *, n_folds, seed) -> (meta, oof)`; `ensemble.predict_stack(meta, base)`;
  `robustness.out_of_time_masks(years) -> dict`; `robustness.yearly_drift(y, p, years) -> list`;
  `mitigation.expgrad_predictions(...) -> (baseline_pred, mitigated_pred)`;
  `mitigation.threshold_optimizer_predictions(...) -> pred` - used consistently in Tasks 5-14.
- Known risk points called out inline: rtdl API variance (Task 1 note), fairlearn 0.13 constraint
  names (Task 4 note), TabNet determinism (Task 1 note), multiclass gestation-column
  reconstruction (Task 13 descope path), data/external gitignore check (Task 13).
