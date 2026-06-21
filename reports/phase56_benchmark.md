# Phase 5/6 benchmark: CatBoost + stacked ensemble (held-out)

Held-out prevalence 8.92%. Base learners fit on a 300,000-row dev_train subsample with fixed params (single-threaded), isotonic-calibrated on dev_test, evaluated on the untouched held_out_final partition. The Phase 4 Optuna-tuned XGBoost (held-out AUC-ROC 0.657) remains the reference primary model.

| model | AUC-PR | AUC-ROC | ECE | Brier |
|---|---|---|---|---|
| catboost | 0.1783 | 0.6547 | 0.0008 | 0.0781 |
| stacked_ensemble | 0.1831 | 0.6541 | 0.0083 | 0.0784 |
| mean_ensemble | 0.1830 | 0.6540 | 0.0014 | 0.0782 |
| xgboost | 0.1762 | 0.6513 | 0.0009 | 0.0783 |
| random_forest | 0.1734 | 0.6483 | 0.0006 | 0.0784 |
| lightgbm | 0.1746 | 0.6467 | 0.0010 | 0.0784 |

Best by AUC-ROC: **catboost** (0.6547). The AUC-ROC spread across the whole tree field and both ensembles is only 0.008: this confirms the modest administrative-data ceiling (Correction 1) and that gradient-boosted trees lead with a stacked ensemble adding little (Correction 4, DECISION_LOG D34/D36). Deep learning stays deferred as an expected non-winner with a wall-clock cost. Race is a marker of exposure to racism, not a biological cause.
