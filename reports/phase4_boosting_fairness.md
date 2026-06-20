# Phase 4: boosting + fairness audit (held-out)

Best booster (selected on dev_test AUC-PR): **xgboost**. Held-out AUC-PR 0.182, AUC-ROC 0.657, ECE 0.0010.
Operating point: screening threshold 0.086 (target sensitivity 0.6); held-out sensitivity 0.610, specificity 0.608.

Fairness vs NH White (equal-opportunity = TPR gap; negative means the model misses more real preterm cases for that group):

| group | n | pos | demographic parity diff | equal-opp diff [95% CI] | disparate impact | perm p | BH p |
|---|---|---|---|---|---|---|---|
| Hispanic | 197,200 | 17202 | +0.083 | +0.039 [+0.029, +0.050] | 1.281 | 0.002 | 0.002* |
| NH AIAN | 8,486 | 1006 | +0.316 | +0.266 [+0.240, +0.298] | 2.066 | 0.002 | 0.002* |
| NH Asian | 41,627 | 3351 | +0.003 | -0.044 [-0.060, -0.027] | 1.009 | 0.002 | 0.002* |
| NH Black | 122,333 | 15730 | +0.553 | +0.420 [+0.412, +0.427] | 2.862 | 0.002 | 0.002* |
| NH Multiracial | 19,384 | 1770 | +0.114 | +0.088 [+0.060, +0.110] | 1.384 | 0.002 | 0.002* |
| NH NHOPI | 2,835 | 297 | +0.235 | +0.226 [+0.173, +0.277] | 1.792 | 0.002 | 0.002* |

* BH-adjusted p < 0.05. Equal opportunity is the primary fairness metric; calibration-by-group (Phase 3) shows risk scores are trustworthy across groups. Race is a marker of exposure to racism, not a biological cause.
