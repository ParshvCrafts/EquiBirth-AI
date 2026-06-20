# Phase 3 baseline metrics (held-out)

Held-out n=794,036, prevalence=0.0892. Bootstrap CIs: 2000 stratified resamples. Primary metric AUC-PR. Calibration trained on dev_test; raw vs calibrated ECE shown to quantify the recalibration effect. MCE uses a 30-row minimum bin. Quantile-bin ECE (equal mass per bin) is the stricter calibration summary.

| model | AUC-PR [95% CI] | AUC-ROC | Brier | ECE raw | ECE cal | ECE quantile | MCE |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.167 [0.165, 0.169] | 0.633 | 0.0787 | 0.3857 | 0.0010 | 0.0015 | 0.216 |
| decision_tree | 0.159 [0.157, 0.161] | 0.624 | 0.0788 | 0.3877 | 0.0008 | 0.0013 | 0.030 |
| random_forest | 0.175 [0.173, 0.177] | 0.651 | 0.0783 | 0.3804 | 0.0014 | 0.0013 | 0.090 |

Risk-spread diagnostic: 81% of random-forest predictions fall within +/-5pp of the 8.9% base rate, so low ECE reflects aggregate calibration, not individual risk stratification.


## Race-stratified (logistic_regression, held-out)

| group | n | positives | rate | AUC-ROC | AUC-PR | ECE | status |
|---|---|---|---|---|---|---|---|
| Hispanic | 197,200 | 17202 | 0.087 | 0.599 | 0.145 | 0.0015 | ok |
| NH AIAN | 8,486 | 1006 | 0.119 | 0.617 | 0.202 | 0.0090 | ok |
| NH Asian | 41,627 | 3351 | 0.081 | 0.601 | 0.133 | 0.0011 | ok |
| NH Black | 122,333 | 15730 | 0.129 | 0.618 | 0.216 | 0.0014 | ok |
| NH Multiracial | 19,384 | 1770 | 0.091 | 0.623 | 0.174 | 0.0017 | ok |
| NH NHOPI | 2,835 | 297 | 0.105 | 0.599 | 0.180 | 0.0131 | wide_ci |
| NH White | 395,941 | 30836 | 0.078 | 0.628 | 0.147 | 0.0009 | ok |
