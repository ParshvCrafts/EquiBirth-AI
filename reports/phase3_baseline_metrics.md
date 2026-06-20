# Phase 3 baseline metrics (held-out, calibrated)

Held-out n=794,036, prevalence=0.0892. Bootstrap CIs: 800 stratified resamples. Primary metric AUC-PR.

| model | AUC-PR [95% CI] | AUC-ROC | Brier | ECE | MCE |
|---|---|---|---|---|---|
| logistic_regression | 0.167 [0.165, 0.169] | 0.633 | 0.0787 | 0.0012 | 0.2029 |
| decision_tree | 0.158 [0.156, 0.160] | 0.623 | 0.0788 | 0.0010 | 0.0721 |
| random_forest | 0.175 [0.173, 0.177] | 0.651 | 0.0783 | 0.0010 | 0.2119 |

## Race-stratified (logistic_regression, held-out)

| group | n | positives | rate | AUC-ROC | AUC-PR | ECE | status |
|---|---|---|---|---|---|---|---|
| Hispanic | 197,200 | 17202 | 0.087 | 0.598 | 0.144 | 0.0019 | ok |
| NH AIAN | 8,486 | 1006 | 0.119 | 0.616 | 0.203 | 0.0108 | ok |
| NH Asian | 41,627 | 3351 | 0.081 | 0.601 | 0.133 | 0.0010 | ok |
| NH Black | 122,333 | 15730 | 0.129 | 0.618 | 0.217 | 0.0028 | ok |
| NH Multiracial | 19,384 | 1770 | 0.091 | 0.623 | 0.172 | 0.0023 | ok |
| NH NHOPI | 2,835 | 297 | 0.105 | 0.600 | 0.176 | 0.0143 | wide_ci |
| NH White | 395,941 | 30836 | 0.078 | 0.628 | 0.147 | 0.0005 | ok |
