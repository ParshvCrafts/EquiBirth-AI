# Phase 8 Exploration Findings

All numbers regenerated from data/processed/modeling_2019_2024.parquet. Associational.

## 1. Temporal / COVID-era trend

COVID-minus-precovid shift in singleton preterm rate (percentage points), by race:

- Hispanic: +0.10 pp
- NH AIAN: -0.41 pp
- NH Asian: +0.01 pp
- NH Black: +0.02 pp
- NH Multiracial: +0.19 pp
- NH NHOPI: +1.32 pp
- NH White: +0.06 pp

## 2. Intersectional equity (race x SES)

- College-educated (Bachelor+) NH Black preterm rate: 10.66% (n=50,593)
- HS-or-less NH White preterm rate: 9.30% (n=288,166)

Black-White gap (pp) within each education level:

- edu 1: +3.70 pp (Black n=4206, White n=14309)
- edu 2: +4.25 pp (Black n=32691, White n=52084)
- edu 3: +4.27 pp (Black n=122252, White n=221773)
- edu 4: +4.21 pp (Black n=69524, White n=175607)
- edu 5: +4.32 pp (Black n=23577, White n=93251)
- edu 6: +4.09 pp (Black n=32523, White n=266223)
- edu 7: +4.71 pp (Black n=14891, White n=123319)
- edu 8: +4.76 pp (Black n=3179, White n=36499)

## 3. Unsupervised structure

- PCA: top 5 PCs explain 55.7% of variance.
- KMeans chosen k=7 (silhouette {3: 0.18975156948250022, 4: 0.21871421448257022, 5: 0.2455050263242074, 6: 0.2431584827641056, 7: 0.25156962442102077}).
- Cluster preterm rates: c0=6.6% (n=25,844), c1=19.6% (n=1,612), c2=9.1% (n=22,115), c3=8.7% (n=7,804), c4=26.6% (n=1,902), c5=27.3% (n=685), c6=18.4% (n=38)

## 4. Ceiling probe (logistic, held-out AUC-ROC)

- race_only (7 feats): AUC-ROC 0.5514
- demographic (10 feats): AUC-ROC 0.5763
- demographic+SES (20 feats): AUC-ROC 0.5897
- full_clinical (29 feats): AUC-ROC 0.6341

Test prevalence 8.93%.
