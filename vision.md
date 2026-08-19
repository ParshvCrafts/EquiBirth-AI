# PLAN.md — EquiBirth AI: Predicting Preterm Birth and Auditing Racial Equity in U.S. Maternal Health

## 0. How To Read This Document (Read This First, Claude Code)

This document is a **starting hypothesis, not a source of truth.** It was written by one model in one pass with no independent review and no contact with the actual dataset. Treat every number, feature name, modeling choice, and claim in here as a claim to be **independently verified against the real data and the live literature** before you rely on it.

Your prime directive: **ground everything in the actual dataset and current documentation.** Do not transcribe statistics, AUC values, feature importances, or conclusions from this plan into your notebooks or report. Every figure you present must be computed by code you ran on the real data, or cited from a source you actually fetched. If you find this plan is wrong (and in several places flagged below it likely is), correct it, document the correction, and update your own evolving plan files. A wrong number that traces back to "the plan said so" is the single worst failure mode for this project.

When you finish reading this, your first actions are:
1. Read this whole file.
2. Do your own web research and `WebFetch` the primary sources cited here to confirm they say what this plan claims.
3. Use your `superpowers` / spec-writing skills to write a `SPEC.md`.
4. Run **two full cycles** of independent spec-review-and-critic subagents (fresh context each) against `SPEC.md`, fixing every issue they raise.
5. Only then write the detailed, task-broken implementation plan and begin building.

---

## 1. Program Context: What AI4ALL Ignite Rewards

AI4ALL Ignite is a two-semester (roughly 20-week), no-cost national accelerator for U.S. undergraduates in computing/data majors. Semester 1 (about 13 weeks) is the **AI Technical Portfolio Project**, built in teams, with weekly technical workshops, industry panels, and peer "AI Project Leads" as mentors. The program's stated pillars are: a **human-centered perspective** (solutions grounded in real-world public good) and **Responsible AI** (fairness and bias, data privacy, AI safety/security, transparency). Past projects: Alzheimer's prediction, deepfake detection, accessible eye-tracking, air quality detection.

What this means for our design priorities, in order:
1. **Responsible AI is the spine, not a final checkbox.** Fairness, transparency, and harm-avoidance must shape feature selection, modeling, evaluation, and the demo from day one.
2. **Communication and data storytelling win.** Judges and panels reward a clear, honest, human-interpretable narrative over raw model accuracy. The final notebooks and poster are graded on whether a non-specialist understands the problem, the method, the findings, and the limits.
3. **Authenticity over flash.** A modest, well-calibrated, honestly-caveated model with a rigorous equity audit beats an over-claimed "95% accurate" model that leaked the target.

---

## 2. Problem Statement and Validated Statistics

**Topic:** Predict preterm birth (delivery before 37 completed weeks of gestation) from U.S. birth-record features, and rigorously audit whether such models, and the underlying outcomes, are equitable across race/ethnicity, income, and education. Quantify how much of the racial gap is associated with measured socioeconomic and healthcare-access factors versus how much remains unexplained (a signal consistent with structural racism).

All statistics below were verified via web search during planning (June 2026). **Claude Code must re-verify each one by fetching the primary source, and must recompute every dataset-derived figure from the actual data.** Use these as the narrative scaffold and citation list, not as values to paste.

**Preterm birth (the target phenomenon):**
- The U.S. preterm birth rate was **10.41% in 2023** (based on the obstetric estimate of gestation), essentially unchanged from 10.38% in 2022. Source: NVSR Vol. 74 No. 1, "Births: Final Data for 2023" (CDC/NCHS), https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-1.pdf and https://www.ncbi.nlm.nih.gov/books/NBK618136/
- March of Dimes reported **380,548 babies** born before 37 weeks in 2023 (the draft's "374,000" is close but not exact; use the sourced figure). https://www.marchofdimes.org/about/news/2023-march-dimes-report-card-shows-modest-improvement-us-preterm-birth-rate
- Racial breakdown (March of Dimes 2024 report card, on 2023 data): preterm rate roughly **14.7% for Black**, **12.4% for American Indian/Alaska Native and Pacific Islander**, **10.1% for Hispanic**, and about **7.6% for White** (NCHS 2022 White figure). https://www.axios.com/2024/11/21/march-of-dimes-pregnancy-maternal-health-infant-mortality
- A 2019 National Inpatient Sample analysis directly ties the two threads: Black birthing people had **twice the severe-maternal-morbidity rate (2.7% vs 1.3%)** and were **more likely to deliver preterm (14.7% vs 9.4%)** than White birthing people. https://www.sciencedirect.com/science/article/abs/pii/S0002937823020306

**Maternal mortality (the stakes; use precise terminology):**
- Distinguish **maternal mortality** (death while pregnant or within 42 days) from **pregnancy-related death** (within 1 year). They are different measures and the draft conflates them.
- 2023 NVSS maternal mortality: **Black 50.3 vs White 14.5** per 100,000 live births; Hispanic 12.4; Asian 10.7. Overall U.S. rate fell to **18.6 in 2023** (down from 22.3 in 2022; provisional 2024 ≈ 17.9). Source: NCHS Health E-Stat, "Maternal Mortality Rates in the United States, 2023," https://www.cdc.gov/nchs/data/hestat/maternal-mortality/2023/Estat-maternal-mortality.pdf
- KFF (pregnancy-related framing): Black people are **more than three times as likely** as White people to die from pregnancy-related causes (**49.4 vs 14.9** per 100,000), and this gap **persists across education and income levels** (college-educated Black women have higher rates than White women with less than a high-school diploma). https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/
- **More than 80% of pregnancy-related deaths are preventable** (KFF cites 87%). Same source.
- International context (Commonwealth Fund, "Insights into the U.S. Maternal Mortality Crisis: An International Comparison," June 2024): the U.S. is the worst among high-income peers; **Norway recorded zero** maternal deaths in the reference year, Switzerland ~1, Sweden ~3. https://www.commonwealthfund.org/publications/issue-briefs/2024/jun/insights-us-maternal-mortality-crisis-international-comparison (the draft's "22.3" is the 2022 U.S. figure; update to 18.6 for 2023 and note the trend).

**Severe maternal morbidity (SMM):**
- Racial/ethnic disparities are large and persistent. National (2012–2015) non-transfusion SMM: **Black 50.2 vs White 40.9 per 10,000** delivery hospitalizations; all-indicator SMM **231.1 vs 139.2 per 10,000**. https://pubmed.ncbi.nlm.nih.gov/30303912/
- NYC hospital study: adjusted **OR ≈ 2.02** for Black vs White SMM (the draft's "relative risk 2.03" is in the right neighborhood; cite the actual figure you use). https://pubmed.ncbi.nlm.nih.gov/27179441/
- Site-of-care matters: most Black deliveries concentrate in a subset of hospitals with higher SMM rates, implicating system/structural factors over individual ones. https://pubmed.ncbi.nlm.nih.gov/26283457/

**Research questions (the draft's list, refined; treat as initial and let the data expand or prune them):**
1. How well can preterm birth be predicted from maternal demographic, behavioral, medical, and healthcare-access features on birth records, and what is the realistic performance ceiling?
2. Which features are the strongest predictors, and do those predictors differ across racial/ethnic groups (race-stratified models)?
3. Do the models perform **equitably** across race, income, and education (equal opportunity, calibration, disparate impact)? Where do they fail, and for whom?
4. How much of the racial gap in preterm birth is **associated with** measured SES and access factors versus remaining **unexplained** after adjustment (decomposition)?
5. What policy-relevant, actionable levers does the analysis point to, stated with appropriate causal humility?

**A sixth question the literature suggests you add (verify, then decide):** Is individual-level prediction from administrative birth records even adequate for clinical use, or is the honest finding that these data support population-level equity diagnosis but not reliable individual risk scoring? (Multiple studies concluded administrative data is "inadequate to precisely predict individual risk"; see Section 8.)

---

## 3. Five Methodological Corrections The Draft Plan Probably Gets Wrong (Verify Independently, Then Fix)

These are the highest-value findings from planning research. Each is a place where the seductive, confident draft is likely wrong. Build an independent check for each into your spec and your code.

**Correction 1 — Realistic performance ceiling, not "clinically useful accuracy."**
Peer-reviewed models predicting preterm birth from administrative/birth-certificate data typically reach **AUC ≈ 0.62–0.70**; the best race-stratified models on richer survey data (PRAMS) reach **≈ 0.75–0.77**. A California study of 336,214 births explicitly concluded administrative data was "inadequate to precisely predict individual risk." Sources: review https://www.mdpi.com/2079-9292/10/5/586 ; race-stratified MARS https://link.springer.com/article/10.1186/s12884-024-06613-w (AUC 0.754–0.765); California study https://pubmed.ncbi.nlm.nih.gov/30236415/ ; CatBoost AUC 0.70 https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2024.1291196/full . **Set expectations up front. If your model reports AUC 0.95, assume leakage and hunt for it.** Frame "modest individual predictability + large, persistent structural disparity" as the project's honest thesis.

**Correction 2 — Target leakage / reverse causation in prenatal-care features (the single biggest trap).**
Number of prenatal visits is **mechanically capped by how long the pregnancy lasts**: a woman who delivers at 30 weeks physically cannot have as many visits as one who delivers at 40 weeks. So "fewer visits → preterm" is partly an artifact of the outcome, not a predictor of it. The Kotelchuck/APNCU index itself **uses gestational age at delivery as an input**, so it is contaminated by the target, and its relationship to preterm/LBW is famously **U-shaped** (high-risk pregnancies get *more* intensive care, so "adequate plus" also associates with worse outcomes via reverse causation). Sources: APNCU overview https://www.mchlibrary.org/databases/HSNRCPDFs/Overview_APCUIndex.pdf ; bias/U-shape https://www.sciencedirect.com/science/article/abs/pii/S0895435601004711 ; effect study https://pmc.ncbi.nlm.nih.gov/articles/PMC6616923/ .
**Action:** build an explicit **leakage audit** as a first-class pipeline component. Classify every candidate feature as (a) fixed before/at conception (age, race, education, prior history, pre-pregnancy BMI, pre-existing conditions), (b) determined during early pregnancy and plausibly causal, or (c) **post-hoc / outcome-entangled** (total visit count, APNCU, anything recorded at delivery). Train a primary model on the **legitimate pre-delivery feature set** and, separately, an "all-features" model only to *demonstrate and quantify the leakage* as a teaching point. Never present the leaky model's metrics as the real predictive performance.

**Correction 3 — Do not blindly apply SMOTE; protect calibration.**
A ~10% event rate is a **mild** imbalance, not a severe one. The landmark simulation+case study (van den Goorbergh et al., *JAMIA* 2022) shows random oversampling/undersampling/SMOTE **systematically destroy calibration** (severe overestimation of minority-class probability) **without improving AUC**, and that **shifting the decision threshold achieves the same sensitivity/specificity tradeoff** without the calibration damage. https://academic.oup.com/jamia/article/29/9/1525/6605096 (and arXiv https://arxiv.org/pdf/2202.09101 ). Since this project's entire fairness argument depends on **calibration-by-race** being trustworthy, SMOTE would actively sabotage the headline analysis.
**Action:** default to **class weights** (`class_weight='balanced'`, `scale_pos_weight`) and **post-hoc threshold/operating-point selection**, optimize for **AUC-PR, calibration (Brier, reliability curves), and equal-opportunity**, and **report uncalibrated probabilities or apply explicit recalibration** (Platt/isotonic on a held-out set). If you test SMOTE at all, treat it as an ablation and always recalibrate afterward, and show the calibration harm honestly.

**Correction 4 — Deep learning will probably not beat gradient-boosted trees; frame it as a benchmark, not a foregone "differentiator."**
Grinsztajn et al. (NeurIPS 2022) show **tree-based models (XGBoost/LightGBM) remain state-of-the-art on tabular data**, that the gap survives hyperparameter tuning, and that NNs struggle with uninformative features and irregular targets. https://arxiv.org/abs/2207.08815 . FT-Transformer (Gorishniy et al. 2021/2022, `rtdl`) and TabNet (Arik & Pfister) are legitimate to implement, and with ~1M rows the data is large enough to give DL a fair shot, but **assume GBTs win and report it honestly if they do.** The DL component's value is methodological rigor, attention-based interpretability, and an honest benchmark, not a guaranteed leaderboard victory. Optionally mention/try **TabPFN v2** (2025) as a cutting-edge tabular foundation model, clearly labeled experimental.

**Correction 5 — Public-use natality files have NO geographic identifiers (post-2005).**
The NBER/CDC **Natality public-use microdata files from 2005 onward contain no state, county, or MSA variables** (states restrict geographic detail). https://www.nber.org/research/data/vital-statistics-natality-birth-data . Therefore:
- Any "preterm by state" or choropleth analysis must use **CDC WONDER Natality aggregate queries** (https://wonder.cdc.gov/natality.html), not the row-level file.
- **County Health Rankings** (https://www.countyhealthrankings.org/) can only contextualize at the aggregate level; it **cannot be row-merged** into the microdata. Use it for policy framing and aggregate visualization only, exactly as the draft notes for the policy layer, but make sure no code attempts a row-level join.
- NBER also provides **ready CSV versions** of the natality files, so you may not need to parse fixed-width ASCII at all; prefer the documented CSV if integrity-checked, else parse fixed-width using the official layout in the User Guide.

Document each of these five as "DECISION LOG" entries when you confirm or overturn them.

---

## 4. Workflow and Process Requirements (Non-Negotiable; Restate These In Your Own Plan/Spec)

This section encodes the operating rules. Put an equivalent of this section verbatim into your generated `SPEC.md` and detailed plan so every subagent inherits it.

**4.1 The cycle, applied to every task, no matter how small.**
For each task run the full loop: **plan → analyze → read existing code/data → implement one small feature → self-review → write the failing test first, then make it pass → code review → critic → security/perf/architecture review → validate against real data → judge.** TDD is mandatory: write the test that catches the bug/encodes the requirement *before* the fix, prove it fails, then make it pass, then refactor with tests green. No "big bang" rewrites; cohesive incremental changes.

**4.2 Subagent-driven development with fresh context.**
Deploy specialized subagents, each with a fresh context window to avoid context rot and self-review bias. At minimum:
- **Product Manager** (guards the human-centered problem framing and AI4ALL alignment),
- **Architect / Tech Lead** (design patterns, module boundaries, anti-pattern avoidance),
- **Spec & Plan Reviewer** (challenges the plan itself, every phase),
- **Implementer / Builder**,
- **Code Reviewer**,
- **Critic** (red-teams findings, hunts for leakage, bias, and over-claiming),
- **Test Automator / TDD Specialist** (unit, integration, end-to-end; reports pass/fail diagnostics),
- **Data/Stats Validator** (recomputes headline numbers independently from raw data and confirms they match what the notebooks claim),
- **Security & Vulnerability Scanner** (secrets, injection, unsafe deserialization of pickles/parquet, PII handling),
- **Performance Engineer** (memory profiling on the big file, no N+1 patterns, chunking/Dask correctness),
- **Responsible-AI / Ethics Reviewer** (fairness method validity, harmful-use guardrails, race-as-social-construct framing),
- **Judge** (independent final evaluator: is this task done, correct, and merge-ready?).
Subagents communicate through written artifacts (specs, decision logs, test reports) rather than shared hidden state. Later-stage agents must **not** accept earlier outputs at face value; they independently re-derive and re-validate before proceeding.

**4.3 The plan must evolve with the evidence.**
Each phase begins with its own short "think/research/plan" doc and ends by updating the master plan based on what the data actually revealed. EDA may **add** research questions (an unexpected interaction worth exploring), **prune** them (a question the data cannot answer), or **flag** that more data is needed. Do not let the initial question list bias the analysis into ignoring new findings. Maintain a running `DECISION_LOG.md` and `FINDINGS.md`.

**4.4 Use everything available; do not reinvent.**
Use skills, plugins, MCP servers, `WebSearch`, and `WebFetch` aggressively. Prefer proven libraries and reference implementations over hand-rolled code (e.g., `imbalanced-learn`, `fairlearn`, `aequitas`, `shap`, `rtdl`/`pytorch-tabnet`, `optuna`). If you need a browser to reach a dataset or read documentation, use the Playwright/browser plugin: navigate to the source, download files, move them to the right folder, verify checksums/row counts, and proceed. **Everything is automated.** No step should require the human to fetch a file or paste a value.

**4.5 Full autonomy, honest reporting.**
Work end to end without stopping to ask for confirmation on routine decisions. Try multiple solutions, web-search for hints, validate with tests, and only report back when the whole cycle is complete and verified. Never report a feature as done if its tests are red or its numbers are unverified. If something is genuinely ambiguous, make the safest conservative assumption, label it as a `TODO`/assumption in the code and log, and continue.

**4.6 Python scripts first, notebooks last.**
Do all research, implementation, testing, validation, and interpretation in **modular Python scripts/packages** with a test suite. Only after the scripts are rock-solid and every number is reproducible do you **compile the final Jupyter notebooks**, broken into clean per-module deliverables with rich markdown: context, methodology, interpretation, visualizations, and data storytelling. The notebooks are a presentation layer over verified code, not the place where experimentation happens. This keeps the mess hidden and the final story clean, and avoids the failure mode where large notebooks become unreadable/unmaintainable for the agent.

**4.7 Writing style.**
In all prose (markdown cells, comments, report, model card, poster): **no em dashes.** Use commas, parentheses, colons, or semicolons instead. Write for an intelligent non-specialist. Prefer clarity over jargon. Every chart has a caption stating the takeaway, not just the axes.

**4.8 Reproducibility and engineering quality.**
Fixed random seeds everywhere; a single `config.yaml` (paths, seeds, sample sizes, model params) read via `pyyaml`; deterministic data splits saved to disk; environment pinned (`requirements.txt`/`environment.yml`, Python 3.11+); a `Makefile` or CLI entry points (`python -m equibirth.pipeline ...`); structured logging (not prints); typed function signatures; docstrings; small deep modules with simple interfaces; no duplicated logic. A reader should be able to clone the repo and reproduce every figure with one command. Cache expensive steps (parsed parquet, fitted models) with integrity checks.

**4.9 Ethics and harm guardrails (treat as hard requirements).**
- Frame **race as a social construct**, a marker of exposure to racism and structural barriers, not a biological cause. State this explicitly wherever race is used.
- The Streamlit app and any "risk calculator" are **educational/research demonstrations, NOT clinical decision tools.** Display a prominent disclaimer. Never imply the tool should be used to ration, deny, or prioritize care.
- Race-specific decision thresholds (a candidate post-processing mitigation) raise real legal/ethical tensions (disparate treatment vs disparate impact). **Discuss this tradeoff explicitly**; do not present any single mitigation as obviously correct.
- Do not present associational findings as causal. Use "associated with," "consistent with," and decomposition language carefully.
- Handle the data as de-identified public vital statistics (no IRB required), but still apply good data-handling hygiene and avoid re-identification framing.

---

## 5. Datasets (Confirm Access, Format, and Constraints Before Building)

**Dataset 1 (primary): CDC/NCHS Natality Public-Use Files, 2018–2023.**
- ~3.6M births/year; 2023 had 3,596,017 registered births. 250+ coded columns from birth certificates.
- Access (no credentials): NBER mirror https://www.nber.org/research/data/vital-statistics-natality-birth-data (CSV and fixed-width, by year) and CDC FTP (raw + User Guides), e.g. 2023 User Guide https://ftp.cdc.gov/pub/health_statistics/nchs/dataset_documentation/DVS/natality/UserGuide2023.pdf and 2022 https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/DVS/natality/UserGuide2022.pdf .
- **No geographic identifiers (post-2005).** De-identified; no IRB.
- Decide the year range empirically: the draft says 2018–2022; consider including **2023** (now final) for recency, but check variable-layout consistency across years before pooling (layouts shift; the User Guides document changes). Pool only after a column-harmonization step verified by tests.

**Dataset 2 (secondary, enrichment/validation): NHANES 2017–2020.**
- Nationally representative biomarkers (BP, HbA1c, BMI) by race/income. Free: CDC NHANES. Use for context, EDA, and external sanity-checks on disparity patterns. Respect complex survey weights if you compute population estimates (use `samplics`/`statsmodels` survey tools), and label clearly that NHANES is not row-linkable to natality.

**Dataset 3 (tertiary, policy/aggregate): County Health Rankings & Roadmaps (RWJF).**
- All ~3,143 counties, annual. Free: https://www.countyhealthrankings.org/ . **Aggregate/contextual use only** (no row merge; see Correction 5).

**Dataset 4 (aggregate stats for maps/validation): CDC WONDER Natality.**
- https://wonder.cdc.gov/natality.html for state-level and stratified aggregate rates (the only legitimate route to "by state" given Correction 5). Automate the query export if feasible; otherwise script the download and verify totals against published NVSR tables.

**Data engineering for ~18M rows.**
- Prefer **Parquet** as the working format. Use **Dask** or **Polars** or Pandas chunking for the parse/clean stage; profile memory (Performance Engineer subagent). Filter to **singleton births** for the main analysis (remove plurality as a confounder), and document how many records that removes. For model development, take a **stratified sample (500K–2M)** stratified by outcome and race; **hold out the remainder** for final validation. Save splits to disk for reproducibility. Treat the sampling itself as a documented data-engineering demonstration, and verify the sample's marginal distributions match the population.
- Build a **data dictionary** programmatically from the User Guide layout, and a **missing-value/"not stated"** map (birth-certificate "unknown" codes like 9/99/9999 must be converted to true NaN, not treated as numbers). This is a common, silent bug; write tests for it.

---

## 6. Feature Engineering (With Leakage Discipline)

Run EDA first; let it drive feature decisions. Candidate engineered features (validate each against the data and the leakage taxonomy in Correction 2):

- **Target (binary):** `preterm = gestational_age_obstetric_estimate < 37`. Expect ~10% positive. Confirm which gestational-age variable to use (obstetric estimate `OEGEST` vs LMP-based `COMBGEST`); NVSR uses the obstetric estimate, prefer it, and document the choice.
- **Target (multiclass, optional/secondary):** extreme (<28), very (28–31), moderate/late (32–36), term (37+). Enables richer policy analysis and multiclass AUC; only pursue once binary is solid.
- **Maternal age brackets:** <20, 20–24, 25–29, 30–34, 35–39, 40+ (relationship is U-shaped; do not model age as purely linear).
- **Education** (levels), **marital status**, **nativity**, **race/ethnicity** (use the bridged/standardized categories documented for the file year; mind that categories changed over years).
- **Pre-pregnancy / early-pregnancy medical history (LEGITIMATE predictors):** pre-pregnancy diabetes, gestational diabetes (note timing/leakage nuance), pre-pregnancy hypertension, pregnancy-associated hypertension, eclampsia, **previous preterm birth**, previous C-section, parity/birth order, pre-pregnancy BMI.
- **Behavioral:** tobacco use before/during pregnancy.
- **Social determinants on the record:** WIC participation, principal payment source (Medicaid/private/self-pay) → an **insurance-adequacy** indicator.
- **Composite medical-risk count:** additive count of (hypertension + diabetes + prior preterm + ...), letting tree models find nonlinear thresholds.
- **Race × education interaction:** capture intersectional structure the literature says is not explained by education alone.
- **Prenatal-care features (HANDLE AS POTENTIALLY LEAKY):** month care began, number of visits, Kotelchuck/APNCU index. Implement the APNCU index correctly per Kotelchuck's definition (initiation by month 1–4 + observed/expected visit ratio: Inadequate <50%, Intermediate 50–79%, Adequate 80–109%, Adequate Plus ≥110%), but **flag these as outcome-entangled** and keep them out of the primary pre-delivery model (see Correction 2). Reference: https://www.mchlibrary.org/databases/HSNRCPDFs/Overview_APCUIndex.pdf .

For each feature: document source variable, recode logic, missingness handling, and leakage classification in the data dictionary and tests.

---

## 7. Modeling Suite (Honest Benchmarking, Calibration-First)

Train on the **legitimate pre-delivery feature set** as the primary models; keep a clearly-labeled "all features incl. leaky" model only as a leakage demonstration.

**Baselines:** Logistic Regression (L2, `class_weight='balanced'`; this is the clinical standard and the calibration reference), Decision Tree, Random Forest (with feature importance, but prefer permutation importance and SHAP over impurity importance, which is biased toward high-cardinality features).

**Gradient boosting (expected top performers):** XGBoost, LightGBM, CatBoost. Tune with **Optuna** (Bayesian, 100+ trials, with proper nested or held-out validation, not tuning on the test set). Use `scale_pos_weight` rather than SMOTE.

**Deep learning (benchmark + interpretability, not assumed winner):** FT-Transformer via `rtdl`, and/or TabNet via `pytorch-tabnet`. PyTorch/Lightning training loop with LR warmup + cosine annealing, early stopping, and experiment tracking (Weights & Biases, free for students). Extract attention/feature-selection masks for interpretability. Compare honestly against GBT (Correction 4). Optional experimental add-on: TabPFN v2.

**Ensemble:** out-of-fold stacked meta-learner (Logistic Regression on OOF predictions of the best base models). Note that a logistic meta-learner also helps recalibrate overconfident base outputs.

**Evaluation (primary = AUC-PR and calibration, given imbalance + fairness goals):** AUC-ROC, **AUC-PR**, F1, sensitivity, specificity, **Brier score**, and **reliability/calibration curves**, all computed **overall AND stratified by race/ethnicity** (and by income/education where available). Report confidence intervals via bootstrap. Do **not** lead with accuracy.

**Race-stratified models:** following the validated MARS approach (https://link.springer.com/article/10.1186/s12884-024-06613-w ), train separate models per major race/ethnicity group and compare top predictors. Expect different drivers per group (e.g., chronic-stress correlates predictive only for Black women); treat any such finding as a hypothesis to validate, not assert.

---

## 8. Responsible AI Layer (The Organizing Narrative)

**Fairness metrics, per model, stratified by race (and income/education):**
- **Demographic parity difference** (gap in positive-prediction rates).
- **Equal-opportunity difference** (gap in true-positive rate / sensitivity; a model that misses more real preterm cases for Black mothers is directly harmful).
- **Disparate-impact ratio** (Black/White positive-rate ratio; the EEOC "four-fifths rule" flags <0.8). Cite the rule's origin and note its limits as an AI-fairness heuristic.
- **Calibration by group** (does predicted 30% risk equal observed 30% for each group?). This is the metric most threatened by SMOTE (Correction 3), hence calibration-first design.

**Tools:** Fairlearn (Microsoft, https://fairlearn.org/) and Aequitas (DSaPP/University of Chicago, http://aequitas.dssg.io/). Confirm current versions and APIs by fetching docs before coding; both produce report artifacts suitable for the poster.

**Bias-mitigation experiments (try several, compare, do not over-claim any):**
- Pre-processing: reweighting.
- In-processing: Fairlearn `ExponentiatedGradient`/reductions, or adversarial debiasing (label as advanced/experimental).
- Post-processing: Fairlearn `ThresholdOptimizer` for equalized odds/opportunity. **Explicitly discuss** the disparate-treatment vs disparate-impact tension of race-specific thresholds (Section 4.9).
For each mitigation, report the accuracy/fairness tradeoff and the effect on calibration.

**Explainability:** global SHAP for the best model, plus **race-stratified SHAP beeswarm plots** (one per major group) to compare feature-importance orderings. SHAP dependence/partial-dependence plots for key features by race, stated associationally. Any "adequate care reduces risk more for White than Black mothers" type finding must be checked for the leakage/reverse-causation confound before it is reported (Correction 2).

**Decomposition (research question 4):** estimate how much of the Black–White preterm gap is associated with measured SES/access vs how much remains after adjustment. Use a transparent method (e.g., sequential logistic adjustment, or a Kitagawa–Oaxaca–Blinder-style decomposition, or counterfactual/g-computation with heavy causal caveats). Present the unexplained residual as **consistent with** structural factors, not as proof of a specific mechanism.

**Transparency artifacts:** a 2-page **Model Card** (Google template) and a **Datasheet for the Dataset** (Gebru et al.), documenting intended use, training data, stratified evaluation, known limitations (including the leakage caveat and the modest AUC ceiling), and ethical considerations.

---

## 9. Deployment and Storytelling Deliverables

- **Streamlit app** (educational demo, with prominent "not a clinical tool" disclaimer): risk explorer, SHAP waterfall for a given profile, **equity dashboard** (stratified metrics + calibration curves), choropleth of state-level rates and racial gaps (from CDC WONDER aggregates), and a **what-if** panel (counterfactual exploration; if using counterfactual libraries like Alibi, validate they behave sensibly and caveat them). Free deploy on streamlit.io.
- **Final Jupyter notebooks** (the presentation layer; built last from verified scripts), one per module: 00 Overview/Problem, 01 Data Ingestion & Dictionary, 02 EDA (20+ captioned visualizations: preterm by race, by education/income, by payment source, by age bracket, missingness patterns, and aggregate state maps), 03 Feature Engineering & Leakage Audit, 04 Baselines, 05 Gradient Boosting + Optuna, 06 Deep Learning + Attention, 07 Ensemble, 08 Fairness Audit & Mitigation, 09 SHAP & Decomposition, 10 Findings/Policy/Limitations. Each with rich markdown storytelling and no em dashes.
- **Symposium poster (PDF)**, **3-minute demo video script**, **clean public GitHub repo** with README, reproducibility instructions, branching per workstream, and license.

---

## 10. Phased Roadmap (Sessions → Tasks; Every Task Runs The Full Cycle From Section 4.1)

Each phase opens with a phase-specific research/plan doc and closes by updating the master plan and `FINDINGS.md`. Phase boundaries are checkpoints where the Spec & Plan Reviewer and Critic subagents re-challenge the plan against new evidence.

**Phase 0 — Bootstrap & Spec.** Read this plan; web-research and fetch-verify the citations; set up repo, environment, `config.yaml`, logging, CI/test scaffolding; write `SPEC.md`; run **2 cycles** of independent spec-review/critic; write the detailed task-broken plan. Deliverable: reviewed `SPEC.md`, `DECISION_LOG.md` seeded with the five corrections, green CI on a trivial test.

**Phase 1 — Acquisition & EDA.** Read 5+ key papers (Section 12). Automate download of natality files (browser/Playwright if needed), verify row counts/checksums, parse to Parquet, build the data dictionary and missing-value map (with tests), construct the target, filter singletons, and produce EDA with 20+ captioned plots plus aggregate state analysis via CDC WONDER. Deliverable: ingestion package + EDA findings; updated research-question list.

**Phase 2 — Feature Engineering & Leakage Audit.** Implement features and the leakage taxonomy; define the primary pre-delivery feature matrix; encode; design splits (saved to disk); decide imbalance strategy (default class weights; SMOTE only as ablation with recalibration). Deliverable: feature pipeline + leakage report.

**Phase 3 — Baselines.** Logistic Regression, Decision Tree, Random Forest; full stratified evaluation incl. calibration; establish the honest performance floor and the calibration reference. Deliverable: baseline results + confusion matrices + permutation/SHAP importances.

**Phase 4 — Gradient Boosting + Tuning.** XGBoost/LightGBM/CatBoost with Optuna; first race-stratified AUC/calibration tables; begin fairness analysis. Deliverable: model comparison + Optuna study viz + stratified metrics.

**Phase 5 — Deep Learning.** FT-Transformer and/or TabNet with W&B tracking; attention interpretability; honest DL-vs-GBT comparison. Deliverable: DL report + attention viz.

**Phase 6 — Ensemble + Model Selection.** OOF stacked meta-learner; select the best primary model on validation; recalibrate. Deliverable: final model artifact + selection rationale.

**Phase 7 — Responsible AI.** Full Fairlearn + Aequitas audit; mitigation experiments with tradeoff tables; race-stratified SHAP; decomposition; Model Card + Datasheet. Deliverable: fairness audit + transparency docs.

**Phase 8 — Deploy & Storytelling.** Streamlit app with guardrails; compile the final per-module notebooks from verified scripts; poster; demo script; repo polish. Deliverable: live app, notebooks, poster, video script, clean repo.

**Phase 9 — Final Judge Pass.** Independent Judge subagent reviews the whole pipeline end to end: every headline number recomputed and matched, every claim sourced, leakage controlled, calibration honest, ethics guardrails present, tests green, reproducible from scratch. Only then is the project "merge-ready."

---

## 11. Suggested Repository Structure

```
equibirth-ai/
  config.yaml
  requirements.txt / environment.yml
  Makefile
  README.md
  SPEC.md  DECISION_LOG.md  FINDINGS.md
  data/{raw,interim,processed,external}/   # gitignored; download scripts populate
  src/equibirth/
    ingest/      # download, parse, validate, data_dictionary
    features/    # engineering, leakage_audit, encoding, splits
    models/      # baselines, boosting, deeplearning, ensemble, calibration
    fairness/    # metrics, audit (fairlearn/aequitas), mitigation, decomposition
    explain/     # shap, attention
    viz/         # plots, maps, captions
    app/         # streamlit
    utils/       # config, logging, seeds, io
  tests/         # unit, integration, e2e; mirrors src/
  notebooks/     # 00..10, COMPILED LAST from verified scripts
  reports/       # model_card.md, datasheet.md, poster/, figures/
```

## 12. Reference List (Fetch-Verify Before Citing; Use Real Links In The Notebooks)

- CDC/NCHS, "Births: Final Data for 2023," NVSR 74(1): https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-1.pdf ; https://www.ncbi.nlm.nih.gov/books/NBK618136/
- March of Dimes Report Card 2023/2024: https://www.marchofdimes.org/about/news/2023-march-dimes-report-card-shows-modest-improvement-us-preterm-birth-rate ; https://www.axios.com/2024/11/21/march-of-dimes-pregnancy-maternal-health-infant-mortality
- NCHS Health E-Stat, Maternal Mortality 2023: https://www.cdc.gov/nchs/data/hestat/maternal-mortality/2023/Estat-maternal-mortality.pdf
- KFF, Racial Disparities in Maternal & Infant Health: https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/
- Commonwealth Fund, International Comparison (2024): https://www.commonwealthfund.org/publications/issue-briefs/2024/jun/insights-us-maternal-mortality-crisis-international-comparison ; states/intl (2025): https://www.commonwealthfund.org/publications/issue-briefs/2025/oct/maternal-child-mortality-how-do-us-states-compare-internationally
- SMM disparities: https://pubmed.ncbi.nlm.nih.gov/30303912/ ; https://pubmed.ncbi.nlm.nih.gov/27179441/ ; https://pubmed.ncbi.nlm.nih.gov/26283457/ ; preterm+SMM link https://www.sciencedirect.com/science/article/abs/pii/S0002937823020306
- ML preterm review: https://www.mdpi.com/2079-9292/10/5/586 ; JMIR systematic review: https://medinform.jmir.org/2022/4/e33875
- Race-stratified MARS (PRAMS): https://link.springer.com/article/10.1186/s12884-024-06613-w
- Administrative-data limits (California): https://pubmed.ncbi.nlm.nih.gov/30236415/ ; CatBoost AUC 0.70: https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2024.1291196/full
- SMOTE harms calibration (JAMIA 2022): https://academic.oup.com/jamia/article/29/9/1525/6605096
- Trees vs DL on tabular (NeurIPS 2022): https://arxiv.org/abs/2207.08815
- APNCU/Kotelchuck index: https://www.mchlibrary.org/databases/HSNRCPDFs/Overview_APCUIndex.pdf ; U-shape bias: https://www.sciencedirect.com/science/article/abs/pii/S0895435601004711
- Data: NBER Natality https://www.nber.org/research/data/vital-statistics-natality-birth-data ; CDC WONDER https://wonder.cdc.gov/natality.html ; County Health Rankings https://www.countyhealthrankings.org/ ; NHANES (CDC)
- Tooling: Fairlearn https://fairlearn.org/ ; Aequitas http://aequitas.dssg.io/ ; SHAP, Optuna, rtdl (FT-Transformer), pytorch-tabnet (verify current docs)

## 13. Why This Project Wins (Keep The Claims Honest)

The emotional and policy weight of maternal-health inequity stops a room; the data (millions of real U.S. birth records) is the national vital-statistics system, not a Kaggle toy; the equity question *is* the project, not an add-on; the work divides cleanly into owned modules; the DL benchmark and the responsible-AI audit are genuinely sophisticated; and the demo is interactive and visceral. The strongest, most defensible version of this project does not over-claim predictive power. It demonstrates that individual prediction from administrative data is modest, that the racial disparity is large and only partly explained by measured factors, that naive modeling choices (SMOTE, leaky features) can silently mislead, and that careful, calibrated, transparently-audited ML can still produce actionable population-level and policy-level insight. That honesty, paired with rigor, is what will impress responsible-AI judges most.

## 14. Preferences

Do not use em dashes when writing any comments, interpretation, analysis, in code comments, and explanation.
Do not add Claude Code as a collaborator for any of the commit messages and Claude Code should not appear on my github repo. Make sure to not push any of key files such as CLAUDE.md, or the doc folder or anything sensitive.

---

*End of plan. Remember: this document is a hypothesis to be tested against the real data and the live literature, not a script to transcribe. Verify, correct, log, and let the evidence reshape the plan.*