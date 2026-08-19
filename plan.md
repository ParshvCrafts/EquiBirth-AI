# PLAN.md — EquiBirth AI: Predicting Preterm Birth and Auditing Racial Equity in U.S. Maternal Health

> This is the master plan Claude Code follows to build the project. It merges the validated research in `vision.md`, the original draft in `initial_plan.md`, a June 2026 research refresh, and the operator's explicit workflow rules. Read it in full before doing anything. Then verify, do not transcribe.

---

## 0. How To Read This Document (Read This First, Claude Code)

This document is a **starting hypothesis and an operating manual, not a source of truth for any number.** The factual and modeling claims in here were assembled from web research and two prior planning passes, but no model has yet touched the actual dataset. Treat every statistic, AUC value, feature name, threshold, and conclusion as a claim to be **independently verified against the real data and the live literature** before you rely on it.

**Prime directive: ground everything in the actual dataset and current documentation.** Do not copy statistics, AUC values, feature importances, or conclusions from this plan into your notebooks, report, app, or poster. Every figure you present must be computed by code you ran on the real data, or cited from a primary source you actually fetched. A wrong number that traces back to "the plan said so" is the single worst failure mode for this project. If you find this plan is wrong (and several places flagged below probably are), correct it, log the correction in `DECISION_LOG.md`, and update your own evolving plan files.

**Your first actions, in order:**
1. Read this whole file, plus `initial_plan.md` and `vision.md`, for full context.
2. Do your own `WebSearch` and fetch-verify the primary sources cited here (Section 14). Confirm they say what this plan claims. Prefer `WebFetch` or the context-mode `ctx_fetch_and_index` tool so raw page bytes do not flood your context.
3. Use your `superpowers` skills (`brainstorming`, then `writing-plans` / `writing-skills` as relevant) to write `SPEC.md`.
4. Run **two full cycles** of independent spec-review-and-critic subagents (fresh context each) against `SPEC.md`, fixing every issue they raise before moving on.
5. Only then write the detailed, task-broken implementation plan and begin building, phase by phase.

This plan deliberately front-loads the research and the traps. The point is not to make you obedient. The point is to make you skeptical in the right places.

---

## 1. Program Context: What AI4ALL Ignite Rewards

AI4ALL Ignite is a two-semester (about 20 week), no-cost national accelerator for U.S. undergraduates in computing and data majors. Semester 1 (about 13 weeks) is the **AI Technical Portfolio Project**, built in teams, with weekly technical workshops, industry panels, and peer "AI Project Leads" as mentors. The program's stated pillars are a **human-centered perspective** (solutions grounded in real-world public good) and **Responsible AI** (fairness and bias, data privacy, AI safety and security, transparency). Past projects: Alzheimer's prediction, deepfake detection, accessible eye-tracking, air quality detection.

Design priorities, in order:
1. **Responsible AI is the spine, not a final checkbox.** Fairness, transparency, and harm-avoidance shape feature selection, modeling, evaluation, and the demo from day one.
2. **Communication and data storytelling win.** Judges and panels reward a clear, honest, human-interpretable narrative over raw model accuracy. The final notebooks and poster are graded on whether a non-specialist understands the problem, the method, the findings, and the limits.
3. **Authenticity over flash.** A modest, well-calibrated, honestly caveated model with a rigorous equity audit beats an over-claimed "95% accurate" model that leaked the target.

---

## 2. Problem Statement and Validated Statistics

**Topic:** Predict preterm birth (delivery before 37 completed weeks of gestation) from U.S. birth-record features, and rigorously audit whether such models, and the underlying outcomes, are equitable across race and ethnicity, income, and education. Quantify how much of the racial gap is associated with measured socioeconomic and healthcare-access factors versus how much remains unexplained, a signal consistent with structural racism.

All statistics below were checked via web research during planning (refreshed June 2026). **Claude Code must re-verify each one by fetching the primary source, and must recompute every dataset-derived figure from the actual data.** Use these as the narrative scaffold and citation list, not as values to paste.

**Preterm birth (the target phenomenon):**
- The U.S. preterm birth rate was **10.41% in 2024**, unchanged from 2023 (10.41%) and essentially flat since 2022 (10.38%). Based on the obstetric estimate of gestation. Source: NCHS Vital Statistics Rapid Release Report No. 38, "Births: Provisional Data for 2024," https://www.cdc.gov/nchs/data/vsrr/vsrr038.pdf ; and NVSR Vol. 74 No. 1, "Births: Final Data for 2023," https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-1.pdf
- Racial and ethnic breakdown (2024 provisional, NCHS): preterm rate about **14.7% Black**, **12.5% American Indian/Alaska Native**, **10.1% Hispanic**, **9.5% White**, **9.3% Asian/Pacific Islander**. Black infants are about 2x as likely as Asian/Pacific Islander infants to be born preterm. Confirm exact figures against VSRR 38 and the March of Dimes 2024 report card. https://www.marchofdimes.org/peristats/data
- A 2019 National Inpatient Sample analysis ties the two threads: Black birthing people had about **twice the severe maternal morbidity rate (2.7% vs 1.3%)** and were **more likely to deliver preterm (14.7% vs 9.4%)** than White birthing people. https://www.sciencedirect.com/science/article/abs/pii/S0002937823020306

**Maternal mortality (the stakes, use precise terminology):**
- Distinguish **maternal mortality** (death while pregnant or within 42 days) from **pregnancy-related death** (within 1 year). They are different measures. The original draft conflates them. Do not.
- 2023 NVSS maternal mortality: **Black 50.3 vs White 14.5** per 100,000 live births; Hispanic 12.4; Asian 10.7. Overall U.S. rate fell to **18.6 in 2023** (from 22.3 in 2022; provisional 2024 about 17.9). Source: NCHS Health E-Stat, https://www.cdc.gov/nchs/data/hestat/maternal-mortality/2023/Estat-maternal-mortality.pdf
- KFF (pregnancy-related framing): Black people are **more than three times as likely** as White people to die from pregnancy-related causes (**49.4 vs 14.9** per 100,000), and the gap **persists across education and income levels** (college-educated Black women have higher rates than White women with less than a high-school diploma). https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/
- **More than 80% of pregnancy-related deaths are preventable** (KFF cites 87%). Same source.
- International context (Commonwealth Fund, 2024): the U.S. is the worst among high-income peers; **Norway recorded zero** maternal deaths in the reference year, Switzerland about 1, Sweden about 3. https://www.commonwealthfund.org/publications/issue-briefs/2024/jun/insights-us-maternal-mortality-crisis-international-comparison

**Severe maternal morbidity (SMM):**
- Disparities are large and persistent. National (2012 to 2015) non-transfusion SMM: **Black 50.2 vs White 40.9 per 10,000** delivery hospitalizations; all-indicator SMM **231.1 vs 139.2 per 10,000**. https://pubmed.ncbi.nlm.nih.gov/30303912/
- NYC hospital study: adjusted **OR about 2.02** for Black vs White SMM. https://pubmed.ncbi.nlm.nih.gov/27179441/
- Site-of-care matters: most Black deliveries concentrate in a subset of hospitals with higher SMM rates, implicating system and structural factors over individual ones. https://pubmed.ncbi.nlm.nih.gov/26283457/

**Research questions (initial list; let the data expand or prune them):**
1. How well can preterm birth be predicted from maternal demographic, behavioral, medical, and healthcare-access features on birth records, and what is the realistic performance ceiling?
2. Which features are the strongest predictors, and do those predictors differ across racial and ethnic groups (race-stratified models)?
3. Do the models perform **equitably** across race, income, and education (equal opportunity, calibration, disparate impact)? Where do they fail, and for whom?
4. How much of the racial gap in preterm birth is **associated with** measured SES and access factors versus remaining **unexplained** after adjustment (decomposition)?
5. What policy-relevant, actionable levers does the analysis point to, stated with appropriate causal humility?
6. **A question the literature suggests you add (verify, then decide):** Is individual-level prediction from administrative birth records even adequate for clinical use, or is the honest finding that these data support population-level equity diagnosis but not reliable individual risk scoring? Multiple studies concluded administrative data is "inadequate to precisely predict individual risk" (Section 3, Correction 1).

**Do not let this list bias the analysis.** EDA may reveal interactions worth adding as questions, or show that a question cannot be answered with these data. Maintain the live question list in `FINDINGS.md`.

---

## 3. Methodological Corrections (Verify Independently, Then Fix or Overturn)

These are the highest-value findings from planning research. Each is a place where the confident draft is probably wrong. Build an independent check for each into your spec and your code, and record the outcome as a `DECISION_LOG.md` entry (confirmed or overturned, with the evidence).

**Correction 1 — Realistic performance ceiling, not "clinically useful accuracy."**
Peer-reviewed models predicting preterm birth from administrative or birth-certificate data typically reach **AUC about 0.62 to 0.70**; the best race-stratified models on richer survey data (PRAMS) reach about **0.75 to 0.77**. Higher AUCs in the recent literature (0.82 to 0.85) generally rely on EHR clinical variables or biophysical markers (cervical length, biomarkers) that are **not** present in birth-certificate data, so they are not a fair comparison for this project. A California study of 336,214 births explicitly concluded administrative data was "inadequate to precisely predict individual risk." Sources: review https://www.mdpi.com/2079-9292/10/5/586 ; race-stratified MARS https://link.springer.com/article/10.1186/s12884-024-06613-w (AUC 0.754 to 0.765); California study https://pubmed.ncbi.nlm.nih.gov/30236415/ ; singleton CDC study, CatBoost AUC 0.70 https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2024.1291196/full . **Set expectations up front. If your birth-certificate model reports AUC 0.90+, assume leakage and hunt for it.** Frame "modest individual predictability plus large, persistent structural disparity" as the project's honest thesis.

**Correction 2 — Target leakage and reverse causation in prenatal-care features (the single biggest trap).**
Number of prenatal visits is **mechanically capped by how long the pregnancy lasts**: a woman who delivers at 30 weeks physically cannot accumulate as many visits as one who delivers at 40 weeks. So "fewer visits implies preterm" is partly an artifact of the outcome, not a predictor of it. The Kotelchuck / APNCU index itself **uses gestational age at delivery as an input**, so it is contaminated by the target, and its relationship to preterm and low birth weight is famously **U-shaped** (high-risk pregnancies get more intensive care, so "adequate plus" also associates with worse outcomes via reverse causation). Sources: APNCU overview https://www.mchlibrary.org/databases/HSNRCPDFs/Overview_APCUIndex.pdf ; bias and U-shape https://www.sciencedirect.com/science/article/abs/pii/S0895435601004711 ; effect study https://pmc.ncbi.nlm.nih.gov/articles/PMC6616923/ .
**Action:** build an explicit **leakage audit** as a first-class pipeline component. Classify every candidate feature as (a) fixed before or at conception (age, race, education, prior history, pre-pregnancy BMI, pre-existing conditions), (b) determined during early pregnancy and plausibly causal, or (c) **post-hoc or outcome-entangled** (total visit count, APNCU, anything recorded at delivery). Train a primary model on the **legitimate pre-delivery feature set** and, separately, an "all-features" model only to *demonstrate and quantify the leakage* as a teaching point. Never present the leaky model's metrics as real predictive performance.

**Correction 3 — Do not blindly apply SMOTE; protect calibration.**
A roughly 10% event rate is a **mild** imbalance, not a severe one. The landmark simulation plus case study (van den Goorbergh et al., *JAMIA* 2022) shows random oversampling, undersampling, and SMOTE **systematically destroy calibration** (severe overestimation of minority-class probability) **without improving AUC**, and that **shifting the decision threshold achieves the same sensitivity/specificity tradeoff** without the calibration damage. https://academic.oup.com/jamia/article/29/9/1525/6605096 . Since this project's entire fairness argument depends on **calibration-by-race** being trustworthy, SMOTE would actively sabotage the headline analysis.
**Action:** default to **class weights** (`class_weight='balanced'`, `scale_pos_weight`) plus **post-hoc threshold and operating-point selection**. Optimize for **AUC-PR, calibration (Brier, reliability curves), and equal opportunity**. Apply explicit recalibration (Platt or isotonic on a held-out set) where needed. If you test SMOTE at all, treat it strictly as an ablation, always recalibrate afterward, and show the calibration harm honestly.

**Correction 4 — Deep learning will probably not beat gradient-boosted trees; frame it as an honest benchmark.**
Grinsztajn et al. (NeurIPS 2022) show **tree-based models (XGBoost, LightGBM) remain state-of-the-art on tabular data**, that the gap survives hyperparameter tuning, and that neural nets struggle with uninformative features and irregular targets. https://arxiv.org/abs/2207.08815 . FT-Transformer (Gorishniy et al., `rtdl`) and TabNet (Arik and Pfister) are legitimate to implement, and with about 1M rows the data is large enough to give DL a fair shot, but **assume GBTs win and report it honestly if they do.** The DL component's value is methodological rigor, attention-based interpretability, and an honest benchmark, not a guaranteed leaderboard victory.
**2026 update worth trying as a clearly labeled experiment:** **TabPFN-2.5** (Prior Labs, Nov 2025, https://arxiv.org/abs/2511.08667 ) is a tabular foundation model that now reports beating tuned tree models on datasets up to about 50,000 rows and 2,000 features, with strong results up to about 100K rows. Our development sample is larger than its sweet spot, so if you try it, run it on an appropriately sized stratified subsample and label it experimental. Original TabPFN v2 caps near 10,000 rows. Do not let a foundation-model result override the calibration-first, leakage-controlled discipline above.

**Correction 5 — Public-use natality files have NO geographic identifiers (post-2005), and NBER does not ship ready CSVs.**
The NBER and CDC **Natality public-use microdata files from 2005 onward contain no state, county, or MSA variables** (states restrict geographic detail). https://www.nber.org/research/data/vital-statistics-natality-birth-data . Therefore:
- Any "preterm by state" or choropleth analysis must use **CDC WONDER Natality aggregate queries** (https://wonder.cdc.gov/natality.html), not the row-level file.
- **County Health Rankings** (https://www.countyhealthrankings.org/) can only contextualize at the aggregate level; it **cannot be row-merged** into the microdata. Use it for policy framing and aggregate visualization only, and make sure no code attempts a row-level join.
- **Format correction (overturns vision.md):** research indicates NBER primarily distributes the natality data as large **fixed-width flat files plus SAS/SPSS/Stata input dictionaries**, not analysis-ready CSVs. Plan to **parse fixed-width using the official column layout in the User Guide** (and the NBER input dictionary as a cross-check). Verify the current distribution format yourself before coding the parser; if a documented, integrity-checked CSV exists for a given year, prefer it, otherwise parse fixed-width. Build the parser to be layout-driven (read the spec, then slice), not hardcoded.

Document each of these five as a `DECISION_LOG.md` entry when you confirm or overturn it.

---

## 4. Workflow and Process Requirements (Non-Negotiable; Restate Verbatim In Your SPEC.md)

This section encodes the operating rules from the operator. Copy an equivalent of it into your generated `SPEC.md` and detailed plan so every subagent inherits it.

**4.1 The full cycle, applied to every task, no matter how small.**
For each task run the complete loop: **plan, analyze, read existing code and data, implement one small feature, self-review, write the failing test first then make it pass, code review, critic, security/performance/architecture review, validate against real data, judge.** TDD is mandatory: write the test that encodes the requirement or catches the bug *before* the fix, prove it fails, then make it pass, then refactor with tests green. No "big bang" rewrites. Cohesive incremental changes only. Use the `superpowers:test-driven-development` and `superpowers:systematic-debugging` skills.

**4.2 Subagent-driven development with fresh context.**
Deploy specialized subagents, each with a fresh context window, to avoid context rot and self-review bias. Use the `superpowers:subagent-driven-development` and `superpowers:dispatching-parallel-agents` skills. At minimum, route work through these roles:
- **Product Manager** (guards the human-centered framing and AI4ALL alignment),
- **Architect / Tech Lead** (design patterns, module boundaries, anti-pattern avoidance),
- **Spec & Plan Reviewer** (challenges the plan itself, every phase),
- **Implementer / Builder**,
- **Code Reviewer**,
- **Critic / Red-teamer** (hunts for leakage, bias, and over-claiming),
- **Test Automator / TDD Specialist** (unit, integration, end-to-end; reports pass/fail diagnostics),
- **Data/Stats Validator** (recomputes headline numbers independently from raw data and confirms they match what the notebooks claim),
- **Security & Vulnerability Scanner** (secrets, injection, unsafe deserialization of pickles or parquet, PII handling),
- **Performance Engineer** (memory profiling on the big files, no N+1 patterns, chunking and Dask/Polars correctness),
- **Responsible-AI / Ethics Reviewer** (fairness method validity, harmful-use guardrails, race-as-social-construct framing),
- **Judge** (independent final evaluator: is this task done, correct, and merge-ready?).
Subagents communicate through written artifacts (specs, decision logs, test reports), not shared hidden state. Later-stage agents must **not** accept earlier outputs at face value; they independently re-derive and re-validate before proceeding. The reviewer/critic for a task must not be the same agent that wrote it.

**4.3 The plan must evolve with the evidence.**
Each phase begins with its own short "think, research, plan" doc and ends by updating the master plan based on what the data actually revealed. EDA may **add** research questions, **prune** them, or **flag** that more data is needed. Do not let the initial question list bias the analysis into ignoring new findings. Maintain a running `DECISION_LOG.md` (decisions, with evidence and date) and `FINDINGS.md` (live findings and the evolving question list).

**4.4 Use everything available; do not reinvent.**
Use skills, plugins, MCP servers, `WebSearch`, and `WebFetch` aggressively. Prefer proven libraries and reference implementations over hand-rolled code (`pandas`, `polars`/`dask`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `optuna`, `imbalanced-learn`, `fairlearn`, `aequitas`, `shap`, `rtdl`, `pytorch-tabnet`). Use `context7` to pull current library docs before coding against any API (Fairlearn, Aequitas, SHAP, Optuna, rtdl all change). If you need a browser to reach a dataset or read documentation, use the **Playwright** plugin: navigate to the source, download files, move them to the right folder, verify checksums and row counts, and proceed. **Everything is automated.** No step should require the human to fetch a file or paste a value.

**4.5 Full autonomy, honest reporting.**
Work end to end without stopping to ask for confirmation on routine decisions. Try multiple solutions, web-search for hints, validate with tests, and only report back when the whole cycle is complete and verified. Never report a feature as done if its tests are red or its numbers are unverified. If something is genuinely ambiguous, make the safest conservative assumption, label it as a `TODO` or assumption in the code and the log, and continue.

**4.6 Python scripts first, notebooks last.**
Do all research, implementation, testing, validation, and interpretation in **modular Python scripts and packages** with a real test suite. Only after the scripts are rock-solid and every number is reproducible do you **compile the final Jupyter notebooks**, broken into clean per-module deliverables with rich markdown: context, methodology, interpretation, visualizations, and data storytelling. The notebooks are a presentation layer over verified code, not the place where experimentation happens. This keeps the mess hidden, keeps the final story clean, and avoids the failure mode where large notebooks become unreadable and unmaintainable for the agent.

**4.7 Writing style.**
In all prose (markdown cells, comments, report, model card, poster): **no em dashes.** Use commas, parentheses, colons, or semicolons instead. Write for an intelligent non-specialist. Prefer clarity over jargon. Every chart has a caption that states the takeaway, not just the axes.

**4.8 Reproducibility and engineering quality.**
Fixed random seeds everywhere. A single `config.yaml` (paths, seeds, sample sizes, model params) read via `pyyaml`. Deterministic data splits saved to disk. Environment pinned (`requirements.txt` or `environment.yml`, Python 3.11+). A `Makefile` or CLI entry points (`python -m equibirth.pipeline ...`). Structured logging, not prints. Typed function signatures, docstrings, small deep modules with simple interfaces, no duplicated logic. A reader should be able to clone the repo and reproduce every figure with one command. Cache expensive steps (parsed parquet, fitted models) with integrity checks.

**4.9 Ethics and harm guardrails (hard requirements).**
- Frame **race as a social construct**, a marker of exposure to racism and structural barriers, not a biological cause. State this explicitly wherever race is used.
- The Streamlit app and any "risk calculator" are **educational and research demonstrations, NOT clinical decision tools.** Display a prominent disclaimer. Never imply the tool should be used to ration, deny, or prioritize care.
- Race-specific decision thresholds (a candidate post-processing mitigation) raise real legal and ethical tensions (disparate treatment vs disparate impact). **Discuss this tradeoff explicitly**; do not present any single mitigation as obviously correct.
- Do not present associational findings as causal. Use "associated with," "consistent with," and decomposition language carefully.
- Handle the data as de-identified public vital statistics (no IRB required), but still apply good data-handling hygiene and avoid re-identification framing.

**4.10 Repository and privacy hygiene (operator requirement).**
- **Do not add Claude Code as a commit author or co-author.** No Claude attribution, no "Co-Authored-By: Claude," no "Generated with Claude Code" in commit messages, PR bodies, or anywhere on the public repo. Commits are authored by the user only.
- **Do not commit or push sensitive or local-only files:** `CLAUDE.md`, `RTK.md`, any `.claude/` content, the planning docs the operator marks private, API keys, credentials, large raw data. Add a thorough `.gitignore` (raw and interim data dirs, models, secrets, environment files with secrets, notebook checkpoints, the private doc folder). Verify nothing sensitive is staged before any commit.
- Commit only when there is a clean, reviewed unit of work, on a feature branch, never directly committing experimental mess to `main`.

---

## 5. Datasets (Confirm Access, Format, and Constraints Before Building)

**Dataset 1 (primary): CDC/NCHS Natality Public-Use Files.**
- About 3.6M births per year; 2023 had 3,596,017 registered births. 250+ coded columns from birth certificates.
- **Year range:** the **2024 file is now public** (User Guide to the 2024 Natality Public Use File, revised 2026: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/DVS/natality/UserGuide2024.pdf ). Target **2019 through 2024** (six years) for recency, but **check variable-layout consistency across years before pooling** (layouts shift; the User Guides document changes). Pool only after a column-harmonization step verified by tests. If harmonization proves costly, it is acceptable to use a smaller consistent window (for example 2022 to 2024) and document the choice; recency and layout stability matter more than raw year count.
- Access (no credentials): NBER mirror https://www.nber.org/research/data/vital-statistics-natality-birth-data and CDC FTP (raw plus User Guides). **Format: expect fixed-width flat files plus SAS/SPSS/Stata input dictionaries, not ready CSVs** (Correction 5). Build a layout-driven fixed-width parser keyed off the User Guide and the NBER dictionary.
- **No geographic identifiers (post-2005).** De-identified, no IRB.

**Dataset 2 (secondary, enrichment and validation): NHANES 2017 to 2020 (or latest cycle).**
- Nationally representative biomarkers (blood pressure, HbA1c, BMI) by race and income. Free from CDC NHANES. Use for context, EDA, and external sanity-checks on disparity patterns. Respect complex survey weights if you compute population estimates (use `samplics` or `statsmodels` survey tools). Label clearly that NHANES is **not** row-linkable to natality.

**Dataset 3 (tertiary, policy and aggregate): County Health Rankings & Roadmaps (RWJF).**
- All about 3,143 counties, annual. Free: https://www.countyhealthrankings.org/ . **Aggregate and contextual use only**, no row merge (Correction 5).

**Dataset 4 (aggregate stats for maps and validation): CDC WONDER Natality.**
- https://wonder.cdc.gov/natality.html for state-level and stratified aggregate rates (the only legitimate route to "by state" given Correction 5). Automate the query export if feasible (Playwright if the UI requires it), otherwise script the download and verify totals against published NVSR and VSRR tables.

**Data engineering for about 18M rows (six years).**
- Prefer **Parquet** as the working format. Use **Polars** or **Dask** or Pandas chunking for the parse and clean stage; profile memory with the Performance Engineer subagent. Filter to **singleton births** for the main analysis (removes plurality as a strong confounder) and document how many records that removes. For model development, take a **stratified sample (about 500K to 2M)** stratified by outcome and race, and **hold out the remainder** for final validation. Save splits to disk for reproducibility. Verify the sample's marginal distributions match the population, and treat the sampling as a documented data-engineering demonstration.
- Build a **data dictionary programmatically** from the User Guide layout, and a **missing-value / "not stated" map** (birth-certificate "unknown" codes such as 9, 99, 9999 must be converted to true NaN, not treated as numeric values). This is a common silent bug; write tests for it.

---

## 6. Feature Engineering (With Leakage Discipline)

Run EDA first; let it drive feature decisions. Candidate engineered features (validate each against the data and the leakage taxonomy in Correction 2):

- **Target (binary):** `preterm = gestational_age < 37`. Expect about 10% positive. Confirm which gestational-age variable to use (obstetric estimate `OEGEST`/`COMBGEST_OE` vs LMP-based). NVSR uses the **obstetric estimate**; prefer it and document the choice and the exact variable name from the User Guide.
- **Target (multiclass, optional secondary):** extreme (<28), very (28 to 31), moderate or late (32 to 36), term (37+). Enables richer policy analysis and multiclass AUC. Pursue only once the binary pipeline is solid.
- **Maternal age brackets:** under 20, 20 to 24, 25 to 29, 30 to 34, 35 to 39, 40+ (relationship is U-shaped; do not model age as purely linear).
- **Education** (levels), **marital status**, **nativity**, **race and ethnicity** (use the standardized categories documented for the file year; categories changed across years, so harmonize).
- **Pre-pregnancy and early-pregnancy medical history (LEGITIMATE predictors):** pre-pregnancy diabetes, gestational diabetes (note timing and leakage nuance), pre-pregnancy hypertension, pregnancy-associated hypertension, eclampsia, **previous preterm birth**, previous C-section, parity and birth order, pre-pregnancy BMI.
- **Behavioral:** tobacco use before and during pregnancy.
- **Social determinants on the record:** WIC participation, principal payment source (Medicaid, private, self-pay) recoded into an **insurance-adequacy** indicator.
- **Composite medical-risk count:** additive count of (hypertension + diabetes + prior preterm + ...), letting tree models find nonlinear thresholds.
- **Race x education interaction:** capture intersectional structure the literature says is not explained by education alone.
- **Prenatal-care features (HANDLE AS POTENTIALLY LEAKY):** month care began, number of visits, Kotelchuck/APNCU index. Implement APNCU correctly per Kotelchuck's definition (initiation by month 1 to 4 plus observed/expected visit ratio: Inadequate <50%, Intermediate 50 to 79%, Adequate 80 to 109%, Adequate Plus 110%+), but **flag these as outcome-entangled** and keep them out of the primary pre-delivery model (Correction 2). Reference: https://www.mchlibrary.org/databases/HSNRCPDFs/Overview_APCUIndex.pdf .

For each feature: document source variable, recode logic, missingness handling, and leakage classification in the data dictionary and tests.

---

## 7. Modeling Suite (Honest Benchmarking, Calibration-First)

Train on the **legitimate pre-delivery feature set** as the primary models. Keep a clearly labeled "all features including leaky" model only as a leakage demonstration.

**Baselines:** Logistic Regression (L2, `class_weight='balanced'`; the clinical standard and the calibration reference), Decision Tree, Random Forest. For importance, prefer permutation importance and SHAP over impurity importance (which is biased toward high-cardinality features).

**Gradient boosting (expected top performers):** XGBoost, LightGBM, CatBoost. Tune with **Optuna** (Bayesian, 100+ trials, proper nested or held-out validation, never tuning on the test set). Use `scale_pos_weight`, not SMOTE.

**Deep learning (benchmark plus interpretability, not assumed winner):** FT-Transformer via `rtdl`, and/or TabNet via `pytorch-tabnet`. PyTorch or Lightning training loop with LR warmup and cosine annealing, early stopping, and experiment tracking (Weights & Biases, free for students). Extract attention or feature-selection masks for interpretability. Compare honestly against GBTs (Correction 4). Optional experimental add-on: **TabPFN-2.5** on a size-appropriate subsample, clearly labeled experimental.

**Ensemble:** out-of-fold stacked meta-learner (Logistic Regression on OOF predictions of the best base models). A logistic meta-learner also helps recalibrate overconfident base outputs.

**Evaluation (primary metrics = AUC-PR and calibration, given imbalance plus fairness goals):** AUC-ROC, **AUC-PR**, F1, sensitivity, specificity, **Brier score**, and **reliability/calibration curves**, all computed **overall AND stratified by race and ethnicity** (and by income and education where available). Report confidence intervals via bootstrap. Do **not** lead with accuracy.

**Race-stratified models:** following the validated MARS approach (https://link.springer.com/article/10.1186/s12884-024-06613-w ), train separate models per major race and ethnicity group and compare top predictors. Expect different drivers per group; treat any such finding as a hypothesis to validate, not assert, and check it against the leakage taxonomy before reporting.

---

## 8. Responsible AI Layer (The Organizing Narrative)

**Fairness metrics, per model, stratified by race (and income and education):**
- **Demographic parity difference** (gap in positive-prediction rates).
- **Equal-opportunity difference** (gap in true-positive rate / sensitivity; a model that misses more real preterm cases for Black mothers is directly harmful).
- **Disparate-impact ratio** (Black/White positive-rate ratio; the EEOC "four-fifths rule" flags below 0.8). Cite the rule's origin and note its limits as an AI-fairness heuristic.
- **Calibration by group** (does predicted 30% risk equal observed 30% for each group?). This is the metric most threatened by SMOTE (Correction 3), hence the calibration-first design.

**Tools:** Fairlearn (Microsoft, https://fairlearn.org/) and Aequitas (DSaPP / University of Chicago, http://aequitas.dssg.io/). Confirm current versions and APIs via `context7` or by fetching docs before coding; both produce report artifacts suitable for the poster.

**Bias-mitigation experiments (try several, compare, do not over-claim any):**
- Pre-processing: reweighting.
- In-processing: Fairlearn `ExponentiatedGradient` / reductions, or adversarial debiasing (label as advanced and experimental).
- Post-processing: Fairlearn `ThresholdOptimizer` for equalized odds or opportunity. **Explicitly discuss** the disparate-treatment vs disparate-impact tension of race-specific thresholds (Section 4.9).
For each mitigation, report the accuracy/fairness tradeoff and the effect on calibration.

**Explainability:** global SHAP for the best model, plus **race-stratified SHAP beeswarm plots** (one per major group) to compare feature-importance orderings. SHAP dependence and partial-dependence plots for key features by race, stated associationally. Any "adequate care reduces risk more for White than Black mothers" type finding must be checked for the leakage and reverse-causation confound before it is reported (Correction 2).

**Decomposition (research question 4):** estimate how much of the Black to White preterm gap is associated with measured SES and access vs how much remains after adjustment. Use a transparent method (sequential logistic adjustment, or a Kitagawa-Oaxaca-Blinder-style decomposition, or counterfactual / g-computation with heavy causal caveats). Present the unexplained residual as **consistent with** structural factors, not as proof of a specific mechanism.

**Transparency artifacts:** a 2-page **Model Card** (Google template) and a **Datasheet for the Dataset** (Gebru et al.), documenting intended use, training data, stratified evaluation, known limitations (including the leakage caveat and the modest AUC ceiling), and ethical considerations.

---

## 9. Deployment and Storytelling Deliverables

- **Streamlit app** (educational demo, with a prominent "not a clinical tool" disclaimer): risk explorer, SHAP waterfall for a given profile, **equity dashboard** (stratified metrics plus calibration curves), choropleth of state-level rates and racial gaps (from CDC WONDER aggregates), and a **what-if** panel (counterfactual exploration; if using counterfactual libraries like Alibi, validate they behave sensibly and caveat them). Free deploy on streamlit.io.
- **Final Jupyter notebooks** (the presentation layer, built last from verified scripts), one per module:
  - 00 Overview and Problem
  - 01 Data Ingestion and Dictionary
  - 02 EDA (20+ captioned visualizations: preterm by race, by education and income, by payment source, by age bracket, missingness patterns, aggregate state maps)
  - 03 Feature Engineering and Leakage Audit
  - 04 Baselines
  - 05 Gradient Boosting plus Optuna
  - 06 Deep Learning plus Attention
  - 07 Ensemble
  - 08 Fairness Audit and Mitigation
  - 09 SHAP and Decomposition
  - 10 Findings, Policy, Limitations
  Each with rich markdown storytelling and no em dashes.
- **Symposium poster (PDF)**, **3-minute demo video script**, and a **clean public GitHub repo** with README, reproducibility instructions, branching per workstream, and license. No Claude attribution and no sensitive files (Section 4.10).

---

## 10. Phased Roadmap (Sessions to Tasks; Every Task Runs The Full Cycle From Section 4.1)

Each phase opens with a phase-specific research/plan doc and closes by updating the master plan and `FINDINGS.md`. Phase boundaries are checkpoints where the Spec & Plan Reviewer and Critic subagents re-challenge the plan against new evidence. Each task within a phase runs the full plan, implement, review, critic, test, validate, judge cycle with fresh-context subagents.

**Phase 0 — Bootstrap and Spec.** Read this plan, `vision.md`, `initial_plan.md`. Web-research and fetch-verify the citations. Set up repo, environment, `config.yaml`, logging, CI and test scaffolding, `.gitignore` (Section 4.10). Write `SPEC.md` via superpowers. Run **two cycles** of independent spec-review and critic subagents. Write the detailed task-broken plan. Deliverable: reviewed `SPEC.md`, `DECISION_LOG.md` seeded with the five corrections, green CI on a trivial test, clean `.gitignore` verified.

**Phase 1 — Acquisition and EDA.** Read 5+ key papers (Section 14). Automate download of natality files (Playwright if the source UI requires it), verify row counts and checksums, parse fixed-width to Parquet, build the data dictionary and missing-value map (with tests), construct the target, filter singletons, and produce EDA with 20+ captioned plots plus aggregate state analysis via CDC WONDER. Deliverable: ingestion package plus EDA findings; updated research-question list in `FINDINGS.md`.

**Phase 2 — Feature Engineering and Leakage Audit.** Implement features and the leakage taxonomy; define the primary pre-delivery feature matrix; encode; design splits (saved to disk); decide imbalance strategy (default class weights, SMOTE only as ablation with recalibration). Deliverable: feature pipeline plus leakage report.

**Phase 3 — Baselines.** Logistic Regression, Decision Tree, Random Forest; full stratified evaluation including calibration; establish the honest performance floor and the calibration reference. Deliverable: baseline results, confusion matrices, permutation and SHAP importances.

**Phase 4 — Gradient Boosting plus Tuning.** XGBoost, LightGBM, CatBoost with Optuna; first race-stratified AUC and calibration tables; begin the fairness analysis. Deliverable: model comparison, Optuna study visualizations, stratified metrics.

**Phase 5 — Deep Learning.** FT-Transformer and/or TabNet with W&B tracking; attention interpretability; honest DL vs GBT comparison; optional TabPFN-2.5 experiment. Deliverable: DL report plus attention visualizations.

**Phase 6 — Ensemble and Model Selection.** OOF stacked meta-learner; select the best primary model on validation; recalibrate. Deliverable: final model artifact plus selection rationale.

**Phase 7 — Responsible AI.** Full Fairlearn and Aequitas audit; mitigation experiments with tradeoff tables; race-stratified SHAP; decomposition; Model Card and Datasheet. Deliverable: fairness audit plus transparency docs.

**Phase 8 — Deploy and Storytelling.** Streamlit app with guardrails; compile the final per-module notebooks from verified scripts; poster; demo script; repo polish. Deliverable: live app, notebooks, poster, video script, clean repo.

**Phase 9 — Final Judge Pass.** Independent Judge subagent reviews the whole pipeline end to end: every headline number recomputed and matched, every claim sourced, leakage controlled, calibration honest, ethics guardrails present, tests green, reproducible from scratch, no Claude attribution and no sensitive files committed. Only then is the project merge-ready.

---

## 11. Suggested Repository Structure

```
equibirth-ai/
  config.yaml
  requirements.txt / environment.yml
  Makefile
  README.md
  .gitignore                 # raw/interim data, models, secrets, private docs, checkpoints
  SPEC.md  DECISION_LOG.md  FINDINGS.md
  data/{raw,interim,processed,external}/   # gitignored; download scripts populate
  src/equibirth/
    ingest/      # download, parse (fixed-width, layout-driven), validate, data_dictionary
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

---

## 12. Tooling and MCP Usage (Use To The Fullest)

- **Research:** `WebSearch` and `WebFetch` for primary sources; `context7` (`resolve-library-id` then `query-docs`) for current library APIs before coding; the `firecrawl` skills for deeper scraping or structured extraction when a plain fetch is not enough; context-mode `ctx_fetch_and_index` and `ctx_search` to keep large fetched pages out of the working context.
- **Browser automation:** the **Playwright** plugin to reach dataset portals, run CDC WONDER queries, download files, and verify the app UI renders.
- **Memory and continuity:** context-mode `ctx_search` (timeline) on resume to recover prior decisions; `DECISION_LOG.md` and `FINDINGS.md` as the durable record.
- **Sequential reasoning:** `sequential-thinking` for the hard design and tradeoff calls (leakage taxonomy, decomposition method, mitigation choice).
- **Skills:** `superpowers:brainstorming` before any creative module, `superpowers:writing-plans`, `superpowers:test-driven-development`, `superpowers:systematic-debugging`, `superpowers:subagent-driven-development`, `superpowers:requesting-code-review`, `superpowers:verification-before-completion`. For the Streamlit UI, the frontend and design skills are available if a polished demo is wanted.
- **Heavy compute:** run analysis and aggregation through context-mode `ctx_execute` / `ctx_execute_file` when you want derived answers without pulling raw data into context. Remember those sandboxes do not persist files; write artifacts with the native Write/Edit tools.

---

## 13. Definition of Done (Judge Checklist)

A task or phase is merge-ready only when all of the following hold:
1. Every headline number in notebooks, report, app, and poster was recomputed by code on the real data and matches independently (Data/Stats Validator signed off).
2. Every external statistic has a fetched primary-source citation with a working link.
3. The leakage audit ran; the primary model uses only pre-delivery features; any leaky-model result is labeled as a leakage demonstration only.
4. Calibration is reported and honest; no uncaveated SMOTE; class weights and threshold tuning used by default.
5. Fairness metrics are computed overall and stratified, with confidence intervals; mitigation tradeoffs are shown, not hidden.
6. DL vs GBT comparison is honest (whichever wins).
7. Ethics guardrails present: race-as-social-construct framing, "not a clinical tool" disclaimer, causal humility language, no em dashes in prose.
8. Tests are green (unit, integration, e2e), CI passes, and the pipeline reproduces from a clean clone with one command.
9. No Claude attribution in any commit, PR, or repo artifact; no sensitive or private files committed; `.gitignore` verified.
10. The Judge subagent, with fresh context, independently confirms 1 through 9.

---

## 14. Reference List (Fetch-Verify Before Citing; Use Real Links In The Notebooks)

- CDC/NCHS, "Births: Provisional Data for 2024," VSRR No. 38: https://www.cdc.gov/nchs/data/vsrr/vsrr038.pdf
- CDC/NCHS, "Births: Final Data for 2023," NVSR 74(1): https://www.cdc.gov/nchs/data/nvsr/nvsr74/nvsr74-1.pdf ; https://www.ncbi.nlm.nih.gov/books/NBK618136/
- March of Dimes PeriStats and Report Card: https://www.marchofdimes.org/peristats/data ; https://www.axios.com/2024/11/21/march-of-dimes-pregnancy-maternal-health-infant-mortality
- NCHS Health E-Stat, Maternal Mortality 2023: https://www.cdc.gov/nchs/data/hestat/maternal-mortality/2023/Estat-maternal-mortality.pdf
- KFF, Racial Disparities in Maternal and Infant Health: https://www.kff.org/racial-equity-and-health-policy/racial-disparities-in-maternal-and-infant-health-current-status-and-key-issues/
- Commonwealth Fund, International Comparison (2024): https://www.commonwealthfund.org/publications/issue-briefs/2024/jun/insights-us-maternal-mortality-crisis-international-comparison
- SMM disparities: https://pubmed.ncbi.nlm.nih.gov/30303912/ ; https://pubmed.ncbi.nlm.nih.gov/27179441/ ; https://pubmed.ncbi.nlm.nih.gov/26283457/ ; preterm plus SMM link https://www.sciencedirect.com/science/article/abs/pii/S0002937823020306
- ML preterm review: https://www.mdpi.com/2079-9292/10/5/586 ; JMIR systematic review: https://medinform.jmir.org/2022/4/e33875
- Race-stratified MARS (PRAMS), AUC 0.754 to 0.765: https://link.springer.com/article/10.1186/s12884-024-06613-w
- Administrative-data limits (California): https://pubmed.ncbi.nlm.nih.gov/30236415/ ; singleton CDC study, CatBoost AUC 0.70: https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2024.1291196/full
- SMOTE harms calibration (JAMIA 2022): https://academic.oup.com/jamia/article/29/9/1525/6605096
- Trees vs DL on tabular (NeurIPS 2022): https://arxiv.org/abs/2207.08815
- TabPFN-2.5 tabular foundation model (2025): https://arxiv.org/abs/2511.08667 ; https://github.com/PriorLabs/TabPFN
- APNCU/Kotelchuck index: https://www.mchlibrary.org/databases/HSNRCPDFs/Overview_APCUIndex.pdf ; U-shape bias: https://www.sciencedirect.com/science/article/abs/pii/S0895435601004711
- Data: NBER Natality https://www.nber.org/research/data/vital-statistics-natality-birth-data ; 2024 User Guide https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/DVS/natality/UserGuide2024.pdf ; CDC WONDER https://wonder.cdc.gov/natality.html ; County Health Rankings https://www.countyhealthrankings.org/ ; NHANES (CDC)
- Tooling: Fairlearn https://fairlearn.org/ ; Aequitas http://aequitas.dssg.io/ ; SHAP, Optuna, rtdl (FT-Transformer), pytorch-tabnet (verify current docs via context7)

---

## 15. Why This Project Wins (Keep The Claims Honest)

The emotional and policy weight of maternal-health inequity stops a room. The data (millions of real U.S. birth records) is the national vital-statistics system, not a Kaggle toy. The equity question *is* the project, not an add-on. The work divides cleanly into owned modules. The DL benchmark and the responsible-AI audit are genuinely sophisticated. The demo is interactive and visceral. The strongest, most defensible version of this project does not over-claim predictive power. It demonstrates that individual prediction from administrative data is modest, that the racial disparity is large and only partly explained by measured factors, that naive modeling choices (SMOTE, leaky features) can silently mislead, and that careful, calibrated, transparently-audited ML can still produce actionable population-level and policy-level insight. That honesty, paired with rigor, is what will impress responsible-AI judges most.

---

*End of plan. This document is a hypothesis to be tested against the real data and the live literature, not a script to transcribe. Verify, correct, log, and let the evidence reshape the plan. No em dashes in any prose you write. No Claude attribution in the repo.*
