Here is the draft project idea for which you have to do research, perfect, and write the whole detailed plan for:
Problem Statement & Validated Statistics
In 2023, 10.41% of all US births were preterm — meaning nearly 1 in every 10 babies is born before 37 completed weeks of gestation. That is 374,000 babies per year.
As of 2023, Black women are more than three times as likely as White women to experience a pregnancy-related death (49.4 vs. 14.9 per 100,000 live births). The preterm birth racial gap compounds this: Black infants are born preterm at a rate of approximately 14–15%, compared to 9.1% for White infants — a disparity that persists across education, income, and socioeconomic status.
A majority — over 80% — of maternal deaths in the United States are preventable. The US has 22.3 deaths per 100,000 live births, compared to 0 in Norway, 3.5 in Germany, and 8.4 in Canada. JMIR
The CDC uses a list of 21 indicators and corresponding ICD-10-CM codes from administrative hospital discharge data to identify delivery hospitalizations with severe maternal morbidity. A recent study found that the prevalence of SMM increased from 146.8 to 179.8 per 10,000 discharges between 2008 and 2021, translating to over 50,000 SMM cases annually in the US. MDPI
Non-Hispanic Black women face a substantially higher risk of experiencing severe maternal morbidity compared to non-Hispanic White women, with a relative risk of 2.03. PubMed Central
Business / research questions this project answers:
Can we predict preterm birth from maternal demographics, behavioral, and healthcare access features with sufficient accuracy to be clinically useful?
Which features are the strongest predictors — and do those predictors differ across racial/ethnic groups?
Do our models perform equitably across race, income, and education levels? Or do they systematically underserve Black and low-income mothers?
Where are the largest prediction gaps, and what policy-level interventions could close them?
How much of the racial disparity in preterm birth is explained by socioeconomic factors vs. factors that suggest structural racism in healthcare access?
Part IV — Dataset Deep Dive
This project uses three freely available, no-credentials-required datasets that can be combined for maximum signal.
Dataset 1 — Primary: CDC NCHS Natality Public Use Files (2018–2022)
The vital statistics Natality file is based on information derived from birth certificates and includes information for all births occurring in the United States. Statistics cover natality from 1995 to 2024, with live births recorded in the United States and available through CDC WONDER Online Database. CDCcdc
Scale: ~3.6 million records per year × 5 years = ~18 million individual birth records
Access: Free download from NBER and CDC NCHS
Format: Fixed-width ASCII (convertible to CSV/Parquet in minutes with Python)
IRB: Not required — these are de-identified public use vital statistics files
Key features available:
Feature GroupVariablesMaternal demographicsAge, race/ethnicity (6+ categories), education (4 levels), marital status, nativity (US-born or not)Healthcare accessMonth prenatal care began, number of prenatal visits, adequacy of prenatal care index (Kotelchuck)Medical historyPre-pregnancy diabetes, gestational diabetes, pre-existing hypertension, pregnancy-associated hypertension, eclampsia, previous preterm birth, previous C-sectionLifestyleTobacco use before/during pregnancy, BMI pre-pregnancySocial determinantsWIC participation, principal payment source (Medicaid, private, self-pay, etc.)Pregnancy characteristicsPlurality (singleton/twins/triplets), birth order (parity)Target variableGestational age at delivery → preterm = < 37 weeks
Why this is better than Kaggle maternal datasets: The popular UCI/Kaggle Maternal Health Risk dataset has 1,014 records and 7 features from IoT sensors in Bangladesh. This dataset has 18 million US records with 30+ features. There is no comparison.
Dataset 2 — Secondary: NHANES (National Health and Nutrition Examination Survey) 2017–2020
Scale: ~15,000 participants per cycle, continuous cross-sectional nationally representative survey
Access: Free from CDC NHANES
Use case: Enrichment and external validation — NHANES includes biomarkers (blood pressure, HbA1c, BMI distributions) stratified by race/income that are not in birth records. Use for additional EDA, context, and validating racial disparity findings.
Dataset 3 — Tertiary: County Health Rankings & Roadmaps (Robert Wood Johnson Foundation)
Scale: All 3,143 US counties, annually updated
Access: Free download from countyhealthrankings.org
Use case: State-level social determinants (food insecurity rates, uninsured rates, housing instability, social association rates) to contextualize the preterm birth predictions at an aggregate level. Since Natality public use files suppress county-level identifiers, this layer is used for policy analysis and visualization, not row-level feature merging.
Part V — # Architecture
Data ingestion layer
CDC Natality 2018–22
18M records
NHANES 2017–20
Biomarkers + SDoH
County Health Rankings
State-level SDoH
CDC WONDER
Aggregate stats
# engineering + preprocessing
Imputation
Encoding (OHE)
SMOTE oversampling
Stratified split
Feature selection
# Model suite (supervised ML + prompting)
Classical baselines
Logistic Reg
Random Forest
Decision Tree
Gradient boosting
XGBoost
LightGBM
CatBoost
Deep learning (DL)
TabTransformer (attention)
FT-Transformer (NeurIPS ’22)
MLP Neural Network
Stacked ensemble
meta-learner
# Responsible AI layer
SHAP explainability
Global + local
Fairness audit
Aequitas / FairLearn
Bias mitigation
Reweighting + calib.
Model Card
Datasheets
Equalized Odds check
# Streamlit app — symposium demo
Risk calculator
SHAP waterfall plot
Equity dashboard
What-if scenario analysis
Part VI — Feature Engineering Deep Dive
This is where the project separates from basic tutorials. The raw CDC Natality file has 250+ coded columns — your team's job is to make them ML-ready.
Target Variable Construction:
The primary target is binary: preterm = 1 if gestational age (obstetric estimate) < 37 completed weeks, else preterm = 0. This gives a natural class imbalance of roughly 10:90 — which you will address with class-weight balancing, SMOTE on the training set only, and evaluation using AUC-ROC (not accuracy, which would be misleading).
Secondary Target (multi-class): For richer modeling, you can define four classes: extreme preterm (<28 wks), very preterm (28–31 wks), moderate/late preterm (32–36 wks), term (37+). This shows ML sophistication and enables more granular policy analysis.
Key engineered features to create:
Prenatal care adequacy index (Kotelchuck): Combine number of visits and timing of first visit into an adequacy score (inadequate / intermediate / adequate / adequate plus). This is more informative than either feature alone and is standard in maternal health epidemiology.
Risk score composite: Combine binary medical risk indicators (hypertension + diabetes + previous preterm) into an additive risk count feature. Models can pick this up as a nonlinear threshold.
Age bracket encoding: Group maternal age into clinical brackets (under 20, 20-24, 25-29, 30-34, 35-39, 40+) since the relationship with preterm birth is non-linear — it increases at both the young and older extremes.
Race-education interaction: Create a cross-feature that captures intersectional identity — important because the racial disparity in preterm birth is not fully explained by education alone.
Insurance adequacy indicator: Simplify payment source into a binary adequate-coverage feature (private insurance + Medicaid with full coverage vs. uninsured/self-pay).
Handling the 18 million records efficiently:
Load with Pandas chunking or Dask for memory efficiency. Filter to singleton births for your main analysis (reduces noise). Use a stratified sample of 500K–2M records for model development, and validate on the held-out rest. This is itself a sophisticated data engineering demonstration.
Part VII — The Model Suite
Your instructor's guidance is clear: deep learning is preferred. Here is how you satisfy it impressively.
Baseline models (weeks 3–4):
Logistic Regression is not optional — it is the clinical standard. Publishing a logistic regression baseline shows methodological rigor. Use sklearn.linear_model.LogisticRegression with L2 regularization and class_weight='balanced'.
Random Forest gives you built-in feature importance via Gini impurity. Use n_estimators=500, max_depth=None, min_samples_leaf=10.
High-performance models (weeks 5–6):
XGBoost and LightGBM are industry-standard. Your team should train both, compare AUC-ROC curves, and use hyperparameter tuning (Optuna for Bayesian optimization — more impressive than GridSearchCV). Key hyperparameters: learning_rate, max_depth, scale_pos_weight for class imbalance, subsample, colsample_bytree.
Deep learning (weeks 7–8) — this is your differentiator:
Implement the FT-Transformer (Feature Tokenizer Transformer), introduced at NeurIPS 2022. This is a pure-attention architecture for tabular data from Yandex Research. Each feature is embedded into a token, then processed by standard transformer blocks — the same architecture as BERT, applied to birth record features instead of words. This is genuinely state-of-the-art for tabular data and almost no undergrad teams implement it. The PyTorch implementation is available via rtdl (Revisiting Deep Learning Models for Tabular Data library).
Alternatively, TabNet from Google Brain is easier to implement (PyTorch-TabNet package) and produces built-in attention maps that serve as their own explainability tool.
Key evaluation metrics: AUC-ROC (primary), AUC-PR (precision-recall, more informative with class imbalance), F1-score, sensitivity, specificity, Brier score (calibration). Evaluate per model on the overall test set AND stratified by race/ethnicity — this is the fairness pivot that makes the project more than just a classification exercise.
Stacked ensemble (week 8–9): Use a meta-learner (Logistic Regression trained on out-of-fold predictions from XGBoost + LightGBM + FT-Transformer). This technique is used in Kaggle Grandmaster solutions and is very impressive when explained properly.
Part VIII — Responsible AI Framework (This Is What Makes It Win at AI4ALL)
AI4ALL's core mission is responsible AI. This layer is not an afterthought — it should be the organizing narrative of your project.
Fairness metrics to compute for each model:
Demographic Parity Difference: The difference in positive prediction rates between Black and White mothers. Should ideally be near 0.
Equal Opportunity Difference: The difference in true positive rates (sensitivity) between racial groups. If the model has 80% sensitivity for White mothers and 65% for Black mothers, it is missing more actual preterm cases in Black mothers — a directly harmful disparity.
Disparate Impact Ratio: The ratio of positive prediction rates (Black / White). Values below 0.8 trigger the "four-fifths rule" from US employment law, widely adopted in AI fairness.
Calibration by group: Does a predicted risk of 30% correspond to 30% actual preterm birth rate — equally across all racial groups? Use reliability diagrams (calibration curves) stratified by race. Miscalibration means the model's risk scores are not clinically trustworthy for the miscalibrated group.
Tools: Implement with Aequitas (University of Chicago bias auditing library) and FairLearn (Microsoft). Both produce formatted reports that are excellent in poster presentations.
Bias mitigation strategies to attempt:
Preprocessing: Reweighting — assign higher training weights to underrepresented Black mothers with preterm births so the model "sees" them more during learning.
Inprocessing: Adversarial Debiasing — train a secondary adversary network that tries to predict race from model outputs, penalizing the primary model for being predictable by race.
Postprocessing: Threshold optimization — use FairLearn.ThresholdOptimizer to find race-specific classification thresholds that equalize opportunity. This is simple, transparent, and highly effective.
SHAP Analysis — the explainability layer:
Compute global SHAP values for the best model. Then produce race-stratified SHAP beeswarm plots: one for Black mothers, one for White mothers, one for Hispanic mothers. Compare the feature importance orderings. If "prenatal care adequacy" is the top predictor for White mothers but "previous preterm birth" is the top predictor for Black mothers, that is a finding — it suggests Black mothers face structural healthcare barriers that prevent early intervention, while White mothers are more likely to receive care that catches emerging risks.
This type of stratified SHAP analysis is publishable-level methodology for an undergraduate project.
Model Card and Datasheet: Produce a 2-page Model Card (following Google Research's template) documenting intended use, training data, evaluation results by demographic group, known limitations, and ethical considerations. This directly addresses AI4ALL's transparency requirement and will impress any judge familiar with Responsible AI practice.
Data Engineer: Downloads and parses CDC Natality public use files (all 5 years), writes a reproducible data pipeline (Pandas/Dask), handles imputation strategy, produces the cleaned and encoded feature matrix. Deliverable: data_pipeline.py + EDA notebook with 15+ visualizations. Classical ML Engineer: Implements Logistic Regression, Random Forest, Decision Tree. Runs hyperparameter search (GridSearchCV → Optuna). Produces model comparison table. Writes the baseline results section of the final report. Deliverable: classical_models.py + evaluation dashboard. Gradient Boosting + Ensemble Engineer: Owns XGBoost, LightGBM, CatBoost. Implements Optuna Bayesian hyperparameter tuning. Builds the stacked ensemble meta-learner. Writes the model architecture justification. Deliverable: boosting_models.py + Optuna study visualizations. Deep Learning Engineer: Implements FT-Transformer or TabNet. Manages training loop (PyTorch or PyTorch Lightning), learning rate scheduler, early stopping, batch normalization. Produces attention weight visualizations. Deliverable: dl_model.py + training curve analysis. Responsible AI + Visualization / Deployment: Runs Aequitas and FairLearn audits. Produces SHAP beeswarm plots (global + race-stratified). Writes Model Card. Builds Streamlit app. Designs the symposium poster. Deliverable: fairness_audit.py + app.py + poster PDF.
Read 5 key papers on preterm birth prediction ML (Kaggle notebooks, JMIR, PLOS ONE). Download CDC Natality files for 2018, 2019, 2020, 2021, 2022. Write the data parser. Produce comprehensive EDA: preterm birth rates by race/ethnicity, by prenatal care adequacy, by payment source, by state. Create the target variable. Identify missing value patterns. GitHub repo + README.md initialized. Deliverable: EDA notebook with 20+ plots, data dictionary.
Preprocessing and Baseline. Finalize feature engineering (see Part VI). Implement SMOTE on training set only. Train Logistic Regression and Random Forest. Evaluate with AUC-ROC, AUC-PR, F1, sensitivity/specificity. Compute confusion matrices. Establish the performance ceiling of "naive" models. Deliverable: Baseline model results notebook, confusion matrices, feature importance plots.
Advanced ML. Train XGBoost and LightGBM. Run Optuna hyperparameter optimization (100+ trials for each). Compare models on hold-out test set. Produce stratified AUC results by race/ethnicity for the first time — this is when your fairness analysis begins. Start drafting poster narrative. Deliverable: Model comparison table, Optuna study visualizations, race-stratified AUC table.
Deep Learning. Implement FT-Transformer or TabNet. Set up PyTorch training loop with wandb experiment tracking. Train with learning rate warmup and cosine annealing. Compare DL model against XGBoost baseline. Extract attention weights from FT-Transformer to interpret which features the model attends to. Deliverable: DL training report, attention weight visualization, DL vs XGBoost comparison.
Responsible AI.  Run full Aequitas fairness audit. Generate race-stratified SHAP beeswarm plots. Implement threshold optimization using FairLearn for equalized opportunity. Write Model Card. Deliverable: Fairness audit report, SHAP plots, Model Card PDF.
Polish and Deploy. Complete Streamlit app. Record 3-minute demo video. Finalize poster. Rehearse presentation. Push everything to clean public GitHub repo. Deliverable: Live Streamlit app, symposium poster, presentation slides, GitHub repo.
Advanced "Wow" Features to Differentiate Further
These go beyond the core project and can be added if the team moves fast on any module:
Multi-class preterm severity prediction: Train the model not just as binary (preterm/term) but as a 4-class problem (extreme, very, moderate/late preterm, term). Use softmax output and multiclass AUC. This is more clinically useful and more technically impressive.
SHAP dependence plots for policy recommendations: Create partial dependence plots for prenatal_care_adequacy broken out by race. Show that "adequate prenatal care" reduces preterm risk by 40% for White mothers but only 25% for Black mothers — because Black mothers face barriers to care quality even when care is technically "adequate." This is a publishable sociological finding.
County-level aggregation and visualization: Aggregate CDC WONDER data (separate query tool from the individual record files) to produce state-level maps of preterm birth rates and racial gaps. Build a choropleth map in Streamlit using Plotly. This is visually stunning for the symposium.
What-if counterfactual analysis: In the Streamlit app, build a slider-based "what if" panel: "If this patient had received prenatal care in the first trimester instead of the second, how much would her risk decrease?" Use SHAP-based counterfactuals (Alibi library) to answer this. This turns the model from a passive predictor into an interactive clinical decision support tool.
Intersectionality analysis: Compute preterm birth rates and model performance for intersectional groups: Black + Medicaid + no high school diploma + tobacco use vs. White + private insurance + college degree + no tobacco. Show that the risk gap for the most disadvantaged intersectional group is far larger than any single demographic factor alone.
Calibration curves: Most students don't do this. A calibration curve (reliability diagram) shows whether the model's predicted probability matches observed probability. If the model says 30% risk, do 30% of that group actually deliver preterm? Models that are poorly calibrated are not clinically useful. Showing that your model IS well-calibrated (especially across racial groups after threshold tuning) is a mark of professional rigor.
Full Technology Stack
Languages: Python 3.11+
Data engineering: Pandas, Dask (for 18M rows), NumPy, pyyaml for config files
ML: scikit-learn, XGBoost, LightGBM, CatBoost, Optuna (hyperparameter optimization), imbalanced-learn (SMOTE)
Deep learning: PyTorch, PyTorch Lightning, rtdl (FT-Transformer) or pytorch-tabnet
Explainability: SHAP, LIME, Alibi (counterfactuals)
Fairness: Aequitas (University of Chicago), FairLearn (Microsoft)
Visualization: Matplotlib, Seaborn, Plotly, Plotly Express
Deployment: Streamlit (localhost demo; free cloud deploy at streamlit.io)
Experiment tracking: Weights & Biases (wandb) — free for students — shows professional ML workflow
Version control: Git + GitHub with proper branching (one branch per team member per feature)
Documentation: Jupyter notebooks + Sphinx or MkDocs for project website
Why This Project Wins
Let me be direct about why this beats every alternative:
The stats stop people cold. "Black women are 3.4× more likely to die from pregnancy-related causes than White women" and "1 in 10 US babies is born preterm" are statistics that silence a room. Alzheimer's detection and chest X-ray classification don't have the same emotional weight in a symposium setting.
It is novel for AI4ALL. Reviewing all listed past projects: melanoma (skin CV), stock volatility (finance), credit scoring (tabular), oil spills (environment CV), energy use (tabular), NBA prediction (tabular). Nobody has done preterm birth + racial equity analysis. You own this space.
The data is extraordinary. 18 million real US birth records. This is not a dataset you found on Kaggle. This is the national vital statistics system — the same data the CDC uses for health policy. Saying "we analyzed 18 million birth records" in a job interview is a different statement than "we used the MNIST dataset."
The equity angle is authentic, not performative. This is not a project that adds a fairness checkbox at the end. Racial equity in maternal health IS the project. The entire structure — feature selection, model evaluation, SHAP stratification, threshold optimization — flows from the equity question. Judges from companies like Google and NVIDIA, who are actively building responsible AI frameworks, will recognize this.
The team can divide and own cleanly. 5 people, 5 distinct modules, 5 clear deliverables. No one is blocked waiting for someone else. This is how production ML teams actually work.
The DL component is genuinely impressive. FT-Transformer is state-of-the-art for tabular data as of 2022, from a top-tier venue (NeurIPS). Most students implement Dense(64, relu) and call it deep learning. You will implement a transformer with self-attention applied to healthcare feature tokens. That is the real thing.
The demo is interactive and visceral. Changing an insurance type and watching the risk score drop in real time is more persuasive than showing a confusion matrix. Judges can touch it, break it, explore it. That is a portfolio piece.
The policy implications are actionable. You are not just predicting an outcome — you are quantifying exactly how much of the racial disparity in preterm birth is attributable to healthcare access differences, and how much remains unexplained (suggesting structural racism). That is a finding that could inform Medicaid policy, prenatal care programs, and hospital protocols. You can say that out loud at the symposium.