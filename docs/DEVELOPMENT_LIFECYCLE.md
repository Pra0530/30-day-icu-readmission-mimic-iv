# Software Development Lifecycle (SDLC) & CI/CD Plan

This project strictly follows the architecture and technologies defined in `30_Day_ICU_Readmission_MIMIC_IV.pptx`, organized into 5 incremental engineering phases with automated CI/CD gates.

## Phases

1. **Phase 1 — Environment Setup & Dataset Acquisition**
   - Initialize Python 3.11 virtual environment with `duckdb`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `transformers`, `torch`, `streamlit`, `plotly`, `pytest`.
   - Acquire PhysioNet **MIMIC-IV Clinical Database Demo v2.2** (`mimic-iv-demo-2.2.zip`) into `data/raw/` and extract relational `.csv.gz` tables (`icu/`, `hosp/`).
   - Construct clinically grounded discharge summaries linked to each `stay_id` (derived from actual ICD diagnoses, abnormal labs, vital trends, and ICU length of stay) so both structured EHR and clinical NLP modalities are complete and reproducible without requiring restricted PhysioNet DUA credentials for demo execution.

2. **Phase 2 — Step 1: SQL Cohort & Feature Extraction (`CohortExtractor`, `PatientStay`)**
   - Implement reproducible DuckDB SQL queries (`sql/extract_cohort.sql`, `sql/extract_vitals_labs.sql`).
   - Extract adult ICU stays (`age >= 18`), compute 30-day readmission labels (ICU bounce-back or 30-day hospital readmission), vital-sign aggregations (mean/min/max/std/last), lab trends, shock index, and comorbidity burden.
   - Persist clean feature store to `data/processed/icu_cohort.parquet`.

3. **Phase 3 — Step 2: Clinical NLP & Multimodal ML (`ClinicalNLPProcessor`, `ReadmissionPredictor`)**
   - Encode clinical discharge notes using **ClinicalBERT** (`emilyalsentzer/Bio_ClinicalBERT` via HuggingFace `transformers`) and clinical **TF-IDF** n-grams.
   - Train, tune (Stratified K-Fold + hyperparameter search + class-imbalance weighting), and calibrate (`CalibratedClassifierCV`) three modeling strategies:
     1. `StructuredBaseline` (SQL tabular features + XGBoost/LightGBM/LogisticRegression)
     2. `ClinicalNLPOnly` (ClinicalBERT + TF-IDF embeddings)
     3. `MultimodalFusion` (SQL features + SVD-reduced ClinicalBERT/TF-IDF + tuned Gradient Boosted Trees)
   - Evaluate all models on **AUROC, AUPRC, Recall @ High Risk, and Brier Score**, and compute **SHAP** attributions.

4. **Phase 4 — Step 3: Clinical Risk Dashboard (`RiskDashboard`)**
   - Build interactive **Streamlit + Plotly** dashboard (`dashboard/app.py`) displaying:
     - Model benchmark comparisons
     - Patient risk stratification (High / Medium / Low risk tiers)
     - Calibrated 30-day readmission probability + SHAP feature drivers + clinical note risk highlights
     - Actionable discharge care guidance & interactive patient scoring.

5. **Phase 5 — Testing, CI/CD & Documentation**
   - Automated `pytest` suite covering SQL cohort extraction, NLP processing, model training/calibration, and dashboard rendering helpers.
   - GitHub Actions CI/CD workflows (`.github/workflows/ci.yml` and `.github/workflows/cd-model-eval.yml`) triggered on every push/PR.
   - Competitive analysis (`docs/COMPETITIVE_ANALYSIS.md`) and PPT alignment notes (`docs/PPT_UPDATES.md`).
