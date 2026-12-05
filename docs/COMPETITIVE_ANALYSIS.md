# Competitive Analysis: Existing 30-Day ICU Readmission Solutions & How Our System Improves Upon Them

## 1. Existing Apps, Websites & Open-Source Projects

1. **`MiPy-MIMIC-IV-Benchmarking-Framework` (`andisheh-partovi`, GitHub)**
   - **Focus:** Open-source Python benchmarking pipeline for MIMIC-IV hospital and ICU readmission prediction.
   - **Technologies:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `tensorflow`/`keras`, `shap`, `matplotlib`/`seaborn`.
   - **Limitations:** Heavy RAM usage loading massive CSVs in `pandas`, tabular-only (no clinical NLP), no interactive clinician dashboard, no probability calibration.

2. **`PKU-AICare/mimic_preprocessor` (GitHub)**
   - **Focus:** Standardized EHR preprocessing toolkit for MIMIC-III/IV producing Parquet datasets and binary readmission labels.
   - **Technologies:** Python, Parquet serialization, vectorized table alignment.
   - **Limitations:** Preprocessing-only (no end-to-end modeling, calibration, SHAP, or clinical dashboard).

3. **UC Berkeley MIDS Capstone (`natasha-flowers/icu_outcomes_capstone`)**
   - **Focus:** Academic ML benchmark predicting 48-hour ICU readmission and mortality across MIMIC-IV and eICU.
   - **Technologies:** `XGBoost`, `CatBoost`, `TabNet`, `Random Forest`, `Logistic Regression`, `SHAP`, static web docs.
   - **Limitations:** Targets 48-hour bounce-back rather than 30-day readmission, tabular-only (misses unstructured discharge notes), no interactive live risk dashboard.

4. **`ClinicalBERT` & NLP Readmission Repos (`Huang et al.`, `nwams/ClinicalBERT-...`)**
   - **Focus:** Transformer-based NLP models predicting 30-day readmission from ICU/discharge notes.
   - **Technologies:** PyTorch, HuggingFace Transformers (`Bio_ClinicalBERT`), 512-token truncation.
   - **Limitations:** Text-only (ignores quantitative lab trajectories and vital trends), relies on attention weights rather than faithful SHAP attributions, often uncalibrated.

5. **Point-of-Care Clinical Calculators — MDCalc (`LACE Index`, `HOSPITAL Score`, `SWIFT`, `SOFA`, `SAPS-II`)**
   - **Focus:** Widely used web/mobile clinical risk calculators.
   - **Technologies:** Deterministic HTML/JS additive point-scoring forms with manual data entry.
   - **Limitations:** Static linear point cutoffs (~0.61 AUROC for LACE+), SOFA/SAPS-II predict mortality from the first 24h rather than discharge readiness, zero NLP integration.

6. **Proprietary EHR Tools (`Epic Risk of Unplanned Readmission`) & Community Streamlit Demos**
   - **Focus:** Production EHR-embedded readmission scoring and lightweight Streamlit prototypes.
   - **Technologies:** Proprietary tabular EHR models (Epic) or basic `scikit-learn`/`joblib` Streamlit wrappers.
   - **Limitations:** Epic is an unexplainable black box requiring manual local recalibration; community Streamlit demos lack reproducible SQL cohort extraction, multimodal NLP fusion, and calibration verification.

---

## 2. How Our Proposed System Proceeds in a Better Way

Our stack (**DuckDB SQL + Bio_ClinicalBERT/TF-IDF + Calibrated XGBoost/LightGBM + SHAP + Streamlit/Plotly**) directly addresses every gap above:

1. **Out-of-Core Reproducible SQL Cohorting (`DuckDB`):** Queries compressed MIMIC-IV `.csv.gz` tables directly with vectorized SQL without OOM bottlenecks, enforcing leakage-free 30-day readmission labels and excluding in-hospital mortality competing risks.
2. **True Multimodal Fusion (`Bio_ClinicalBERT + TF-IDF + Structured SQL`):** Combines quantitative vital/lab statistics (mean, min, max, last, std, shock index, comorbidity count) with dense `Bio_ClinicalBERT` embeddings and sparse clinical `TF-IDF` n-grams, capturing both physiological instability and clinician-documented discharge barriers.
3. **Class-Imbalance Tuning & Probability Calibration:** Uses stratified K-fold cross-validation, hyperparameter tuning, class-imbalance weighting, and post-hoc calibration (`CalibratedClassifierCV`) evaluated via **AUROC, AUPRC, Recall @ High Risk, and Brier Score**.
4. **Unified Multimodal Explainability (`SHAP`):** Provides exact `TreeSHAP` / `LinearSHAP` patient-level attributions across both structured EHR drivers and clinical text features, eliminating black-box alert fatigue.
5. **Clinician-Ready Interactive Dashboard (`Streamlit + Plotly`):** Surfaces calibrated risk tiers (High / Medium / Low), model benchmark comparisons, per-patient SHAP waterfall drivers, clinical note risk highlights, and actionable discharge guidance.
