# Presentation Alignment & Updates (`30_Day_ICU_Readmission_MIMIC_IV.pptx`)

This implementation strictly adheres to the technologies, architecture, and class design specified in `30_Day_ICU_Readmission_MIMIC_IV.pptx`.

## Technologies Used (100% Aligned with Slide 10)
- **Language:** Python 3.11
- **SQL Engine:** DuckDB (out-of-core SQL queries over compressed MIMIC-IV `.csv.gz` tables)
- **Clinical NLP:** HuggingFace `transformers` (`emilyalsentzer/Bio_ClinicalBERT`), `torch`, and `scikit-learn` TF-IDF + TruncatedSVD
- **ML & Data Libraries:** `pandas`, `numpy`, `scikit-learn` (StratifiedKFold, GridSearchCV, CalibratedClassifierCV, SelectKBest, LogisticRegression, VotingClassifier), `xgboost`, `lightgbm`, `shap`
- **Dashboard Framework:** `streamlit` + `plotly`

## Recommended Additions to Slide 10 / Slide 15 (Development Lifecycle & Dataset)
1. **Dataset Access (Slide 10):** Added **PhysioNet MIMIC-IV Clinical Database Demo v2.2** (`100` patients, `120` surviving adult ICU stays) so the full SQL-to-NLP-to-ML pipeline runs reproducibly without requiring restricted PhysioNet DUA credentials, while remaining 100% schema-compatible with full credentialed MIMIC-IV + MIMIC-IV-Note (`discharge.csv.gz`).
2. **CI/CD & Testing (SDLC Addition):** Added `pytest` unit/integration tests (`tests/`) and GitHub Actions workflows (`.github/workflows/ci.yml`, `.github/workflows/cd-model-eval.yml`) to automate verification across phases.
3. **Training & Accuracy Enhancements:** Added `SelectKBest` feature filtering, `StratifiedKFold` hyperparameter tuning, class-imbalance weighting (`scale_pos_weight` / `class_weight="balanced"`), soft-voting multimodal fusion, and Platt (`sigmoid`) probability calibration.
