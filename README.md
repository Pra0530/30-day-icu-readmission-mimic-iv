# 30-Day ICU Readmission Prediction on MIMIC-IV

Multimodal clinical risk prediction pipeline combining **DuckDB SQL** structured EHR extraction with **Bio_ClinicalBERT / TF-IDF** clinical NLP representations, **Calibrated XGBoost / LightGBM / LogisticRegression** models, **SHAP** explainability, and an interactive **Streamlit + Plotly** clinical risk dashboard.

## Architecture (3-Step Pipeline)

1. **Step 1 — Extract (`sql/`, `src/cohort_extractor.py`):**
   - Queries PhysioNet **MIMIC-IV Clinical Database Demo v2.2** (`.csv.gz` tables) via DuckDB without loading raw tables into RAM.
   - Extracts adult ICU stays (`age >= 18`), excludes in-hospital mortality, computes leakage-free 30-day ICU/hospital readmission labels, aggregates vital signs & lab trajectories, and links clinical discharge summaries.
2. **Step 2 — Engineer & Model (`src/nlp_processor.py`, `src/models.py`, `src/run_pipeline.py`):**
   - Encodes discharge summaries using `emilyalsentzer/Bio_ClinicalBERT` + clinical `TF-IDF` + `TruncatedSVD`.
   - Trains, tunes (`GridSearchCV` + `StratifiedKFold`), and calibrates (`CalibratedClassifierCV`) three strategies:
     - `StructuredBaseline`
     - `ClinicalNLPOnly`
     - `MultimodalFusion`
   - Evaluates on **AUROC, AUPRC, Recall @ High Risk, and Brier Score**, and computes **SHAP** attributions.
3. **Step 3 — Deploy & Explain (`dashboard/app.py`):**
   - Interactive Streamlit + Plotly Clinical Risk Dashboard with High/Medium/Low risk stratification, per-patient SHAP explanations, clinical note risk phrase highlighting, model benchmark charts, and a live risk simulator.

## Quickstart

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Run end-to-end pipeline (SQL -> Bio_ClinicalBERT + TF-IDF -> Tuned ML -> SHAP)
PYTHONPATH=. python -m src.run_pipeline

# 3. Launch Clinical Risk Dashboard
PYTHONPATH=. streamlit run dashboard/app.py

# 4. Run CI test suite
PYTHONPATH=. pytest -v
```

## Documentation
- [Development Lifecycle & CI/CD](docs/DEVELOPMENT_LIFECYCLE.md)
- [Competitive Analysis](docs/COMPETITIVE_ANALYSIS.md)
- [Presentation Alignment & Updates](docs/PPT_UPDATES.md)
