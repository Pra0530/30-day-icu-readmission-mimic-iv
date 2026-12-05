"""End-to-End Pipeline: Step 1 (SQL) -> Step 2 (NLP + ML) -> Step 3 (Artifacts for Dashboard)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.cohort_extractor import CohortExtractor
from src.models import ClinicalNLPOnly, MultimodalFusion, StructuredBaseline
from src.nlp_processor import ClinicalNLPProcessor

STRUCTURED_FEATURE_COLS = [
    "age",
    "icu_los_days",
    "hosp_los_days",
    "prior_icu_stays",
    "diagnosis_count",
    "hr_mean",
    "hr_min",
    "hr_max",
    "hr_last",
    "hr_range",
    "sbp_mean",
    "sbp_min",
    "sbp_last",
    "mbp_mean",
    "mbp_min",
    "rr_mean",
    "rr_max",
    "rr_last",
    "spo2_mean",
    "spo2_min",
    "spo2_last",
    "spo2_drop",
    "temp_c_mean",
    "temp_c_max",
    "lactate_max",
    "lactate_last",
    "creatinine_max",
    "creatinine_last",
    "wbc_mean",
    "wbc_max",
    "hemoglobin_min",
    "hemoglobin_last",
    "platelets_min",
    "bun_max",
    "sodium_mean",
    "potassium_max",
    "glucose_mean",
    "bicarbonate_min",
    "shock_index_mean",
    "shock_index_last",
    "aki_flag",
    "hyperlactatemia_flag",
    "anemia_flag",
    "leukocytosis_flag",
    "prolonged_icu_flag",
]


def assign_risk_tier(prob: float) -> str:
    """Map calibrated 30-day readmission probability to clinical risk tier."""
    if prob >= 0.30:
        return "HIGH RISK"
    if prob >= 0.15:
        return "MEDIUM RISK"
    return "LOW RISK"


def run_pipeline(
    data_dir: str | Path = "data/raw/mimic-iv-clinical-database-demo-2.2",
    processed_dir: str | Path = "data/processed",
    models_dir: str | Path = "models",
    use_bert: bool = True,
) -> dict[str, dict[str, float]]:
    """Execute the full MIMIC-IV SQL -> NLP -> ML -> SHAP pipeline and save artifacts."""
    processed_path = Path(processed_dir)
    models_path = Path(models_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    models_path.mkdir(parents=True, exist_ok=True)

    # Step 1: SQL Cohort & Feature Extraction
    extractor = CohortExtractor(data_dir=data_dir)
    df = extractor.extract_vitals_labs()
    df.to_parquet(processed_path / "icu_cohort.parquet", index=False)

    # Encode gender as numeric feature
    df["gender_male"] = (df["gender"].astype(str).str.upper() == "M").astype(float)
    struct_cols = ["gender_male"] + STRUCTURED_FEATURE_COLS
    X_struct = df[struct_cols].copy()
    y = df["readmitted_30d"].to_numpy(dtype=int)

    # Step 2a: Clinical NLP Encoding
    nlp = ClinicalNLPProcessor()
    X_nlp, nlp_cols = nlp.fit_transform(df["discharge_note"].tolist(), use_bert=use_bert)

    # Step 2b: Fused Feature Matrix
    X_multi = np.hstack([X_struct.to_numpy(dtype=float), X_nlp])
    multi_cols = struct_cols + nlp_cols

    # Step 2c: Train, Tune, Calibrate, and Cross-Validate All 3 Strategies
    models = {
        "StructuredBaseline": (StructuredBaseline(), X_struct.to_numpy(dtype=float), struct_cols),
        "ClinicalNLPOnly": (ClinicalNLPOnly(), X_nlp, nlp_cols),
        "MultimodalFusion": (MultimodalFusion(), X_multi, multi_cols),
    }

    metrics_summary: dict[str, dict[str, float]] = {}
    oof_predictions: dict[str, np.ndarray] = {}

    for name, (model, X_mat, cols) in models.items():
        model.feature_names = cols
        oof_probs, oof_metrics = model.cross_validate_oof(X_mat, y, n_splits=5)
        model.fit(X_mat, y, feature_names=cols)
        metrics_summary[name] = oof_metrics.to_dict()
        oof_predictions[name] = oof_probs
        joblib.dump(model, models_path / f"{name}.joblib")

    joblib.dump(nlp, models_path / "nlp_processor.joblib")

    # Step 2d: SHAP Attributions for MultimodalFusion
    multi_model = models["MultimodalFusion"][0]
    shap_values = multi_model.explain_shap(X_multi)

    # Build patient-level predictions & top SHAP drivers for the Dashboard
    records = []
    for idx, row in df.iterrows():
        prob = float(oof_predictions["MultimodalFusion"][idx])
        row_shap = shap_values[idx]
        top_idx = np.argsort(np.abs(row_shap))[::-1][:6]
        top_drivers = [
            {
                "feature": multi_cols[j],
                "shap_value": round(float(row_shap[j]), 4),
                "direction": "increases risk" if row_shap[j] > 0 else "decreases risk",
            }
            for j in top_idx
        ]
        records.append(
            {
                "stay_id": int(row["stay_id"]),
                "subject_id": int(row["subject_id"]),
                "hadm_id": int(row["hadm_id"]),
                "age": int(row["age"]),
                "gender": str(row["gender"]),
                "last_careunit": str(row["last_careunit"]),
                "icu_los_days": round(float(row["icu_los_days"]), 2),
                "prior_icu_stays": int(row["prior_icu_stays"]),
                "readmitted_30d": int(row["readmitted_30d"]),
                "prob_structured": round(float(oof_predictions["StructuredBaseline"][idx]), 4),
                "prob_nlp": round(float(oof_predictions["ClinicalNLPOnly"][idx]), 4),
                "prob_multimodal": round(prob, 4),
                "risk_tier": assign_risk_tier(prob),
                "discharge_note": str(row["discharge_note"]),
                "risk_phrases": nlp.extract_risk_phrases(str(row["discharge_note"])),
                "top_shap_drivers": top_drivers,
            }
        )

    with open(models_path / "patient_predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    with open(models_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cohort_size": int(len(df)),
                "readmitted_30d_positive": int(y.sum()),
                "bert_enabled": bool(nlp.bert_loaded),
                "metrics": metrics_summary,
            },
            f,
            indent=2,
        )

    np.save(models_path / "shap_values.npy", shap_values)
    with open(models_path / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(multi_cols, f, indent=2)

    return metrics_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 30-Day ICU Readmission Pipeline")
    parser.add_argument(
        "--skip-bert-download",
        action="store_true",
        help="Skip downloading Bio_ClinicalBERT and use TF-IDF+SVD only",
    )
    args = parser.parse_args()
    results = run_pipeline(use_bert=not args.skip_bert_download)
    print(json.dumps(results, indent=2))
