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


def _cross_validate_mimic_with_augmentation(
    model_cls: type,
    X_mimic: np.ndarray,
    y_mimic: np.ndarray,
    X_aux: np.ndarray | None,
    y_aux: np.ndarray | None,
    feature_names: list[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate strictly on held-out MIMIC-IV folds while augmenting each training fold with eICU."""
    from sklearn.model_selection import StratifiedKFold

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_mimic), dtype=float)

    for train_idx, val_idx in cv.split(X_mimic, y_mimic):
        X_tr, y_tr = X_mimic[train_idx], y_mimic[train_idx]
        if X_aux is not None and y_aux is not None and len(X_aux) > 0:
            X_tr = np.vstack([X_tr, X_aux])
            y_tr = np.concatenate([y_tr, y_aux])

        fold_model = model_cls()
        fold_model.fit(X_tr, y_tr, feature_names=feature_names)
        oof_probs[val_idx] = fold_model.predict_proba(X_mimic[val_idx])

    eval_model = model_cls()
    metrics = eval_model.evaluate(y_mimic, oof_probs)
    return oof_probs, metrics.to_dict()


def run_pipeline(
    data_dir: str | Path = "data/raw/mimic-iv-clinical-database-demo-2.2",
    eicu_dir: str | Path = "data/raw/eicu-collaborative-research-database-demo-2.0.1",
    processed_dir: str | Path = "data/processed",
    models_dir: str | Path = "models",
    use_bert: bool = True,
) -> dict[str, dict[str, float]]:
    """Execute the full MIMIC-IV + eICU-augmented SQL -> NLP -> ML -> SHAP pipeline."""
    processed_path = Path(processed_dir)
    models_path = Path(models_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    models_path.mkdir(parents=True, exist_ok=True)

    # Step 1: SQL Cohort & Feature Extraction (MIMIC-IV + eICU-CRD Demo)
    extractor = CohortExtractor(data_dir=data_dir)
    df = extractor.extract_vitals_labs()
    df.to_parquet(processed_path / "icu_cohort.parquet", index=False)

    eicu_df = extractor.extract_eicu_cohort(eicu_dir) if Path(eicu_dir).exists() else pd.DataFrame()
    if len(eicu_df) > 0:
        eicu_df.to_parquet(processed_path / "eicu_cohort.parquet", index=False)

    # Encode gender as numeric feature
    df["gender_male"] = (df["gender"].astype(str).str.upper() == "M").astype(float)
    struct_cols = ["gender_male"] + STRUCTURED_FEATURE_COLS
    X_struct_mimic = df[struct_cols].to_numpy(dtype=float)
    y_mimic = df["readmitted_30d"].to_numpy(dtype=int)

    if len(eicu_df) > 0:
        eicu_df["gender_male"] = (eicu_df["gender"].astype(str).str.upper() == "M").astype(float)
        X_struct_eicu = eicu_df[struct_cols].to_numpy(dtype=float)
        y_eicu = eicu_df["readmitted_30d"].to_numpy(dtype=int)
    else:
        X_struct_eicu = None
        y_eicu = None

    # Step 2a: Clinical NLP Encoding (fit on combined corpus for richer vocabulary/SVD)
    nlp = ClinicalNLPProcessor()
    all_notes = df["discharge_note"].tolist() + (
        eicu_df["discharge_note"].tolist() if len(eicu_df) > 0 else []
    )
    X_nlp_all, nlp_cols = nlp.fit_transform(all_notes, use_bert=use_bert)
    X_nlp_mimic = X_nlp_all[: len(df)]
    X_nlp_eicu = X_nlp_all[len(df) :] if len(eicu_df) > 0 else None

    # Step 2b: Fused Feature Matrix
    X_multi_mimic = np.hstack([X_struct_mimic, X_nlp_mimic])
    X_multi_eicu = (
        np.hstack([X_struct_eicu, X_nlp_eicu])
        if X_struct_eicu is not None and X_nlp_eicu is not None
        else None
    )
    multi_cols = struct_cols + nlp_cols

    # Step 2c: Train, Tune, Calibrate, and Cross-Validate All 3 Strategies
    specs = {
        "StructuredBaseline": (StructuredBaseline, X_struct_mimic, X_struct_eicu, struct_cols),
        "ClinicalNLPOnly": (ClinicalNLPOnly, X_nlp_mimic, X_nlp_eicu, nlp_cols),
        "MultimodalFusion": (MultimodalFusion, X_multi_mimic, X_multi_eicu, multi_cols),
    }

    metrics_summary: dict[str, dict[str, float]] = {}
    oof_predictions: dict[str, np.ndarray] = {}
    fitted_models: dict[str, object] = {}

    for name, (model_cls, X_m, X_aux, cols) in specs.items():
        oof_probs, oof_metrics = _cross_validate_mimic_with_augmentation(
            model_cls=model_cls,
            X_mimic=X_m,
            y_mimic=y_mimic,
            X_aux=X_aux,
            y_aux=y_eicu,
            feature_names=cols,
            n_splits=5,
        )
        full_X = np.vstack([X_m, X_aux]) if X_aux is not None else X_m
        full_y = np.concatenate([y_mimic, y_eicu]) if y_eicu is not None else y_mimic

        final_model = model_cls()
        final_model.fit(full_X, full_y, feature_names=cols)
        metrics_summary[name] = oof_metrics
        oof_predictions[name] = oof_probs
        fitted_models[name] = final_model
        joblib.dump(final_model, models_path / f"{name}.joblib")

    joblib.dump(nlp, models_path / "nlp_processor.joblib")

    # Step 2d: SHAP Attributions for MultimodalFusion on MIMIC-IV Cohort
    multi_model = fitted_models["MultimodalFusion"]
    shap_values = multi_model.explain_shap(X_multi_mimic)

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
                "augmented_training_stays": int(len(eicu_df)),
                "readmitted_30d_positive": int(y_mimic.sum()),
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
