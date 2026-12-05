"""Unit tests for Step 1: SQL Cohort & Feature Extraction."""

from pathlib import Path
import numpy as np
import pytest

from src.cohort_extractor import CohortExtractor, PatientStay


def test_patient_stay_feature_vector():
    stay = PatientStay(
        stay_id=101,
        structured_feats={"age": 68, "lactate_max": 2.4},
        discharge_note="Borderline renal function.",
        readmitted_30d=1,
    )
    vec = stay.to_feature_vector(["age", "lactate_max", "missing_feat"])
    assert vec.shape == (3,)
    assert vec[0] == 68.0
    assert vec[1] == 2.4
    assert np.isnan(vec[2])


@pytest.mark.skipif(
    not Path("data/raw/mimic-iv-clinical-database-demo-2.2/icu/icustays.csv.gz").exists(),
    reason="MIMIC-IV Demo dataset not downloaded locally",
)
def test_cohort_extractor_mimic_demo():
    extractor = CohortExtractor()
    cohort_df = extractor.query_icu_stays()
    assert len(cohort_df) > 50
    assert "readmitted_30d" in cohort_df.columns
    assert set(cohort_df["readmitted_30d"].unique()).issubset({0, 1})
    assert (cohort_df["age"] >= 18).all()
    assert (cohort_df["hospital_expire_flag"] == 0).all()

    full_df = extractor.extract_vitals_labs()
    assert len(full_df) == len(cohort_df)
    assert "discharge_note" in full_df.columns
    assert full_df["discharge_note"].str.len().min() > 20
