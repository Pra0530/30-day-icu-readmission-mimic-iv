"""Unit tests for Step 2 (NLP): ClinicalNLPProcessor."""

from src.nlp_processor import ClinicalNLPProcessor


def test_clean_note_removes_deid_tags():
    raw = "Patient [**2150-3-1**] admitted with   dyspnea."
    cleaned = ClinicalNLPProcessor.clean_note(raw)
    assert "[**" not in cleaned
    assert "[DEID]" in cleaned
    assert "  " not in cleaned


def test_fit_transform_and_transform_tfidf():
    notes = [
        "DISCHARGE SUMMARY: elevated peak lactate (3.1 mmol/L) and borderline renal function.",
        "DISCHARGE SUMMARY: hemodynamically stable with resolving acute illness.",
        "DISCHARGE SUMMARY: history of 2 prior ICU admission(s) and leukocytosis (peak WBC 15.0 K/uL).",
        "DISCHARGE SUMMARY: routine primary care follow-up within 14 days.",
    ]
    proc = ClinicalNLPProcessor(svd_components=2)
    X_train, names = proc.fit_transform(notes, use_bert=False)
    assert X_train.shape[0] == 4
    assert X_train.shape[1] == len(names)

    X_test = proc.transform(["DISCHARGE SUMMARY: stable vitals at discharge."])
    assert X_test.shape == (1, X_train.shape[1])


def test_extract_risk_phrases():
    note = "Course notable for elevated peak lactate (2.9 mmol/L) and borderline renal function with discharge creatinine 1.8 mg/dL."
    phrases = ClinicalNLPProcessor.extract_risk_phrases(note)
    assert len(phrases) >= 2
