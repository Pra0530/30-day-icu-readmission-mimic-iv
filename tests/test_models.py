"""Unit tests for Step 2 (ML): ReadmissionPredictor variants and SHAP."""

import numpy as np

from src.models import ClinicalNLPOnly, MultimodalFusion, StructuredBaseline


def _make_synthetic_data(n: int = 40, d: int = 6):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n, d))
    logits = 1.5 * X[:, 0] - 1.0 * X[:, 1]
    y = (logits > 0.3).astype(int)
    return X, y


def test_structured_baseline_and_shap():
    X, y = _make_synthetic_data()
    model = StructuredBaseline()
    oof_probs, metrics = model.cross_validate_oof(X, y, n_splits=3)
    assert oof_probs.shape == (40,)
    assert 0.0 <= metrics.auroc <= 1.0
    assert 0.0 <= metrics.brier_score <= 1.0

    model.fit(X, y)
    probs = model.predict_proba(X[:5])
    assert probs.shape == (5,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    shap_vals = model.explain_shap(X[:5])
    assert shap_vals.shape == (5, 6)


def test_clinical_nlp_only():
    X, y = _make_synthetic_data()
    model = ClinicalNLPOnly()
    model.fit(X, y)
    probs = model.predict_proba(X[:4])
    assert probs.shape == (4,)
    shap_vals = model.explain_shap(X[:4])
    assert shap_vals.shape == (4, 6)


def test_multimodal_fusion():
    X, y = _make_synthetic_data()
    model = MultimodalFusion()
    model.fit(X, y)
    probs = model.predict_proba(X[:4])
    assert probs.shape == (4,)
    shap_vals = model.explain_shap(X[:4])
    assert shap_vals.shape == (4, 6)
