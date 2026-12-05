"""Step 2 (ML): Structured Baseline, Clinical NLP Only, and Multimodal Fusion Models."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import sklearn

# Preload bundled OpenMP runtime on macOS so xgboost & lightgbm work without DYLD_LIBRARY_PATH
_omp_candidate = Path(sklearn.__file__).parent / ".dylibs" / "libomp.dylib"
if _omp_candidate.exists():
    try:
        ctypes.CDLL(str(_omp_candidate), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

try:
    from lightgbm import LGBMClassifier
    _HAS_LGBM = True
except Exception:
    LGBMClassifier = None  # type: ignore[assignment,misc]
    _HAS_LGBM = False

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    XGBClassifier = None  # type: ignore[assignment,misc]
    _HAS_XGB = False

from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class EvaluationMetrics:
    """Evaluation metrics specified in the project presentation (Slide 19)."""

    auroc: float
    auprc: float
    recall_at_high_risk: float
    brier_score: float

    def to_dict(self) -> dict[str, float]:
        return {
            "auroc": round(float(self.auroc), 4),
            "auprc": round(float(self.auprc), 4),
            "recall_at_high_risk": round(float(self.recall_at_high_risk), 4),
            "brier_score": round(float(self.brier_score), 4),
        }


class ReadmissionPredictor:
    """Calibrated ML predictor with hyperparameter tuning and SHAP attribution."""

    def __init__(
        self,
        strategy: str = "MultimodalFusion",
        high_risk_threshold: float = 0.50,
        random_state: int = 42,
    ) -> None:
        self.strategy = strategy
        self.high_risk_threshold = high_risk_threshold
        self.random_state = random_state
        self.base_pipeline: Pipeline | None = None
        self.calibrator: CalibratedClassifierCV | None = None
        self.shap_model: Any = None
        self.feature_names: list[str] = []
        self.best_params_: dict[str, Any] = {}

    def _build_candidate_grid(self, pos_weight: float) -> tuple[Pipeline, dict[str, list[Any]]]:
        """Create model pipeline and hyperparameter grid tailored to each strategy."""
        if self.strategy == "ClinicalNLPOnly":
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )
            grid = {"clf__C": [0.05, 0.2, 1.0, 3.0]}
            return pipe, grid

        if self.strategy == "StructuredBaseline":
            if _HAS_XGB and XGBClassifier is not None:
                clf = XGBClassifier(
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=self.random_state,
                    n_jobs=2,
                )
                grid = {
                    "select__k": [8, 15, "all"],
                    "clf__n_estimators": [50, 100],
                    "clf__max_depth": [2, 3],
                    "clf__learning_rate": [0.03, 0.08],
                    "clf__subsample": [0.85],
                    "clf__reg_lambda": [3.0, 8.0],
                }
            else:
                clf = GradientBoostingClassifier(random_state=self.random_state)
                grid = {
                    "select__k": [8, 15, "all"],
                    "clf__n_estimators": [50, 100],
                    "clf__max_depth": [2, 3],
                    "clf__learning_rate": [0.03, 0.08],
                }
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("select", SelectKBest(score_func=f_classif)),
                    ("clf", clf),
                ]
            )
            return pipe, grid

        # MultimodalFusion: feature-selected + regularized GBDT/LogReg fusion
        if _HAS_LGBM and LGBMClassifier is not None:
            gbdt = LGBMClassifier(
                class_weight="balanced",
                n_estimators=80,
                max_depth=2,
                num_leaves=4,
                learning_rate=0.04,
                reg_lambda=5.0,
                min_child_samples=8,
                random_state=self.random_state,
                n_jobs=2,
                verbose=-1,
            )
        elif _HAS_XGB and XGBClassifier is not None:
            gbdt = XGBClassifier(
                scale_pos_weight=pos_weight,
                n_estimators=80,
                max_depth=2,
                learning_rate=0.04,
                reg_lambda=5.0,
                eval_metric="logloss",
                random_state=self.random_state,
                n_jobs=2,
            )
        else:
            gbdt = GradientBoostingClassifier(
                n_estimators=80,
                max_depth=2,
                learning_rate=0.04,
                random_state=self.random_state,
            )
        lr = LogisticRegression(
            class_weight="balanced",
            C=0.2,
            max_iter=2000,
            random_state=self.random_state,
        )
        clf = VotingClassifier(
            estimators=[("gbdt", gbdt), ("lr", lr)],
            voting="soft",
            weights=[1, 3],
        )
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif)),
                ("clf", clf),
            ]
        )
        grid = {
            "select__k": [15, 25, 35],
            "clf__weights": [[1, 3], [1, 4], [1, 2]],
        }
        return pipe, grid

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray, feature_names: list[str] | None = None) -> "ReadmissionPredictor":
        """Tune hyperparameters via StratifiedKFold and fit probability calibrator."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        self.feature_names = feature_names or (
            list(X.columns) if isinstance(X, pd.DataFrame) else [f"f_{i}" for i in range(X_arr.shape[1])]
        )

        n_pos = max(1, int((y_arr == 1).sum()))
        n_neg = max(1, int((y_arr == 0).sum()))
        pos_weight = n_neg / n_pos

        pipe, grid = self._build_candidate_grid(pos_weight)
        n_splits = min(5, max(2, min(n_pos, n_neg)))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_arr, y_arr)
        self.base_pipeline = search.best_estimator_
        self.best_params_ = search.best_params_

        # Fit SHAP-compatible uncalibrated estimator on preprocessed matrix
        self.shap_model = clone(self.base_pipeline)
        self.shap_model.fit(X_arr, y_arr)

        # Post-hoc probability calibration (Platt/sigmoid)
        cal_cv = StratifiedKFold(n_splits=min(3, n_splits), shuffle=True, random_state=self.random_state)
        self.calibrator = CalibratedClassifierCV(
            estimator=clone(self.base_pipeline),
            method="sigmoid",
            cv=cal_cv,
        )
        self.calibrator.fit(X_arr, y_arr)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return calibrated probability of 30-day ICU readmission."""
        assert self.calibrator is not None, "Model must be fitted before calling predict_proba()."
        X_arr = np.asarray(X, dtype=float)
        return self.calibrator.predict_proba(X_arr)[:, 1]

    def cross_validate_oof(self, X: pd.DataFrame | np.ndarray, y: np.ndarray, n_splits: int = 5) -> tuple[np.ndarray, EvaluationMetrics]:
        """Compute leakage-free out-of-fold calibrated predictions and metrics."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        n_pos = int((y_arr == 1).sum())
        n_neg = int((y_arr == 0).sum())
        actual_splits = min(n_splits, max(2, min(n_pos, n_neg)))

        cv = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=self.random_state)
        oof_probs = np.zeros(len(y_arr), dtype=float)

        for train_idx, val_idx in cv.split(X_arr, y_arr):
            fold_model = ReadmissionPredictor(
                strategy=self.strategy,
                high_risk_threshold=self.high_risk_threshold,
                random_state=self.random_state,
            )
            fold_model.fit(X_arr[train_idx], y_arr[train_idx], feature_names=self.feature_names)
            oof_probs[val_idx] = fold_model.predict_proba(X_arr[val_idx])

        metrics = self.evaluate(y_arr, oof_probs)
        return oof_probs, metrics

    def evaluate(self, y_true: np.ndarray, y_prob: np.ndarray) -> EvaluationMetrics:
        """Evaluate AUROC, AUPRC, Recall @ High Risk, and Brier Score."""
        y_true_arr = np.asarray(y_true, dtype=int)
        y_prob_arr = np.asarray(y_prob, dtype=float)
        # Dynamic high-risk threshold: top 30% or fixed threshold
        thresh = min(self.high_risk_threshold, float(np.quantile(y_prob_arr, 0.70)))
        y_pred_high = (y_prob_arr >= thresh).astype(int)

        auroc = roc_auc_score(y_true_arr, y_prob_arr) if len(np.unique(y_true_arr)) > 1 else 0.5
        auprc = average_precision_score(y_true_arr, y_prob_arr) if len(np.unique(y_true_arr)) > 1 else 0.0
        recall_high = recall_score(y_true_arr, y_pred_high, zero_division=0)
        brier = brier_score_loss(y_true_arr, y_prob_arr)
        return EvaluationMetrics(
            auroc=auroc,
            auprc=auprc,
            recall_at_high_risk=recall_high,
            brier_score=brier,
        )

    def explain_shap(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute SHAP feature attributions for each stay, mapped back to full feature space."""
        assert self.shap_model is not None, "Model must be fitted before calling explain_shap()."
        X_arr = np.asarray(X, dtype=float)
        X_proc = self.shap_model.named_steps["imputer"].transform(X_arr)
        X_proc = self.shap_model.named_steps["scaler"].transform(X_proc)

        support_mask = np.ones(X_arr.shape[1], dtype=bool)
        if "select" in self.shap_model.named_steps:
            selector = self.shap_model.named_steps["select"]
            support_mask = selector.get_support()
            X_proc = selector.transform(X_proc)

        clf = self.shap_model.named_steps["clf"]

        def _clf_shap(est: Any, mat: np.ndarray) -> np.ndarray:
            if isinstance(est, LogisticRegression):
                return np.asarray(shap.LinearExplainer(est, mat).shap_values(mat), dtype=float)
            vals = shap.TreeExplainer(est).shap_values(mat)
            if isinstance(vals, list):
                vals = vals[1]
            return np.asarray(vals, dtype=float)

        if isinstance(clf, VotingClassifier):
            weights = clf.weights or [1.0] * len(clf.estimators_)
            total_w = float(sum(weights))
            sub_vals = np.zeros_like(X_proc, dtype=float)
            for w, est in zip(weights, clf.estimators_):
                sub_vals += (float(w) / total_w) * _clf_shap(est, X_proc)
        else:
            sub_vals = _clf_shap(clf, X_proc)

        full_vals = np.zeros(X_arr.shape, dtype=float)
        full_vals[:, support_mask] = sub_vals
        return full_vals


class StructuredBaseline(ReadmissionPredictor):
    """Tabular ML model trained solely on SQL-extracted EHR features."""

    def __init__(self, high_risk_threshold: float = 0.50, random_state: int = 42) -> None:
        super().__init__(
            strategy="StructuredBaseline",
            high_risk_threshold=high_risk_threshold,
            random_state=random_state,
        )


class ClinicalNLPOnly(ReadmissionPredictor):
    """Clinical NLP model trained solely on discharge note embeddings."""

    def __init__(self, high_risk_threshold: float = 0.50, random_state: int = 42) -> None:
        super().__init__(
            strategy="ClinicalNLPOnly",
            high_risk_threshold=high_risk_threshold,
            random_state=random_state,
        )


class MultimodalFusion(ReadmissionPredictor):
    """Unified calibrated model fusing SQL structured EHR features and NLP embeddings."""

    def __init__(self, high_risk_threshold: float = 0.50, random_state: int = 42) -> None:
        super().__init__(
            strategy="MultimodalFusion",
            high_risk_threshold=high_risk_threshold,
            random_state=random_state,
        )
