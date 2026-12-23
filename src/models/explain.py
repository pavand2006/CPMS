"""SHAP-based explainability for the failure classifier."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

try:
    import shap

    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False

from src.models.artifacts import resolve_model_dir

MODEL_DIR = resolve_model_dir("models", "MODEL_DIR")


class FallbackTreeExplainer:
    """Lightweight explainer when `shap` is absent (uses global feature importances)."""

    is_fallback = True

    def __init__(self, model):
        self.model = model
        self.importances = getattr(model, "feature_importances_", None)

    def shap_values(self, X_row):
        n_rows, n_cols = X_row.shape
        n_classes = len(getattr(self.model, "classes_", [0, 1]))
        out = np.zeros((n_rows, n_cols, n_classes))
        prob = (
            self.model.predict_proba(X_row)[0, 1]
            if hasattr(self.model, "predict_proba")
            else 0.5
        )
        scale = (prob - 0.5) * 2.0
        if self.importances is not None and len(self.importances) == n_cols:
            out[0, :, 1] = self.importances * scale
            out[0, :, 0] = -out[0, :, 1]
        return out


def explainer_method(explainer) -> str:
    """Return explicit attribution method so fallback is never labeled as SHAP."""
    if getattr(explainer, "is_fallback", False) or isinstance(explainer, FallbackTreeExplainer):
        return "fallback_feature_importance"
    return "shap_tree_explainer"


def build_explainer(model_path: Optional[Path] = None, *, model=None):
    if model is None:
        if model_path is None:
            model_path = resolve_model_dir("models", "MODEL_DIR") / "failure_classifier.joblib"
        model = joblib.load(model_path)
    if _HAS_SHAP:
        return shap.TreeExplainer(model)
    return FallbackTreeExplainer(model)


def _extract_positive_class_row0(raw_shap_values, n_features: int) -> np.ndarray:
    """Normalize SHAP outputs across 2D arrays, class-specific lists, and 3D arrays."""
    if isinstance(raw_shap_values, list):
        if len(raw_shap_values) >= 2:
            arr = np.asarray(raw_shap_values[1], dtype=float)
        elif len(raw_shap_values) == 1:
            arr = np.asarray(raw_shap_values[0], dtype=float)
        else:
            raise ValueError("Empty SHAP values list returned by explainer.")
        vals = arr[0] if arr.ndim == 2 else arr
    else:
        arr = np.asarray(raw_shap_values, dtype=float)
        if arr.ndim == 3:
            class_idx = 1 if arr.shape[2] > 1 else 0
            vals = arr[0, :, class_idx]
        elif arr.ndim == 2:
            vals = arr[0]
        elif arr.ndim == 1:
            vals = arr
        else:
            raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")

    vals = np.asarray(vals, dtype=float).reshape(-1)
    if len(vals) != n_features:
        raise ValueError(f"SHAP length {len(vals)} does not match {n_features} features.")
    if not np.all(np.isfinite(vals)):
        raise ValueError("Non-finite SHAP values encountered.")
    return vals


def top_contributing_factors(explainer, X_row: pd.DataFrame, top_n: int = 4) -> list[dict]:
    """Return top-N positive-class feature attributions for row 0 of `X_row`."""
    raw_shap = explainer.shap_values(X_row)
    vals = _extract_positive_class_row0(raw_shap, X_row.shape[1])
    method = explainer_method(explainer)
    contrib = pd.Series(vals, index=X_row.columns).sort_values(key=abs, ascending=False)
    factors = []
    for feat, val in contrib.head(top_n).items():
        factors.append({
            "feature": str(feat),
            "shap_value": round(float(val), 4),
            "direction": "increases risk" if val > 0 else "decreases risk",
            "method": method,
        })
    return factors
