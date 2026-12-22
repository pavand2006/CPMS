"""SHAP-based explainability for the failure classifier."""
import joblib
import numpy as np
try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False
import pandas as pd
from pathlib import Path
from typing import Optional

from src.models.artifacts import resolve_model_dir

MODEL_DIR = resolve_model_dir("models", "MODEL_DIR")


class FallbackTreeExplainer:
    """Lightweight explainer providing TreeExplainer-compatible shap_values when shap is absent."""
    def __init__(self, model):
        self.model = model
        self.importances = getattr(model, "feature_importances_", None)

    def shap_values(self, X_row):
        n_rows, n_cols = X_row.shape
        n_classes = len(getattr(self.model, "classes_", [0, 1]))
        out = np.zeros((n_rows, n_cols, n_classes))
        prob = self.model.predict_proba(X_row)[0, 1] if hasattr(self.model, "predict_proba") else 0.5
        scale = (prob - 0.5) * 2.0
        if self.importances is not None and len(self.importances) == n_cols:
            out[0, :, 1] = self.importances * scale
            out[0, :, 0] = -out[0, :, 1]
        return out


def build_explainer(model_path: Optional[Path] = None):
    if model_path is None:
        model_path = resolve_model_dir("models", "MODEL_DIR") / "failure_classifier.joblib"
    model = joblib.load(model_path)
    if _HAS_SHAP:
        return shap.TreeExplainer(model)
    return FallbackTreeExplainer(model)


def top_contributing_factors(explainer, X_row: pd.DataFrame, top_n: int = 4) -> list[dict]:
    """X_row: single-row DataFrame with the model's feature columns.

    SHAP's output shape differs by model type:
      - XGBoost/LightGBM binary classifiers: (n_rows, n_features)
      - RandomForestClassifier (multi-output under the hood): (n_rows, n_features, n_classes)
    We always want the row-0, positive-class (index 1) contributions.
    """
    shap_values = explainer.shap_values(X_row)
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        vals = shap_values[0, :, 1]      # row 0, all features, positive class
    elif shap_values.ndim == 2:
        vals = shap_values[0]            # row 0, all features
    else:
        vals = shap_values
    contrib = pd.Series(vals, index=X_row.columns).sort_values(key=abs, ascending=False)
    factors = []
    for feat, val in contrib.head(top_n).items():
        factors.append({
            "feature": feat,
            "shap_value": round(float(val), 4),
            "direction": "increases risk" if val > 0 else "decreases risk",
        })
    return factors
