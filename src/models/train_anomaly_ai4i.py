"""Isolation Forest anomaly detection trained strictly on healthy AI4I training rows."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.models.artifacts import ensure_writable_model_dir, resolve_model_dir
from src.models.evaluation import compute_classification_metrics

MODEL_DIR = Path(__file__).resolve().parents[2] / "models_ai4i"


def train_isolation_forest(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = 0.05,
    model_dir: Optional[Path] = None,
    allow_overwrite: bool = False,
    val_df: Optional[pd.DataFrame] = None,
):
    """Fit StandardScaler and IsolationForest strictly on non-failed training rows."""
    target_dir = ensure_writable_model_dir(
        Path(model_dir) if model_dir is not None else resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I"),
        allow_overwrite=allow_overwrite,
        expected_files=[
            "anomaly_detector.joblib",
            "anomaly_scaler.joblib",
            "anomaly_features.joblib",
        ],
    )

    healthy_train = train_df[train_df["machine_failure"] == 0]

    scaler = StandardScaler()
    X_healthy_train = scaler.fit_transform(healthy_train[feature_cols])

    iso = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_healthy_train)

    joblib.dump(iso, target_dir / "anomaly_detector.joblib")
    joblib.dump(scaler, target_dir / "anomaly_scaler.joblib")
    joblib.dump(feature_cols, target_dir / "anomaly_features.joblib")

    eval_df = val_df if val_df is not None else train_df
    X_eval = scaler.transform(eval_df[feature_cols])
    scores = iso.decision_function(X_eval)  # higher = more normal
    flags = iso.predict(X_eval)  # -1 = anomaly, 1 = normal
    is_anom = (flags == -1).astype(int)

    out = eval_df[["UDI", "machine_failure"]].copy()
    out["anomaly_score"] = scores
    out["is_anomaly"] = is_anom

    eval_metrics: dict = {
        "healthy_train_rows": int(len(healthy_train)),
        "eval_split": "validation" if val_df is not None else "in_sample_train",
        "eval_rows": int(len(eval_df)),
        "flagged_anomalies": int(is_anom.sum()),
        "flagged_rate": round(float(is_anom.mean()), 4),
        "proxy_label": "machine_failure",
        **compute_classification_metrics(eval_df["machine_failure"], is_anom, -scores),
    }
    out.attrs["eval_metrics"] = eval_metrics
    return iso, scaler, out
