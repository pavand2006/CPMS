"""Isolation Forest anomaly detection trained on non-failed AI4I machines."""
import joblib
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.models.artifacts import ensure_writable_model_dir, resolve_model_dir

MODEL_DIR = Path(__file__).resolve().parents[2] / "models_ai4i"


def train_isolation_forest(
    df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = 0.05,
    model_dir: Optional[Path] = None,
    allow_overwrite: bool = False,
):
    target_dir = ensure_writable_model_dir(
        Path(model_dir) if model_dir is not None else resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I"),
        allow_overwrite=allow_overwrite,
        expected_files=[
            "anomaly_detector.joblib",
            "anomaly_scaler.joblib",
            "anomaly_features.joblib",
        ],
    )
    healthy = df[df["machine_failure"] == 0]

    scaler = StandardScaler()
    X_healthy = scaler.fit_transform(healthy[feature_cols])

    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=42, n_jobs=-1)
    iso.fit(X_healthy)

    X_all = scaler.transform(df[feature_cols])
    scores = iso.decision_function(X_all)
    flags = iso.predict(X_all)

    joblib.dump(iso, target_dir / "anomaly_detector.joblib")
    joblib.dump(scaler, target_dir / "anomaly_scaler.joblib")
    joblib.dump(feature_cols, target_dir / "anomaly_features.joblib")

    out = df[["UDI", "machine_failure"]].copy()
    out["anomaly_score"] = scores
    out["is_anomaly"] = (flags == -1).astype(int)
    return iso, scaler, out
