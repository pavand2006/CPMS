"""Train an Isolation Forest anomaly detector on healthy training-only C-MAPSS cycles."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.models.artifacts import ensure_writable_model_dir, resolve_model_dir
from src.models.evaluation import compute_classification_metrics

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def train_isolation_forest(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = 0.05,
    model_dir: Optional[Path] = None,
    allow_overwrite: bool = False,
    val_df: Optional[pd.DataFrame] = None,
):
    """Fit StandardScaler and IsolationForest strictly on healthy training cycles.

    Anomaly score interpretation:
      - `decision_function`: higher = more normal; negative = flagged anomaly (`predict == -1`).
      - For ROC/PR-AUC evaluation on `val_df`, `-decision_function` is used so higher = more anomalous.
      - Proxy label: `failure_within_horizon` (not independently annotated anomaly ground truth).
    """
    target_dir = ensure_writable_model_dir(
        Path(model_dir) if model_dir is not None else resolve_model_dir("models", "MODEL_DIR"),
        allow_overwrite=allow_overwrite,
        expected_files=[
            "anomaly_detector.joblib",
            "anomaly_scaler.joblib",
            "anomaly_features.joblib",
        ],
    )

    rul_median = float(train_df["RUL"].quantile(0.5))
    healthy_train = train_df[train_df["RUL"] > rul_median]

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

    out = eval_df[["unit_number", "time_in_cycles", "RUL"]].copy()
    out["anomaly_score"] = scores
    out["is_anomaly"] = is_anom

    eval_metrics: dict = {
        "healthy_train_rows": int(len(healthy_train)),
        "healthy_train_rul_threshold": round(rul_median, 2),
        "eval_split": "validation" if val_df is not None else "in_sample_train",
        "eval_rows": int(len(eval_df)),
        "flagged_anomalies": int(is_anom.sum()),
        "flagged_rate": round(float(is_anom.mean()), 4),
    }
    if "failure_within_horizon" in eval_df.columns:
        eval_metrics["proxy_label"] = "failure_within_horizon"
        eval_metrics.update(
            compute_classification_metrics(
                eval_df["failure_within_horizon"],
                is_anom,
                -scores,
            )
        )

    out.attrs["eval_metrics"] = eval_metrics
    return iso, scaler, out
