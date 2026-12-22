"""Train a Remaining-Useful-Life (RUL) regressor on C-MAPSS."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import xgboost as xgb

from src.models.artifacts import ensure_writable_model_dir, resolve_model_dir
from src.models.evaluation import compute_rul_metrics, split_cmapss_by_unit

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

RUL_CAP = 130  # standard CMAPSS trick: cap RUL target (engines behave ~linearly near failure only)


def train_rul_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_dir: Optional[Path] = None,
    allow_overwrite: bool = False,
    val_df: Optional[pd.DataFrame] = None,
):
    target_dir = ensure_writable_model_dir(
        Path(model_dir) if model_dir is not None else resolve_model_dir("models", "MODEL_DIR"),
        allow_overwrite=allow_overwrite,
        expected_files=[
            "rul_regressor.joblib",
            "rul_regressor_features.joblib",
        ],
    )

    if val_df is None:
        train_df, val_df_used, _ = split_cmapss_by_unit(df, test_size=0.2, seed=42)
    else:
        train_df = df
        val_df_used = val_df

    X_train = train_df[feature_cols]
    y_train_capped = train_df["RUL"].clip(upper=RUL_CAP)
    X_val = val_df_used[feature_cols]
    y_val_capped = val_df_used["RUL"].clip(upper=RUL_CAP)
    y_val_uncapped = val_df_used["RUL"]

    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train_capped)
    preds = model.predict(X_val)

    capped_metrics = compute_rul_metrics(y_val_capped, preds)
    uncapped_metrics = compute_rul_metrics(y_val_uncapped, preds)
    metrics = {
        **capped_metrics,
        "target_capped_at": RUL_CAP,
        "uncapped_mae": uncapped_metrics["mae"],
        "uncapped_rmse": uncapped_metrics["rmse"],
        "uncapped_r2": uncapped_metrics["r2"],
        "uncapped_nasa_score": uncapped_metrics["nasa_score"],
    }

    joblib.dump(model, target_dir / "rul_regressor.joblib")
    joblib.dump(feature_cols, target_dir / "rul_regressor_features.joblib")

    return model, metrics, (X_val, y_val_capped, preds)
