"""Train and compare failure-classification models (XGBoost, LightGBM, Random Forest)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from src.models.artifacts import ensure_writable_model_dir, resolve_model_dir
from src.models.evaluation import compute_classification_metrics, split_cmapss_by_unit

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def train_and_compare(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "failure_within_horizon",
    model_dir: Optional[Path] = None,
    allow_overwrite: bool = False,
    val_df: Optional[pd.DataFrame] = None,
):
    target_dir = ensure_writable_model_dir(
        Path(model_dir) if model_dir is not None else resolve_model_dir("models", "MODEL_DIR"),
        allow_overwrite=allow_overwrite,
        expected_files=[
            "failure_classifier.joblib",
            "failure_classifier_features.joblib",
            "classifier_leaderboard.csv",
        ],
    )

    if val_df is None:
        train_df, val_df_used, _ = split_cmapss_by_unit(df, test_size=0.2, seed=42)
    else:
        train_df = df
        val_df_used = val_df

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df_used[feature_cols], val_df_used[target_col]

    results, models = [], {}
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    xgb_clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=pos_weight,
    )
    xgb_clf.fit(X_train, y_train)
    p = xgb_clf.predict(X_val)
    pr = xgb_clf.predict_proba(X_val)[:, 1]
    results.append({"model": "xgboost", **compute_classification_metrics(y_val, p, pr)})
    models["xgboost"] = xgb_clf

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
        class_weight="balanced",
    )
    lgb_clf.fit(X_train, y_train)
    p = lgb_clf.predict(X_val)
    pr = lgb_clf.predict_proba(X_val)[:, 1]
    results.append({"model": "lightgbm", **compute_classification_metrics(y_val, p, pr)})
    models["lightgbm"] = lgb_clf

    rf_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf_clf.fit(X_train, y_train)
    p = rf_clf.predict(X_val)
    pr = rf_clf.predict_proba(X_val)[:, 1]
    results.append({"model": "random_forest", **compute_classification_metrics(y_val, p, pr)})
    models["random_forest"] = rf_clf

    leaderboard = pd.DataFrame(results).sort_values("f1", ascending=False).reset_index(drop=True)
    best_name = str(leaderboard.iloc[0]["model"])
    best_model = models[best_name]

    joblib.dump(best_model, target_dir / "failure_classifier.joblib")
    joblib.dump(feature_cols, target_dir / "failure_classifier_features.joblib")
    leaderboard_csv = leaderboard.drop(columns=["confusion_matrix"])
    leaderboard_csv.to_csv(target_dir / "classifier_leaderboard.csv", index=False)

    return leaderboard, best_name, models, (X_val, y_val)
