"""Train and compare failure-classification models on AI4I 2020."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.models.artifacts import ensure_writable_model_dir, resolve_model_dir
from src.models.evaluation import compute_classification_metrics

MODEL_DIR = Path(__file__).resolve().parents[2] / "models_ai4i"


def train_and_compare(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "machine_failure",
    model_dir: Optional[Path] = None,
    allow_overwrite: bool = False,
    val_df: Optional[pd.DataFrame] = None,
):
    target_dir = ensure_writable_model_dir(
        Path(model_dir) if model_dir is not None else resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I"),
        allow_overwrite=allow_overwrite,
        expected_files=[
            "failure_classifier.joblib",
            "failure_classifier_features.joblib",
            "classifier_leaderboard.csv",
        ],
    )

    if val_df is None:
        X = df[feature_cols]
        y = df[target_col]
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train, y_train = df[feature_cols], df[target_col]
        X_val, y_val = val_df[feature_cols], val_df[target_col]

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
