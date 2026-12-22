"""Leakage-safe dataset splitting and evaluation metrics for CPMS."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def split_cmapss_by_unit(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split C-MAPSS data by `unit_number` with zero engine overlap."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, val_idx = next(gss.split(df, groups=df["unit_number"]))
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()

    train_units = sorted(int(u) for u in train_df["unit_number"].unique())
    val_units = sorted(int(u) for u in val_df["unit_number"].unique())
    overlap = set(train_units) & set(val_units)
    if overlap:
        raise AssertionError(f"Engine unit overlap detected between train and val: {overlap}")

    split_info = {
        "method": f"GroupShuffleSplit(n_splits=1, test_size={test_size}, random_state={seed}) by unit_number",
        "seed": seed,
        "train_units": train_units,
        "val_units": val_units,
        "train_unit_count": len(train_units),
        "val_unit_count": len(val_units),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "train_positive_rows": int(train_df["failure_within_horizon"].sum())
        if "failure_within_horizon" in train_df
        else None,
        "val_positive_rows": int(val_df["failure_within_horizon"].sum())
        if "failure_within_horizon" in val_df
        else None,
    }
    return train_df, val_df, split_info


def split_ai4i_stratified(
    df: pd.DataFrame,
    *,
    target_col: str = "machine_failure",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Deterministically split AI4I into stratified train / val / test partitions."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")

    temp_frac = val_frac + test_frac
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_frac,
        random_state=seed,
        stratify=df[target_col],
    )
    rel_test_frac = test_frac / temp_frac
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_frac,
        random_state=seed,
        stratify=temp_df[target_col],
    )

    train_idx = set(train_df.index)
    val_idx = set(val_df.index)
    test_idx = set(test_df.index)
    if (train_idx & val_idx) or (train_idx & test_idx) or (val_idx & test_idx):
        raise AssertionError("Row overlap detected across AI4I partitions")

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if int(part[target_col].sum()) == 0:
            raise ValueError(f"Partition '{name}' contains zero positive failure samples")

    split_info = {
        "method": (
            f"Two-stage stratified train_test_split "
            f"({train_frac:.2f}/{val_frac:.2f}/{test_frac:.2f}, random_state={seed})"
        ),
        "seed": seed,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_positives": int(train_df[target_col].sum()),
        "val_positives": int(val_df[target_col].sum()),
        "test_positives": int(test_df[target_col].sum()),
        "train_failure_rate": round(float(train_df[target_col].mean()), 6),
        "val_failure_rate": round(float(val_df[target_col].mean()), 6),
        "test_failure_rate": round(float(test_df[target_col].mean()), 6),
    }
    return train_df.copy(), val_df.copy(), test_df.copy(), split_info


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_score: Optional[np.ndarray | pd.Series] = None,
) -> dict[str, Any]:
    """Compute binary classification metrics including confusion matrix and PR-AUC."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred_arr = np.asarray(y_pred).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if y_score is not None and len(np.unique(y_true_arr)) > 1:
        y_score_arr = np.asarray(y_score, dtype=float)
        roc_auc = round(float(roc_auc_score(y_true_arr, y_score_arr)), 4)
        pr_auc = round(float(average_precision_score(y_true_arr, y_score_arr)), 4)

    return {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def nasa_asymmetric_score(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """NASA C-MAPSS asymmetric RUL scoring function (lower is better).

    d = y_pred - y_true:
      d < 0  -> exp(-d / 13) - 1  (early prediction)
      d >= 0 -> exp(d / 10) - 1   (late prediction, penalized more heavily)
    """
    diff = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    scores = np.where(diff < 0.0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(scores))


def compute_rul_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, R^2, and NASA asymmetric score."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    nasa_total = nasa_asymmetric_score(y_true_arr, y_pred_arr)
    return {
        "mae": round(float(mean_absolute_error(y_true_arr, y_pred_arr)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))), 3),
        "r2": round(float(r2_score(y_true_arr, y_pred_arr)), 4),
        "nasa_score": round(nasa_total, 2),
        "nasa_score_mean": round(nasa_total / max(len(y_true_arr), 1), 4),
    }


def evaluate_cmapss_test(
    clf,
    rul_model,
    iso,
    iso_scaler,
    feature_cols: list[str],
    test_feat_df: pd.DataFrame,
    *,
    rul_cap: int = 130,
) -> dict[str, Any]:
    """Evaluate frozen C-MAPSS models on the official held-out test trajectories."""
    terminal_df = (
        test_feat_df.sort_values(["unit_number", "time_in_cycles"])
        .groupby("unit_number", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    X_term = terminal_df[feature_cols]
    y_rul_uncapped = terminal_df["RUL"].to_numpy(dtype=float)
    y_rul_capped = np.clip(y_rul_uncapped, a_min=None, a_max=rul_cap)
    rul_preds = rul_model.predict(X_term)

    y_cls_term = terminal_df["failure_within_horizon"].to_numpy(dtype=int)
    cls_term_preds = clf.predict(X_term)
    cls_term_probs = clf.predict_proba(X_term)[:, 1]

    X_traj = test_feat_df[feature_cols]
    y_cls_traj = test_feat_df["failure_within_horizon"].to_numpy(dtype=int)
    cls_traj_preds = clf.predict(X_traj)
    cls_traj_probs = clf.predict_proba(X_traj)[:, 1]

    X_traj_scaled = iso_scaler.transform(X_traj)
    iso_preds = (iso.predict(X_traj_scaled) == -1).astype(int)
    iso_scores = -iso.decision_function(X_traj_scaled)

    return {
        "test_units": int(terminal_df["unit_number"].nunique()),
        "test_trajectory_rows": int(len(test_feat_df)),
        "rul_terminal_uncapped": compute_rul_metrics(y_rul_uncapped, rul_preds),
        "rul_terminal_capped_130": compute_rul_metrics(y_rul_capped, rul_preds),
        "classification_terminal": compute_classification_metrics(
            y_cls_term, cls_term_preds, cls_term_probs
        ),
        "classification_trajectory": compute_classification_metrics(
            y_cls_traj, cls_traj_preds, cls_traj_probs
        ),
        "anomaly_trajectory_proxy": compute_classification_metrics(
            y_cls_traj, iso_preds, iso_scores
        ),
    }
