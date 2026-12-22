"""Controlled Optuna hyperparameter tuning, threshold optimization, freeze manifest,
and bootstrap uncertainty evaluation for CPMS Stage 05B.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.models.artifacts import sha256_file
from src.models.evaluation import (
    compute_classification_metrics,
    compute_rul_metrics,
    nasa_asymmetric_score,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def compute_class_pos_weight(y_train: np.ndarray | pd.Series) -> float:
    """Compute negative/positive ratio strictly from training labels."""
    y_arr = np.asarray(y_train).astype(int)
    pos = int((y_arr == 1).sum())
    neg = int((y_arr == 0).sum())
    return float(neg / max(pos, 1))


def optimize_threshold_on_validation(
    y_val: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    *,
    min_f1_gain: float = 0.005,
) -> dict[str, Any]:
    """Select classification threshold on validation probabilities only.

    Criterion: maximize validation F1 (tie-break: higher recall), retaining
    default 0.50 unless an alternative threshold improves F1 by >= `min_f1_gain`.
    """
    y_true = np.asarray(y_val).astype(int)
    probs = np.asarray(y_prob, dtype=float)
    default_metrics = compute_classification_metrics(y_true, (probs >= 0.5).astype(int), probs)

    sweep = []
    for thr in np.round(np.arange(0.15, 0.86, 0.05), 2):
        preds = (probs >= thr).astype(int)
        m = compute_classification_metrics(y_true, preds, probs)
        sweep.append({
            "threshold": float(thr),
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "false_positive_rate": m["false_positive_rate"],
            "fp": m["fp"],
            "fn": m["fn"],
        })

    best_row = max(sweep, key=lambda r: (r["f1"], r["recall"]))
    if best_row["f1"] >= default_metrics["f1"] + min_f1_gain:
        selected_thr = float(best_row["threshold"])
        reason = (
            f"Validation F1 improved from {default_metrics['f1']:.4f} (at 0.50) "
            f"to {best_row['f1']:.4f} (at {selected_thr:.2f}), exceeding min gain {min_f1_gain:.3f}."
        )
    else:
        selected_thr = 0.5
        reason = (
            f"Retained default 0.50 (F1={default_metrics['f1']:.4f}); best alternative "
            f"at {best_row['threshold']:.2f} (F1={best_row['f1']:.4f}) did not exceed +{min_f1_gain:.3f}."
        )

    selected_metrics = compute_classification_metrics(
        y_true, (probs >= selected_thr).astype(int), probs
    )
    return {
        "selection_criterion": f"max_val_f1_with_min_gain_{min_f1_gain}",
        "default_threshold": 0.5,
        "default_metrics": default_metrics,
        "selected_threshold": selected_thr,
        "selected_metrics": selected_metrics,
        "reason": reason,
        "sweep": sweep,
    }


def run_classifier_optuna_study(
    *,
    study_name: str,
    model_family: str,
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: Optional[str],
    n_trials: int = 12,
    seed: int = 42,
    n_jobs: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a bounded Optuna study using internal CV strictly within `train_df`."""
    t0 = time.perf_counter()
    X = train_df[feature_cols].reset_index(drop=True)
    y = train_df[target_col].to_numpy(dtype=int)

    if group_col is not None:
        groups = train_df[group_col].to_numpy()
        cv = StratifiedGroupKFold(n_splits=4)
        splits = list(cv.split(X, y, groups))
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(cv.split(X, y))

    def objective(trial: optuna.Trial) -> float:
        if model_family == "xgboost":
            pos_mult = trial.suggest_float("pos_weight_mult", 0.5, 1.5)
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
            }
            fold_f1s = []
            for tr_idx, va_idx in splits:
                spw = compute_class_pos_weight(y[tr_idx]) * pos_mult
                clf = xgb.XGBClassifier(
                    **params,
                    scale_pos_weight=spw,
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=n_jobs,
                )
                clf.fit(X.iloc[tr_idx], y[tr_idx])
                preds = clf.predict(X.iloc[va_idx])
                fold_f1s.append(compute_classification_metrics(y[va_idx], preds)["f1"])
            return float(np.mean(fold_f1s))

        if model_family == "lightgbm":
            pos_mult = trial.suggest_float("pos_weight_mult", 0.5, 1.5)
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 40),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0, log=True),
            }
            fold_f1s = []
            for tr_idx, va_idx in splits:
                spw = compute_class_pos_weight(y[tr_idx]) * pos_mult
                clf = lgb.LGBMClassifier(
                    **params,
                    scale_pos_weight=spw,
                    random_state=seed,
                    verbose=-1,
                    n_jobs=n_jobs,
                )
                clf.fit(X.iloc[tr_idx], y[tr_idx])
                preds = clf.predict(X.iloc[va_idx])
                fold_f1s.append(compute_classification_metrics(y[va_idx], preds)["f1"])
            return float(np.mean(fold_f1s))

        raise ValueError(f"Unsupported model_family: {model_family}")

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(study_name=study_name, direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, n_jobs=1, timeout=180)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "study_name": study_name,
        "model_family": model_family,
        "objective": "cv_mean_f1",
        "n_trials_requested": n_trials,
        "n_trials_completed": len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        ),
        "n_trials_pruned": len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        ),
        "n_trials_failed": len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
        ),
        "best_cv_f1": round(float(study.best_value), 4),
        "best_params": dict(study.best_params),
        "elapsed_seconds": elapsed,
    }
    return dict(study.best_params), summary


def run_rul_optuna_study(
    *,
    train_df: pd.DataFrame,
    feature_cols: list[str],
    rul_cap: int = 130,
    n_trials: int = 12,
    seed: int = 42,
    n_jobs: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a bounded Optuna study for XGBRegressor RUL using GroupKFold on `train_df`."""
    t0 = time.perf_counter()
    X = train_df[feature_cols].reset_index(drop=True)
    y = train_df["RUL"].clip(upper=rul_cap).to_numpy(dtype=float)
    groups = train_df["unit_number"].to_numpy()
    splits = list(GroupKFold(n_splits=4).split(X, y, groups))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
        }
        fold_maes = []
        for tr_idx, va_idx in splits:
            reg = xgb.XGBRegressor(**params, random_state=seed, n_jobs=n_jobs)
            reg.fit(X.iloc[tr_idx], y[tr_idx])
            preds = np.clip(reg.predict(X.iloc[va_idx]), a_min=0.0, a_max=None)
            fold_maes.append(float(np.mean(np.abs(y[va_idx] - preds))))
        return float(np.mean(fold_maes))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(study_name="cmapss_rul_xgb", direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, n_jobs=1, timeout=180)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "study_name": "cmapss_rul_xgb",
        "model_family": "xgb_regressor",
        "objective": f"cv_mean_mae_capped_{rul_cap}",
        "n_trials_requested": n_trials,
        "n_trials_completed": len(
            [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        ),
        "n_trials_pruned": 0,
        "n_trials_failed": 0,
        "best_cv_mae": round(float(study.best_value), 3),
        "best_params": dict(study.best_params),
        "elapsed_seconds": elapsed,
    }
    return dict(study.best_params), summary


def evaluate_anomaly_candidates(
    *,
    healthy_train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    proxy_label_col: str,
    seed: int = 42,
    n_jobs: int = 2,
) -> tuple[IsolationForest, StandardScaler, dict[str, Any]]:
    """Evaluate bounded IsolationForest variations fit strictly on healthy training rows."""
    scaler = StandardScaler()
    X_healthy = scaler.fit_transform(healthy_train_df[feature_cols])
    X_val = scaler.transform(val_df[feature_cols])
    y_val = val_df[proxy_label_col].to_numpy(dtype=int)

    configs = [
        {"contamination": 0.05, "n_estimators": 300, "max_samples": "auto", "is_baseline": True},
        {"contamination": 0.03, "n_estimators": 300, "max_samples": "auto", "is_baseline": False},
        {"contamination": 0.08, "n_estimators": 300, "max_samples": "auto", "is_baseline": False},
        {"contamination": 0.05, "n_estimators": 200, "max_samples": 0.8, "is_baseline": False},
    ]

    best_iso = None
    best_cfg = None
    best_metrics = None
    baseline_metrics = None
    trials = []

    for cfg in configs:
        iso = IsolationForest(
            n_estimators=cfg["n_estimators"],
            contamination=cfg["contamination"],
            max_samples=cfg["max_samples"],
            random_state=seed,
            n_jobs=n_jobs,
        )
        iso.fit(X_healthy)
        scores = iso.decision_function(X_val)
        preds = (iso.predict(X_val) == -1).astype(int)
        m = compute_classification_metrics(y_val, preds, -scores)
        entry = {**cfg, **m}
        trials.append(entry)
        if cfg["is_baseline"]:
            baseline_metrics = m
            baseline_iso = iso
        if best_metrics is None or m["f1"] > best_metrics["f1"]:
            best_metrics = m
            best_cfg = cfg
            best_iso = iso

    # Retain baseline unless tuned beats baseline F1 with FPR <= 0.25
    if (
        best_cfg is not None
        and not best_cfg["is_baseline"]
        and best_metrics["f1"] > baseline_metrics["f1"] + 0.005
        and best_metrics["false_positive_rate"] <= 0.25
    ):
        selected_iso = best_iso
        selected_cfg = best_cfg
        selected_metrics = best_metrics
        rationale = "Selected tuned IsolationForest (higher validation proxy F1 within FPR guard)."
    else:
        selected_iso = baseline_iso
        selected_cfg = configs[0]
        selected_metrics = baseline_metrics
        rationale = "Retained baseline IsolationForest (tuning did not yield defensible improvement)."

    return selected_iso, scaler, {
        "healthy_train_rows": int(len(healthy_train_df)),
        "val_rows": int(len(val_df)),
        "proxy_label": proxy_label_col,
        "selected_config": selected_cfg,
        "selected_metrics": selected_metrics,
        "baseline_metrics": baseline_metrics,
        "rationale": rationale,
        "all_configs": trials,
    }


def bootstrap_ci(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    *,
    group_col: Optional[str] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute percentile 95% bootstrap confidence interval (engine-grouped if `group_col` set)."""
    rng = np.random.default_rng(seed)
    vals = []
    if group_col is not None:
        groups = [g for _, g in df.groupby(group_col, sort=False)]
        n_g = len(groups)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_g, size=n_g)
            sample = pd.concat([groups[i] for i in idx], ignore_index=True)
            vals.append(float(metric_fn(sample)))
    else:
        n = len(df)
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            vals.append(float(metric_fn(df.iloc[idx])))

    arr = np.asarray(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(arr, 97.5)), 4),
        "n_bootstrap": n_bootstrap,
        "resampling_unit": group_col or "instance",
    }


def write_freeze_manifest(
    output_dir: Path,
    *,
    dataset_name: str,
    selection_summary: dict[str, Any],
) -> Path:
    """Freeze selected artifacts and record SHA-256 checksums BEFORE test evaluation."""
    output_dir = Path(output_dir).resolve()
    checksums = {}
    for p in sorted(output_dir.iterdir()):
        if p.is_file() and p.name != "freeze_manifest.json":
            checksums[p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    manifest = {
        "dataset_name": dataset_name,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_summary": selection_summary,
        "frozen_artifacts": checksums,
    }
    manifest_path = output_dir / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path
