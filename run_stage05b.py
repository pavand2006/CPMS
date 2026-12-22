"""Stage 05B orchestrator: controlled Optuna tuning, threshold optimization,
candidate freeze, and single-shot independent test evaluation.

Usage:
    python run_stage05b.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from src.data.load import RAW_DIR, add_failure_label, load_test, load_train
from src.data.load_ai4i import RAW_PATH as AI4I_RAW_PATH
from src.data.load_ai4i import load as load_ai4i
from src.features.engineer import engineer_features as engineer_cmapss
from src.features.engineer import get_feature_columns as get_cmapss_features
from src.features.engineer_ai4i import engineer_features as engineer_ai4i
from src.features.engineer_ai4i import get_feature_columns as get_ai4i_features
from src.models.artifacts import ensure_writable_model_dir, write_training_metadata
from src.models.evaluation import (
    compute_classification_metrics,
    compute_rul_metrics,
    split_ai4i_stratified,
    split_cmapss_by_unit,
)
from src.models.explain import build_explainer, top_contributing_factors
from src.models.optimize import (
    bootstrap_ci,
    compute_class_pos_weight,
    evaluate_anomaly_candidates,
    optimize_threshold_on_validation,
    run_classifier_optuna_study,
    run_rul_optuna_study,
    write_freeze_manifest,
)
from src.models.train_rul import RUL_CAP

SEED = 42
N_JOBS = 2
OUT_CMAPSS = Path(__file__).resolve().parent / "runtime_artifacts" / "candidates" / "stage05b" / "models"
OUT_AI4I = Path(__file__).resolve().parent / "runtime_artifacts" / "candidates" / "stage05b" / "models_ai4i"


def _fit_and_eval_classifier(model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return model, probs, compute_classification_metrics(y_val, preds, probs)


def run_cmapss_stage05b() -> dict:
    t0 = time.perf_counter()
    out_dir = ensure_writable_model_dir(OUT_CMAPSS, allow_overwrite=False)
    print(f"=== Stage 05B C-MAPSS -> {out_dir} ===")

    train_path = RAW_DIR / "train_FD001.txt"
    raw_train = add_failure_label(load_train(train_path), horizon=30)
    feat_df = engineer_cmapss(raw_train, window=10)
    fcols = get_cmapss_features(feat_df)
    train_df, val_df, split_info = split_cmapss_by_unit(feat_df, test_size=0.2, seed=SEED)

    X_tr, y_tr = train_df[fcols], train_df["failure_within_horizon"]
    X_va, y_va = val_df[fcols], val_df["failure_within_horizon"]
    spw_base = compute_class_pos_weight(y_tr)

    # 1. Baseline candidates on outer validation
    base_xgb, base_xgb_probs, base_xgb_m = _fit_and_eval_classifier(
        xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=SEED,
            scale_pos_weight=spw_base, n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )
    base_lgb, base_lgb_probs, base_lgb_m = _fit_and_eval_classifier(
        lgb.LGBMClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED, verbose=-1,
            class_weight="balanced", n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )
    base_rf, base_rf_probs, base_rf_m = _fit_and_eval_classifier(
        RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=SEED,
            class_weight="balanced", n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )

    # 2. Optuna studies (internal StratifiedGroupKFold within train_df only)
    xgb_best_p, xgb_study = run_classifier_optuna_study(
        study_name="cmapss_clf_xgb", model_family="xgboost", train_df=train_df,
        feature_cols=fcols, target_col="failure_within_horizon", group_col="unit_number",
        n_trials=12, seed=SEED, n_jobs=N_JOBS,
    )
    xgb_p = {k: v for k, v in xgb_best_p.items() if k != "pos_weight_mult"}
    tuned_xgb, tuned_xgb_probs, tuned_xgb_m = _fit_and_eval_classifier(
        xgb.XGBClassifier(
            **xgb_p, scale_pos_weight=spw_base * xgb_best_p["pos_weight_mult"],
            eval_metric="logloss", random_state=SEED, n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )

    lgb_best_p, lgb_study = run_classifier_optuna_study(
        study_name="cmapss_clf_lgb", model_family="lightgbm", train_df=train_df,
        feature_cols=fcols, target_col="failure_within_horizon", group_col="unit_number",
        n_trials=10, seed=SEED, n_jobs=N_JOBS,
    )
    lgb_p = {k: v for k, v in lgb_best_p.items() if k != "pos_weight_mult"}
    tuned_lgb, tuned_lgb_probs, tuned_lgb_m = _fit_and_eval_classifier(
        lgb.LGBMClassifier(
            **lgb_p, scale_pos_weight=spw_base * lgb_best_p["pos_weight_mult"],
            random_state=SEED, verbose=-1, n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )

    candidates = [
        {"name": "baseline_xgboost", "model": base_xgb, "probs": base_xgb_probs, "metrics": base_xgb_m},
        {"name": "baseline_lightgbm", "model": base_lgb, "probs": base_lgb_probs, "metrics": base_lgb_m},
        {"name": "baseline_random_forest", "model": base_rf, "probs": base_rf_probs, "metrics": base_rf_m},
        {"name": "tuned_xgboost", "model": tuned_xgb, "probs": tuned_xgb_probs, "metrics": tuned_xgb_m},
        {"name": "tuned_lightgbm", "model": tuned_lgb, "probs": tuned_lgb_probs, "metrics": tuned_lgb_m},
    ]
    selected_clf_entry = max(candidates, key=lambda c: (c["metrics"]["f1"], c["metrics"]["roc_auc"]))
    thr_report = optimize_threshold_on_validation(y_va, selected_clf_entry["probs"])
    selected_thr = thr_report["selected_threshold"]

    # 3. C-MAPSS RUL optimization (GroupKFold within train_df)
    y_tr_rul = train_df["RUL"].clip(upper=RUL_CAP)
    y_va_rul_cap = val_df["RUL"].clip(upper=RUL_CAP)
    y_va_rul_uncap = val_df["RUL"]

    base_rul = xgb.XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=N_JOBS,
    )
    base_rul.fit(X_tr, y_tr_rul)
    base_rul_preds = np.clip(base_rul.predict(X_va), 0.0, None)
    base_rul_cap_m = compute_rul_metrics(y_va_rul_cap, base_rul_preds)
    base_rul_uncap_m = compute_rul_metrics(y_va_rul_uncap, base_rul_preds)

    rul_best_p, rul_study = run_rul_optuna_study(
        train_df=train_df, feature_cols=fcols, rul_cap=RUL_CAP, n_trials=12, seed=SEED, n_jobs=N_JOBS
    )
    tuned_rul = xgb.XGBRegressor(**rul_best_p, random_state=SEED, n_jobs=N_JOBS)
    tuned_rul.fit(X_tr, y_tr_rul)
    tuned_rul_preds = np.clip(tuned_rul.predict(X_va), 0.0, None)
    tuned_rul_cap_m = compute_rul_metrics(y_va_rul_cap, tuned_rul_preds)
    tuned_rul_uncap_m = compute_rul_metrics(y_va_rul_uncap, tuned_rul_preds)

    if tuned_rul_cap_m["mae"] < base_rul_cap_m["mae"]:
        selected_rul, selected_rul_name = tuned_rul, "tuned_xgb_regressor"
        selected_rul_m = {"capped": tuned_rul_cap_m, "uncapped": tuned_rul_uncap_m}
    else:
        selected_rul, selected_rul_name = base_rul, "baseline_xgb_regressor"
        selected_rul_m = {"capped": base_rul_cap_m, "uncapped": base_rul_uncap_m}

    # 4. Anomaly detection (healthy train-only)
    rul_med = float(train_df["RUL"].quantile(0.5))
    healthy_tr = train_df[train_df["RUL"] > rul_med]
    selected_iso, iso_scaler, anom_report = evaluate_anomaly_candidates(
        healthy_train_df=healthy_tr, val_df=val_df, feature_cols=fcols,
        proxy_label_col="failure_within_horizon", seed=SEED, n_jobs=N_JOBS,
    )

    # 5. Save candidate artifacts & freeze BEFORE touching official test_FD001.txt
    joblib.dump(selected_clf_entry["model"], out_dir / "failure_classifier.joblib")
    joblib.dump(fcols, out_dir / "failure_classifier_features.joblib")
    joblib.dump(selected_rul, out_dir / "rul_regressor.joblib")
    joblib.dump(fcols, out_dir / "rul_regressor_features.joblib")
    joblib.dump(selected_iso, out_dir / "anomaly_detector.joblib")
    joblib.dump(iso_scaler, out_dir / "anomaly_scaler.joblib")
    joblib.dump(fcols, out_dir / "anomaly_features.joblib")

    lb_rows = [
        {"model": c["name"], **{k: v for k, v in c["metrics"].items() if k != "confusion_matrix"}}
        for c in candidates
    ]
    lb_df = pd.DataFrame(lb_rows).sort_values("f1", ascending=False).reset_index(drop=True)
    lb_df.to_csv(out_dir / "classifier_leaderboard.csv", index=False)

    thr_cfg = {
        "dataset": "cmapss",
        "selected_model": selected_clf_entry["name"],
        "selected_threshold": selected_thr,
        "default_threshold": 0.5,
        "selection_criterion": thr_report["selection_criterion"],
        "reason": thr_report["reason"],
    }
    (out_dir / "threshold_config.json").write_text(json.dumps(thr_cfg, indent=2) + "\n")
    (out_dir / "optuna_studies.json").write_text(
        json.dumps({"xgboost": xgb_study, "lightgbm": lgb_study, "rul": rul_study}, indent=2) + "\n"
    )

    val_report = {
        "dataset": "NASA C-MAPSS FD001",
        "split_info": split_info,
        "classifier_comparison": [
            {"model": c["name"], **c["metrics"]} for c in candidates
        ],
        "selected_classifier": selected_clf_entry["name"],
        "threshold_optimization": thr_report,
        "rul_comparison": {
            "baseline": {"capped": base_rul_cap_m, "uncapped": base_rul_uncap_m},
            "tuned": {"capped": tuned_rul_cap_m, "uncapped": tuned_rul_uncap_m},
            "selected": selected_rul_name,
        },
        "anomaly_detection": anom_report,
    }
    (out_dir / "validation_comparison.json").write_text(json.dumps(val_report, indent=2) + "\n")

    # Freeze manifest BEFORE independent test evaluation
    freeze_path = write_freeze_manifest(
        out_dir,
        dataset_name="NASA C-MAPSS FD001",
        selection_summary={
            "selected_classifier": selected_clf_entry["name"],
            "selected_threshold": selected_thr,
            "selected_rul_regressor": selected_rul_name,
            "selected_anomaly_config": anom_report["selected_config"],
        },
    )
    print(f"Froze C-MAPSS candidate -> {freeze_path}")

    # 6. Single-shot independent test evaluation on official test_FD001.txt + RUL_FD001.txt
    test_path = RAW_DIR / "test_FD001.txt"
    rul_path = RAW_DIR / "RUL_FD001.txt"
    test_raw = add_failure_label(load_test(test_path, rul_path), horizon=30)
    test_feat = engineer_cmapss(test_raw, window=10)
    term_df = (
        test_feat.sort_values(["unit_number", "time_in_cycles"])
        .groupby("unit_number", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    assert len(term_df) == 100, f"Expected 100 test engines, got {len(term_df)}"

    X_test_term = term_df[fcols]
    y_test_rul_uncap = term_df["RUL"].to_numpy(dtype=float)
    y_test_rul_cap = np.clip(y_test_rul_uncap, None, RUL_CAP)
    rul_test_preds = np.clip(selected_rul.predict(X_test_term), 0.0, None)

    y_test_cls_term = term_df["failure_within_horizon"].to_numpy(dtype=int)
    cls_term_probs = selected_clf_entry["model"].predict_proba(X_test_term)[:, 1]
    cls_term_preds = (cls_term_probs >= selected_thr).astype(int)

    X_test_traj = test_feat[fcols]
    y_test_cls_traj = test_feat["failure_within_horizon"].to_numpy(dtype=int)
    cls_traj_probs = selected_clf_entry["model"].predict_proba(X_test_traj)[:, 1]
    cls_traj_preds = (cls_traj_probs >= selected_thr).astype(int)

    X_test_traj_s = iso_scaler.transform(X_test_traj)
    iso_traj_preds = (selected_iso.predict(X_test_traj_s) == -1).astype(int)
    iso_traj_scores = -selected_iso.decision_function(X_test_traj_s)

    # Engine-grouped bootstrap 95% CIs
    term_eval_df = pd.DataFrame({
        "unit_number": term_df["unit_number"],
        "y_rul": y_test_rul_cap,
        "pred_rul": rul_test_preds,
        "y_cls": y_test_cls_term,
        "pred_cls": cls_term_preds,
    })
    rul_mae_ci = bootstrap_ci(
        term_eval_df,
        lambda d: float(np.mean(np.abs(d["y_rul"] - d["pred_rul"]))),
        group_col="unit_number",
        n_bootstrap=1000,
        seed=SEED,
    )
    term_f1_ci = bootstrap_ci(
        term_eval_df,
        lambda d: compute_classification_metrics(d["y_cls"], d["pred_cls"])["f1"],
        group_col="unit_number",
        n_bootstrap=1000,
        seed=SEED,
    )

    test_report = {
        "dataset": "NASA C-MAPSS FD001 (Official test_FD001.txt + RUL_FD001.txt)",
        "test_units": 100,
        "test_trajectory_rows": int(len(test_feat)),
        "terminal_positive_count": int(y_test_cls_term.sum()),
        "frozen_threshold_used": selected_thr,
        "rul_terminal_uncapped": compute_rul_metrics(y_test_rul_uncap, rul_test_preds),
        "rul_terminal_capped_130": compute_rul_metrics(y_test_rul_cap, rul_test_preds),
        "rul_terminal_capped_mae_bootstrap_95ci": rul_mae_ci,
        "classification_terminal": compute_classification_metrics(
            y_test_cls_term, cls_term_preds, cls_term_probs
        ),
        "classification_terminal_f1_bootstrap_95ci": term_f1_ci,
        "classification_trajectory": compute_classification_metrics(
            y_test_cls_traj, cls_traj_preds, cls_traj_probs
        ),
        "anomaly_trajectory_proxy": compute_classification_metrics(
            y_test_cls_traj, iso_traj_preds, iso_traj_scores
        ),
    }
    (out_dir / "independent_test_report.json").write_text(json.dumps(test_report, indent=2) + "\n")

    # SHAP check on frozen classifier
    exp = build_explainer(out_dir / "failure_classifier.joblib")
    _ = top_contributing_factors(exp, X_va.iloc[[0]], top_n=4)

    duration_s = round(time.perf_counter() - t0, 2)
    write_training_metadata(
        out_dir,
        dataset_name="NASA C-MAPSS FD001",
        dataset_paths=[train_path, test_path, rul_path],
        training_parameters={
            "failure_horizon_cycles": 30,
            "rolling_window": 10,
            "rul_cap_cycles": RUL_CAP,
            "selected_threshold": selected_thr,
            "selected_classifier_name": selected_clf_entry["name"],
            "selected_rul_name": selected_rul_name,
            "anomaly_config": anom_report["selected_config"],
        },
        random_seeds={"split": SEED, "optuna": SEED, "models": SEED},
        feature_names=fcols,
        split_methodology=split_info["method"],
        split_info=split_info,
        selected_classifier=selected_clf_entry["name"],
        training_duration_seconds=duration_s,
        test_evaluation_status="evaluated_once_after_freeze",
        evaluation_metrics={
            "validation": val_report,
            "independent_test": test_report,
        },
        evaluation_notes=[
            "Hyperparameters tuned via internal StratifiedGroupKFold / GroupKFold within train_df only.",
            "Thresholds and final model selection performed on outer validation units only.",
            "Official test_FD001.txt + RUL_FD001.txt evaluated once after freeze_manifest.json.",
        ],
    )
    print(f"C-MAPSS Stage 05B complete in {duration_s}s.")
    return {"validation": val_report, "test": test_report, "studies": [xgb_study, lgb_study, rul_study]}


def run_ai4i_stage05b() -> dict:
    t0 = time.perf_counter()
    out_dir = ensure_writable_model_dir(OUT_AI4I, allow_overwrite=False)
    print(f"\n=== Stage 05B AI4I 2020 -> {out_dir} ===")

    raw = load_ai4i(AI4I_RAW_PATH)
    feat_df = engineer_ai4i(raw)
    fcols = get_ai4i_features(feat_df)
    train_df, val_df, test_df, split_info = split_ai4i_stratified(
        feat_df, target_col="machine_failure", train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=SEED
    )
    assert set(train_df["UDI"]).isdisjoint(set(test_df["UDI"]))
    assert set(val_df["UDI"]).isdisjoint(set(test_df["UDI"]))

    X_tr, y_tr = train_df[fcols], train_df["machine_failure"]
    X_va, y_va = val_df[fcols], val_df["machine_failure"]
    spw_base = compute_class_pos_weight(y_tr)

    # 1. Baseline candidates
    base_xgb, base_xgb_probs, base_xgb_m = _fit_and_eval_classifier(
        xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=SEED,
            scale_pos_weight=spw_base, n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )
    base_lgb, base_lgb_probs, base_lgb_m = _fit_and_eval_classifier(
        lgb.LGBMClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED, verbose=-1,
            class_weight="balanced", n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )
    base_rf, base_rf_probs, base_rf_m = _fit_and_eval_classifier(
        RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=SEED,
            class_weight="balanced", n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )

    # 2. Optuna studies (internal StratifiedKFold within train_df only)
    xgb_best_p, xgb_study = run_classifier_optuna_study(
        study_name="ai4i_clf_xgb", model_family="xgboost", train_df=train_df,
        feature_cols=fcols, target_col="machine_failure", group_col=None,
        n_trials=12, seed=SEED, n_jobs=N_JOBS,
    )
    xgb_p = {k: v for k, v in xgb_best_p.items() if k != "pos_weight_mult"}
    tuned_xgb, tuned_xgb_probs, tuned_xgb_m = _fit_and_eval_classifier(
        xgb.XGBClassifier(
            **xgb_p, scale_pos_weight=spw_base * xgb_best_p["pos_weight_mult"],
            eval_metric="logloss", random_state=SEED, n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )

    lgb_best_p, lgb_study = run_classifier_optuna_study(
        study_name="ai4i_clf_lgb", model_family="lightgbm", train_df=train_df,
        feature_cols=fcols, target_col="machine_failure", group_col=None,
        n_trials=10, seed=SEED, n_jobs=N_JOBS,
    )
    lgb_p = {k: v for k, v in lgb_best_p.items() if k != "pos_weight_mult"}
    tuned_lgb, tuned_lgb_probs, tuned_lgb_m = _fit_and_eval_classifier(
        lgb.LGBMClassifier(
            **lgb_p, scale_pos_weight=spw_base * lgb_best_p["pos_weight_mult"],
            random_state=SEED, verbose=-1, n_jobs=N_JOBS,
        ),
        X_tr, y_tr, X_va, y_va,
    )

    candidates = [
        {"name": "baseline_xgboost", "model": base_xgb, "probs": base_xgb_probs, "metrics": base_xgb_m},
        {"name": "baseline_lightgbm", "model": base_lgb, "probs": base_lgb_probs, "metrics": base_lgb_m},
        {"name": "baseline_random_forest", "model": base_rf, "probs": base_rf_probs, "metrics": base_rf_m},
        {"name": "tuned_xgboost", "model": tuned_xgb, "probs": tuned_xgb_probs, "metrics": tuned_xgb_m},
        {"name": "tuned_lightgbm", "model": tuned_lgb, "probs": tuned_lgb_probs, "metrics": tuned_lgb_m},
    ]
    selected_clf_entry = max(candidates, key=lambda c: (c["metrics"]["f1"], c["metrics"]["roc_auc"]))
    thr_report = optimize_threshold_on_validation(y_va, selected_clf_entry["probs"])
    selected_thr = thr_report["selected_threshold"]

    # 3. Anomaly detection (healthy train-only)
    healthy_tr = train_df[train_df["machine_failure"] == 0]
    selected_iso, iso_scaler, anom_report = evaluate_anomaly_candidates(
        healthy_train_df=healthy_tr, val_df=val_df, feature_cols=fcols,
        proxy_label_col="machine_failure", seed=SEED, n_jobs=N_JOBS,
    )

    # 4. Save candidate artifacts & freeze BEFORE touching reserved 15% test_df
    joblib.dump(selected_clf_entry["model"], out_dir / "failure_classifier.joblib")
    joblib.dump(fcols, out_dir / "failure_classifier_features.joblib")
    joblib.dump(selected_iso, out_dir / "anomaly_detector.joblib")
    joblib.dump(iso_scaler, out_dir / "anomaly_scaler.joblib")
    joblib.dump(fcols, out_dir / "anomaly_features.joblib")

    lb_rows = [
        {"model": c["name"], **{k: v for k, v in c["metrics"].items() if k != "confusion_matrix"}}
        for c in candidates
    ]
    lb_df = pd.DataFrame(lb_rows).sort_values("f1", ascending=False).reset_index(drop=True)
    lb_df.to_csv(out_dir / "classifier_leaderboard.csv", index=False)

    thr_cfg = {
        "dataset": "ai4i",
        "selected_model": selected_clf_entry["name"],
        "selected_threshold": selected_thr,
        "default_threshold": 0.5,
        "selection_criterion": thr_report["selection_criterion"],
        "reason": thr_report["reason"],
    }
    (out_dir / "threshold_config.json").write_text(json.dumps(thr_cfg, indent=2) + "\n")
    (out_dir / "optuna_studies.json").write_text(
        json.dumps({"xgboost": xgb_study, "lightgbm": lgb_study}, indent=2) + "\n"
    )

    val_report = {
        "dataset": "AI4I 2020 Predictive Maintenance",
        "split_info": split_info,
        "classifier_comparison": [
            {"model": c["name"], **c["metrics"]} for c in candidates
        ],
        "selected_classifier": selected_clf_entry["name"],
        "threshold_optimization": thr_report,
        "anomaly_detection": anom_report,
    }
    (out_dir / "validation_comparison.json").write_text(json.dumps(val_report, indent=2) + "\n")

    freeze_path = write_freeze_manifest(
        out_dir,
        dataset_name="AI4I 2020 Predictive Maintenance",
        selection_summary={
            "selected_classifier": selected_clf_entry["name"],
            "selected_threshold": selected_thr,
            "selected_anomaly_config": anom_report["selected_config"],
        },
    )
    print(f"Froze AI4I candidate -> {freeze_path}")

    # 5. Single-shot independent test evaluation on reserved 15% test_df
    X_test, y_test = test_df[fcols], test_df["machine_failure"].to_numpy(dtype=int)
    test_probs = selected_clf_entry["model"].predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= selected_thr).astype(int)

    X_test_s = iso_scaler.transform(X_test)
    iso_test_preds = (selected_iso.predict(X_test_s) == -1).astype(int)
    iso_test_scores = -selected_iso.decision_function(X_test_s)

    eval_boot_df = pd.DataFrame({"y": y_test, "pred": test_preds, "prob": test_probs})
    f1_ci = bootstrap_ci(
        eval_boot_df,
        lambda d: compute_classification_metrics(d["y"], d["pred"])["f1"],
        group_col=None,
        n_bootstrap=1000,
        seed=SEED,
    )

    test_report = {
        "dataset": "AI4I 2020 (Reserved 15% Test Partition)",
        "test_rows": int(len(test_df)),
        "test_positives": int(y_test.sum()),
        "frozen_threshold_used": selected_thr,
        "classifier_test": compute_classification_metrics(y_test, test_preds, test_probs),
        "classifier_test_f1_bootstrap_95ci": f1_ci,
        "anomaly_detector_test_proxy": compute_classification_metrics(
            y_test, iso_test_preds, iso_test_scores
        ),
        "note": "Limited positive sample count (51 failures); interpret F1 confidence interval accordingly.",
    }
    (out_dir / "independent_test_report.json").write_text(json.dumps(test_report, indent=2) + "\n")

    exp = build_explainer(out_dir / "failure_classifier.joblib")
    _ = top_contributing_factors(exp, X_va.iloc[[0]], top_n=4)

    duration_s = round(time.perf_counter() - t0, 2)
    write_training_metadata(
        out_dir,
        dataset_name="AI4I 2020 Predictive Maintenance",
        dataset_paths=[AI4I_RAW_PATH],
        training_parameters={
            "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "selected_threshold": selected_thr,
            "selected_classifier_name": selected_clf_entry["name"],
            "anomaly_config": anom_report["selected_config"],
        },
        random_seeds={"split": SEED, "optuna": SEED, "models": SEED},
        feature_names=fcols,
        split_methodology=split_info["method"],
        split_info=split_info,
        selected_classifier=selected_clf_entry["name"],
        training_duration_seconds=duration_s,
        test_evaluation_status="evaluated_once_after_freeze",
        evaluation_metrics={
            "validation": val_report,
            "independent_test": test_report,
        },
        evaluation_notes=[
            "Hyperparameters tuned via internal StratifiedKFold within train_df (70%) only.",
            "Thresholds and final model selection performed on outer validation split (15%) only.",
            "Reserved 15% test partition evaluated once after freeze_manifest.json.",
            "AI4I 2020 has no trained RUL model.",
        ],
    )
    print(f"AI4I Stage 05B complete in {duration_s}s.")
    return {"validation": val_report, "test": test_report, "studies": [xgb_study, lgb_study]}


def main() -> None:
    cm = run_cmapss_stage05b()
    ai = run_ai4i_stage05b()
    print("\n=== STAGE 05B SUMMARY ===")
    print("C-MAPSS selected:", cm["validation"]["selected_classifier"], "thr:", cm["validation"]["threshold_optimization"]["selected_threshold"])
    print("C-MAPSS test terminal RUL capped(130):", cm["test"]["rul_terminal_capped_130"])
    print("C-MAPSS test terminal RUL uncapped:", cm["test"]["rul_terminal_uncapped"])
    print("C-MAPSS test terminal cls:", cm["test"]["classification_terminal"])
    print("AI4I selected:", ai["validation"]["selected_classifier"], "thr:", ai["validation"]["threshold_optimization"]["selected_threshold"])
    print("AI4I test cls:", ai["test"]["classifier_test"])


if __name__ == "__main__":
    main()
