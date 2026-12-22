"""End-to-end leakage-safe ML pipeline for NASA C-MAPSS FD001.

Usage:
    python run_pipeline.py --output-dir runtime_artifacts/candidates/stage05a/models
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from src.data.load import RAW_DIR, add_failure_label, load_test, load_train
from src.features.engineer import engineer_features, get_feature_columns
from src.models.artifacts import (
    ensure_writable_model_dir,
    resolve_model_dir,
    write_training_metadata,
)
from src.models.evaluation import evaluate_cmapss_test, split_cmapss_by_unit
from src.models.explain import build_explainer, top_contributing_factors
from src.models.train_anomaly import train_isolation_forest
from src.models.train_classifier import train_and_compare
from src.models.train_rul import RUL_CAP, train_rul_model

pd.set_option("display.width", 140)


def parse_args():
    parser = argparse.ArgumentParser(description="Train NASA C-MAPSS FD001 models.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Target directory for generated artifacts (overrides MODEL_DIR env var).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing artifacts in a populated output directory.",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate frozen models on official test_FD001.txt + RUL_FD001.txt (use only after model freeze).",
    )
    return parser.parse_args()


def main():
    t0 = time.perf_counter()
    args = parse_args()
    output_dir = ensure_writable_model_dir(
        resolve_model_dir("models", "MODEL_DIR", args.output_dir),
        allow_overwrite=args.overwrite,
    )
    print(f"Target model output directory: {output_dir}\n")

    print("=" * 70)
    print("STEP 1/6: Loading training data & creating unit-grouped split")
    print("=" * 70)
    train_path = RAW_DIR / "train_FD001.txt"
    raw_df = add_failure_label(load_train(train_path), horizon=30)
    feat_df = engineer_features(raw_df, window=10)
    feature_cols = get_feature_columns(feat_df)

    train_df, val_df, split_info = split_cmapss_by_unit(feat_df, test_size=0.2, seed=42)
    print(
        f"Loaded {len(feat_df)} rows across {feat_df.unit_number.nunique()} units "
        f"| Train: {split_info['train_unit_count']} units ({split_info['train_rows']} rows) "
        f"| Val: {split_info['val_unit_count']} units ({split_info['val_rows']} rows)"
    )
    print(f"Engineered {len(feature_cols)} causal features\n")

    print("=" * 70)
    print("STEP 2/6: Failure classification (selected on validation F1)")
    print("=" * 70)
    leaderboard, best_name, models, (X_val_c, _y_val_c) = train_and_compare(
        train_df,
        feature_cols,
        target_col="failure_within_horizon",
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
        val_df=val_df,
    )
    print(leaderboard.drop(columns=["confusion_matrix"]).to_string(index=False))
    print(f"-> Best validation model: {best_name}\n")

    print("=" * 70)
    print("STEP 3/6: Anomaly detection — Isolation Forest (healthy train-only fit)")
    print("=" * 70)
    iso, scaler, anomaly_out = train_isolation_forest(
        train_df,
        feature_cols,
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
        val_df=val_df,
    )
    anomaly_metrics = anomaly_out.attrs["eval_metrics"]
    print(
        f"Healthy train rows: {anomaly_metrics['healthy_train_rows']} "
        f"| Val flagged: {anomaly_metrics['flagged_anomalies']}/{anomaly_metrics['eval_rows']} "
        f"({anomaly_metrics['flagged_rate']:.2%}) "
        f"| Proxy F1: {anomaly_metrics.get('f1')} | ROC-AUC: {anomaly_metrics.get('roc_auc')}\n"
    )

    print("=" * 70)
    print("STEP 4/6: RUL regression — XGBoost Regressor")
    print("=" * 70)
    rul_model, rul_metrics, _ = train_rul_model(
        train_df,
        feature_cols,
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
        val_df=val_df,
    )
    print(
        f"Val Capped({RUL_CAP}) -> MAE: {rul_metrics['mae']} | RMSE: {rul_metrics['rmse']} "
        f"| R2: {rul_metrics['r2']} | NASA Score: {rul_metrics['nasa_score']}\n"
    )

    print("=" * 70)
    print("STEP 5/6: SHAP explainability sanity check")
    print("=" * 70)
    explainer = build_explainer(output_dir / "failure_classifier.joblib")
    sample_row = X_val_c.iloc[[0]]
    factors = top_contributing_factors(explainer, sample_row, top_n=4)
    for f in factors:
        print(f"  {f['feature']:35s} shap={f['shap_value']:+.4f}  ({f['direction']})")

    print("\n" + "=" * 70)
    print("STEP 6/6: Evaluation report & training metadata")
    print("=" * 70)
    test_metrics = None
    test_status = "reserved_for_stage05b"
    dataset_paths = [train_path]
    if args.evaluate_test:
        test_path = RAW_DIR / "test_FD001.txt"
        rul_path = RAW_DIR / "RUL_FD001.txt"
        dataset_paths.extend([test_path, rul_path])
        test_raw = add_failure_label(load_test(test_path, rul_path), horizon=30)
        test_feat = engineer_features(test_raw, window=10)
        test_metrics = evaluate_cmapss_test(
            models[best_name], rul_model, iso, scaler, feature_cols, test_feat, rul_cap=RUL_CAP
        )
        test_status = "evaluated_on_frozen_candidate"

    duration_s = round(time.perf_counter() - t0, 3)
    eval_report = {
        "dataset": "NASA C-MAPSS FD001",
        "selection_criterion": "validation_f1",
        "selected_classifier": best_name,
        "split_info": split_info,
        "validation_classifiers": leaderboard.to_dict(orient="records"),
        "validation_rul_regressor": rul_metrics,
        "validation_anomaly_detector": anomaly_metrics,
        "test_evaluation_status": test_status,
        "test_evaluation": test_metrics,
    }
    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    meta_path = write_training_metadata(
        output_dir,
        dataset_name="NASA C-MAPSS FD001",
        dataset_paths=dataset_paths,
        training_parameters={
            "failure_horizon_cycles": 30,
            "rolling_window": 10,
            "rul_cap_cycles": RUL_CAP,
            "anomaly_contamination": 0.05,
            "classifier_candidates": ["xgboost", "lightgbm", "random_forest"],
        },
        random_seeds={
            "group_shuffle_split": 42,
            "xgboost": 42,
            "lightgbm": 42,
            "random_forest": 42,
            "isolation_forest": 42,
            "rul_regressor": 42,
        },
        feature_names=feature_cols,
        split_methodology=split_info["method"],
        split_info=split_info,
        selected_classifier=best_name,
        training_duration_seconds=duration_s,
        test_evaluation_status=test_status,
        evaluation_metrics={
            "classifier_leaderboard": leaderboard.to_dict(orient="records"),
            "rul_regressor": rul_metrics,
            "anomaly_detector_validation": anomaly_metrics,
            "test_evaluation": test_metrics,
        },
        evaluation_notes=[
            "IsolationForest and StandardScaler are fit strictly on healthy training-unit rows (RUL > training median) and evaluated on unseen validation units.",
            "Anomaly evaluation uses failure_within_horizon as a proxy label (no independent anomaly ground truth exists).",
            "Official test_FD001.txt + RUL_FD001.txt held-out test evaluation is reserved unless --evaluate-test is explicitly passed.",
        ],
    )
    print(f"Saved evaluation report to {report_path}")
    print(f"Saved training metadata to {meta_path} (duration: {duration_s}s)")


if __name__ == "__main__":
    main()
