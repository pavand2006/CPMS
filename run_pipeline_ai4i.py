"""End-to-end leakage-safe pipeline for AI4I 2020 (70/15/15 stratified split).

Usage:
    python run_pipeline_ai4i.py --output-dir runtime_artifacts/candidates/stage05a/models_ai4i
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import shap

from src.data.load_ai4i import RAW_PATH, load
from src.features.engineer_ai4i import engineer_features, get_feature_columns
from src.models.artifacts import (
    ensure_writable_model_dir,
    resolve_model_dir,
    write_training_metadata,
)
from src.models.evaluation import compute_classification_metrics, split_ai4i_stratified
from src.models.train_anomaly_ai4i import train_isolation_forest
from src.models.train_classifier_ai4i import train_and_compare

pd.set_option("display.width", 140)


def parse_args():
    parser = argparse.ArgumentParser(description="Train AI4I 2020 models.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Target directory for generated artifacts (overrides MODEL_DIR_AI4I env var).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing artifacts in a populated output directory.",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate frozen models on the held-out 15%% test split (use only after model freeze).",
    )
    return parser.parse_args()


def main():
    t0 = time.perf_counter()
    args = parse_args()
    output_dir = ensure_writable_model_dir(
        resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I", args.output_dir),
        allow_overwrite=args.overwrite,
    )
    print(f"Target model output directory: {output_dir}\n")

    print("=" * 70)
    print("STEP 1/4: Loading AI4I 2020 data & creating 70/15/15 stratified split")
    print("=" * 70)
    raw = load(RAW_PATH)
    feat_df = engineer_features(raw)
    feature_cols = get_feature_columns(feat_df)
    train_df, val_df, test_df, split_info = split_ai4i_stratified(
        feat_df, target_col="machine_failure", train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42
    )
    print(
        f"Loaded {len(feat_df)} instances | Train: {split_info['train_rows']} ({split_info['train_positives']} pos) "
        f"| Val: {split_info['val_rows']} ({split_info['val_positives']} pos) "
        f"| Test (reserved): {split_info['test_rows']} ({split_info['test_positives']} pos)"
    )
    print(f"Engineered {len(feature_cols)} features: {feature_cols}\n")

    print("=" * 70)
    print("STEP 2/4: Failure classification (selected on validation F1)")
    print("=" * 70)
    leaderboard, best_name, models, (X_val, y_val) = train_and_compare(
        train_df,
        feature_cols,
        target_col="machine_failure",
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
        val_df=val_df,
    )
    print(leaderboard.drop(columns=["confusion_matrix"]).to_string(index=False))
    print(f"-> Best validation model: {best_name}\n")

    print("=" * 70)
    print("STEP 3/4: Anomaly detection (healthy train-only fit) + SHAP check")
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
        f"| Proxy F1: {anomaly_metrics.get('f1')} | ROC-AUC: {anomaly_metrics.get('roc_auc')}"
    )

    explainer = shap.TreeExplainer(models[best_name])
    sample_row = X_val[y_val == 1].iloc[[0]] if (y_val == 1).any() else X_val.iloc[[0]]
    shap_values = np.asarray(explainer.shap_values(sample_row))
    vals = shap_values[0, :, 1] if shap_values.ndim == 3 else shap_values[0]
    contrib = pd.Series(vals, index=sample_row.columns).sort_values(key=abs, ascending=False)
    print("\nTop SHAP factors for one validation failure instance:")
    for feat, val in contrib.head(4).items():
        direction = "increases risk" if val > 0 else "decreases risk"
        print(f"  {feat:30s} shap={val:+.4f}  ({direction})")

    print("\n" + "=" * 70)
    print("STEP 4/4: Evaluation report & training metadata")
    print("=" * 70)
    test_metrics = None
    test_status = "reserved_for_stage05b"
    if args.evaluate_test:
        X_test, y_test = test_df[feature_cols], test_df["machine_failure"]
        clf = models[best_name]
        c_pred = clf.predict(X_test)
        c_prob = clf.predict_proba(X_test)[:, 1]
        X_test_s = scaler.transform(X_test)
        i_pred = (iso.predict(X_test_s) == -1).astype(int)
        i_score = -iso.decision_function(X_test_s)
        test_metrics = {
            "classifier": compute_classification_metrics(y_test, c_pred, c_prob),
            "anomaly_detector_proxy": compute_classification_metrics(y_test, i_pred, i_score),
        }
        test_status = "evaluated_on_frozen_candidate"

    duration_s = round(time.perf_counter() - t0, 3)
    eval_report = {
        "dataset": "AI4I 2020 Predictive Maintenance",
        "selection_criterion": "validation_f1",
        "selected_classifier": best_name,
        "split_info": split_info,
        "validation_classifiers": leaderboard.to_dict(orient="records"),
        "validation_anomaly_detector": anomaly_metrics,
        "test_evaluation_status": test_status,
        "test_evaluation": test_metrics,
    }
    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    meta_path = write_training_metadata(
        output_dir,
        dataset_name="AI4I 2020 Predictive Maintenance",
        dataset_paths=[RAW_PATH],
        training_parameters={
            "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "anomaly_contamination": 0.05,
            "classifier_candidates": ["xgboost", "lightgbm", "random_forest"],
        },
        random_seeds={
            "stratified_split": 42,
            "xgboost": 42,
            "lightgbm": 42,
            "random_forest": 42,
            "isolation_forest": 42,
        },
        feature_names=feature_cols,
        split_methodology=split_info["method"],
        split_info=split_info,
        selected_classifier=best_name,
        training_duration_seconds=duration_s,
        test_evaluation_status=test_status,
        evaluation_metrics={
            "classifier_leaderboard": leaderboard.to_dict(orient="records"),
            "anomaly_detector_validation": anomaly_metrics,
            "test_evaluation": test_metrics,
        },
        evaluation_notes=[
            "IsolationForest and StandardScaler are fit strictly on healthy training rows (machine_failure == 0 in train_df) and evaluated on unseen validation rows.",
            "Anomaly evaluation uses machine_failure as a proxy label (no independent anomaly ground truth exists).",
            "AI4I 2020 has no time-series RUL target; any RUL returned by /predict/ai4i is an unvalidated linear heuristic.",
            "15% held-out test partition is reserved unless --evaluate-test is explicitly passed.",
        ],
    )
    print(f"Saved evaluation report to {report_path}")
    print(f"Saved training metadata to {meta_path} (duration: {duration_s}s)")


if __name__ == "__main__":
    main()
