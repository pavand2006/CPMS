"""End-to-end ML pipeline: load data -> feature engineer -> train & compare
failure classifier -> train anomaly detector -> train RUL regressor -> SHAP check.

Usage:
    python run_pipeline.py
    python run_pipeline.py --output-dir runtime_artifacts/models
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from src.data.load import RAW_DIR, load_train, add_failure_label
from src.features.engineer import engineer_features, get_feature_columns
from src.models.artifacts import (
    ensure_writable_model_dir,
    resolve_model_dir,
    write_training_metadata,
)
from src.models.train_classifier import train_and_compare
from src.models.train_anomaly import train_isolation_forest
from src.models.train_rul import RUL_CAP, train_rul_model
from src.models.explain import build_explainer, top_contributing_factors

pd.set_option("display.width", 120)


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
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = ensure_writable_model_dir(
        resolve_model_dir("models", "MODEL_DIR", args.output_dir),
        allow_overwrite=args.overwrite,
    )
    print(f"Target model output directory: {output_dir}\n")

    print("=" * 70)
    print("STEP 1/6: Loading data")
    print("=" * 70)
    train_path = RAW_DIR / "train_FD001.txt"
    df = load_train(train_path)
    df = add_failure_label(df, horizon=30)
    print(f"Loaded {len(df)} rows across {df.unit_number.nunique()} units")
    print(f"Failure-within-30-cycles rate: {df.failure_within_horizon.mean():.2%}\n")

    print("=" * 70)
    print("STEP 2/6: Feature engineering")
    print("=" * 70)
    feat_df = engineer_features(df, window=10)
    feature_cols = get_feature_columns(feat_df)
    print(f"Engineered {len(feature_cols)} features from {len(feat_df)} rows\n")

    print("=" * 70)
    print("STEP 3/6: Failure classification — comparing XGBoost / LightGBM / RandomForest")
    print("=" * 70)
    leaderboard, best_name, models, (X_test_c, y_test_c) = train_and_compare(
        feat_df,
        feature_cols,
        target_col="failure_within_horizon",
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
    )
    print(leaderboard.to_string(index=False))
    print(f"-> Best model: {best_name} (saved to {output_dir / 'failure_classifier.joblib'})\n")

    print("=" * 70)
    print("STEP 4/6: Anomaly detection — Isolation Forest")
    print("=" * 70)
    iso, scaler, anomaly_out = train_isolation_forest(
        feat_df,
        feature_cols,
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
    )
    flagged_count = int(anomaly_out.is_anomaly.sum())
    flagged_rate = float(anomaly_out.is_anomaly.mean())
    print(f"Flagged {flagged_count} anomalous readings ({flagged_rate:.2%} of {len(anomaly_out)})\n")

    print("=" * 70)
    print("STEP 5/6: RUL regression — XGBoost Regressor")
    print("=" * 70)
    rul_model, rul_metrics, _ = train_rul_model(
        feat_df,
        feature_cols,
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
    )
    print(f"MAE: {rul_metrics['mae']} cycles | RMSE: {rul_metrics['rmse']} cycles | R2: {rul_metrics['r2']}\n")

    print("=" * 70)
    print("STEP 6/6: SHAP explainability sanity check")
    print("=" * 70)
    explainer = build_explainer(output_dir / "failure_classifier.joblib")
    sample_row = X_test_c.iloc[[0]]
    factors = top_contributing_factors(explainer, sample_row, top_n=4)
    for f in factors:
        print(f"  {f['feature']:35s} shap={f['shap_value']:+.4f}  ({f['direction']})")

    meta_path = write_training_metadata(
        output_dir,
        dataset_name="NASA C-MAPSS FD001",
        dataset_paths=[train_path],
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
        split_methodology="GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42) grouped by unit_number on train_FD001.txt",
        selected_classifier=str(best_name),
        evaluation_metrics={
            "classifier_leaderboard": leaderboard.to_dict(orient="records"),
            "rul_regressor": rul_metrics,
            "anomaly_detector_in_sample": {
                "total_rows": int(len(anomaly_out)),
                "flagged_anomalies": flagged_count,
                "flagged_rate": round(flagged_rate, 6),
            },
        },
        evaluation_notes=[
            "IsolationForest is fit on rows with RUL > median across all units and scored in-sample; not an independent evaluation.",
            "Official held-out test_FD001.txt / RUL_FD001.txt evaluation is deferred to the dedicated ML validation stage.",
        ],
    )
    print(f"\nSaved training metadata to {meta_path}")

    print(f"\nPipeline complete. Artifacts in {output_dir}:")
    for f in sorted(output_dir.glob("*")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
