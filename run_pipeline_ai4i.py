"""End-to-end pipeline for the AI4I 2020 dataset: load -> feature engineer ->
train & compare failure classifiers -> train anomaly detector -> SHAP check.

No RUL step here — AI4I rows are independent instances, not a time series,
so "remaining useful life" isn't a meaningful concept for this dataset.

Usage:
    python run_pipeline_ai4i.py
    python run_pipeline_ai4i.py --output-dir runtime_artifacts/models_ai4i
"""
import argparse
import sys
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
from src.models.train_classifier_ai4i import train_and_compare
from src.models.train_anomaly_ai4i import train_isolation_forest

pd.set_option("display.width", 120)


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
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = ensure_writable_model_dir(
        resolve_model_dir("models_ai4i", "MODEL_DIR_AI4I", args.output_dir),
        allow_overwrite=args.overwrite,
    )
    print(f"Target model output directory: {output_dir}\n")

    print("=" * 70)
    print("STEP 1/4: Loading AI4I 2020 data")
    print("=" * 70)
    raw = load(RAW_PATH)
    print(f"Loaded {len(raw)} machine instances")
    print(f"Failure rate: {raw.machine_failure.mean():.2%}\n")

    print("=" * 70)
    print("STEP 2/4: Feature engineering")
    print("=" * 70)
    feat_df = engineer_features(raw)
    feature_cols = get_feature_columns(feat_df)
    print(f"Engineered {len(feature_cols)} features: {feature_cols}\n")

    print("=" * 70)
    print("STEP 3/4: Failure classification — XGBoost / LightGBM / RandomForest")
    print("=" * 70)
    leaderboard, best_name, models, (X_test, y_test) = train_and_compare(
        feat_df,
        feature_cols,
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
    )
    print(leaderboard.to_string(index=False))
    print(f"-> Best model: {best_name} (saved to {output_dir / 'failure_classifier.joblib'})\n")

    print("=" * 70)
    print("STEP 4/4: Anomaly detection + SHAP explainability check")
    print("=" * 70)
    iso, scaler, anomaly_out = train_isolation_forest(
        feat_df,
        feature_cols,
        model_dir=output_dir,
        allow_overwrite=args.overwrite,
    )
    flagged_count = int(anomaly_out.is_anomaly.sum())
    flagged_rate = float(anomaly_out.is_anomaly.mean())
    print(f"Flagged {flagged_count} anomalous readings ({flagged_rate:.2%} of {len(anomaly_out)})")

    explainer = shap.TreeExplainer(models[best_name])
    sample_row = X_test[y_test == 1].iloc[[0]] if (y_test == 1).any() else X_test.iloc[[0]]
    shap_values = np.asarray(explainer.shap_values(sample_row))
    vals = shap_values[0, :, 1] if shap_values.ndim == 3 else shap_values[0]
    contrib = pd.Series(vals, index=sample_row.columns).sort_values(key=abs, ascending=False)
    print("\nTop SHAP factors for one predicted-failure instance:")
    for feat, val in contrib.head(4).items():
        direction = "increases risk" if val > 0 else "decreases risk"
        print(f"  {feat:30s} shap={val:+.4f}  ({direction})")

    meta_path = write_training_metadata(
        output_dir,
        dataset_name="AI4I 2020 Predictive Maintenance",
        dataset_paths=[RAW_PATH],
        training_parameters={
            "test_size": 0.2,
            "anomaly_contamination": 0.05,
            "classifier_candidates": ["xgboost", "lightgbm", "random_forest"],
        },
        random_seeds={
            "train_test_split": 42,
            "xgboost": 42,
            "lightgbm": 42,
            "random_forest": 42,
            "isolation_forest": 42,
        },
        feature_names=feature_cols,
        split_methodology="train_test_split(test_size=0.2, random_state=42, stratify=machine_failure)",
        selected_classifier=str(best_name),
        evaluation_metrics={
            "classifier_leaderboard": leaderboard.to_dict(orient="records"),
            "anomaly_detector_in_sample": {
                "total_rows": int(len(anomaly_out)),
                "flagged_anomalies": flagged_count,
                "flagged_rate": round(flagged_rate, 6),
            },
        },
        evaluation_notes=[
            "IsolationForest is fit on all machine_failure == 0 rows and scored across the full dataset; not an independent evaluation.",
            "AI4I 2020 has no time-series RUL target; any RUL returned by /predict/ai4i is a heuristic approximation, not a trained model.",
        ],
    )
    print(f"\nSaved training metadata to {meta_path}")

    print(f"\nPipeline complete. Artifacts in {output_dir}:")
    for f in sorted(output_dir.glob("*")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
