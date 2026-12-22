"""End-to-end ML pipeline: load data -> feature engineer -> train & compare
failure classifier -> train anomaly detector -> train RUL regressor -> SHAP check.

Usage: python run_pipeline.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from src.data.load import load_train, add_failure_label
from src.features.engineer import engineer_features, get_feature_columns
from src.models.train_classifier import train_and_compare
from src.models.train_anomaly import train_isolation_forest
from src.models.train_rul import train_rul_model
from src.models.explain import build_explainer, top_contributing_factors

pd.set_option("display.width", 120)


def main():
    print("=" * 70)
    print("STEP 1/6: Loading data")
    print("=" * 70)
    df = load_train()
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
        feat_df, feature_cols, target_col="failure_within_horizon"
    )
    print(leaderboard.to_string(index=False))
    print(f"-> Best model: {best_name} (saved to models/failure_classifier.joblib)\n")

    print("=" * 70)
    print("STEP 4/6: Anomaly detection — Isolation Forest")
    print("=" * 70)
    iso, scaler, anomaly_out = train_isolation_forest(feat_df, feature_cols)
    print(f"Flagged {anomaly_out.is_anomaly.sum()} anomalous readings "
          f"({anomaly_out.is_anomaly.mean():.2%} of {len(anomaly_out)})\n")

    print("=" * 70)
    print("STEP 5/6: RUL regression — XGBoost Regressor")
    print("=" * 70)
    rul_model, rul_metrics, _ = train_rul_model(feat_df, feature_cols)
    print(f"MAE: {rul_metrics['mae']} cycles | RMSE: {rul_metrics['rmse']} cycles | R2: {rul_metrics['r2']}\n")

    print("=" * 70)
    print("STEP 6/6: SHAP explainability sanity check")
    print("=" * 70)
    explainer = build_explainer()
    sample_row = X_test_c.iloc[[0]]
    factors = top_contributing_factors(explainer, sample_row, top_n=4)
    for f in factors:
        print(f"  {f['feature']:35s} shap={f['shap_value']:+.4f}  ({f['direction']})")

    print("\nPipeline complete. Artifacts in models/:")
    for f in sorted(Path("models").glob("*")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
