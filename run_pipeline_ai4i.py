"""End-to-end pipeline for the AI4I 2020 dataset: load -> feature engineer ->
train & compare failure classifiers -> train anomaly detector -> SHAP check.

No RUL step here — AI4I rows are independent instances, not a time series,
so "remaining useful life" isn't a meaningful concept for this dataset.

Usage: python run_pipeline_ai4i.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import shap

from src.data.load_ai4i import load
from src.features.engineer_ai4i import engineer_features, get_feature_columns
from src.models.train_classifier_ai4i import train_and_compare
from src.models.train_anomaly_ai4i import train_isolation_forest

pd.set_option("display.width", 120)


def main():
    print("=" * 70)
    print("STEP 1/4: Loading AI4I 2020 data")
    print("=" * 70)
    raw = load()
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
    leaderboard, best_name, models, (X_test, y_test) = train_and_compare(feat_df, feature_cols)
    print(leaderboard.to_string(index=False))
    print(f"-> Best model: {best_name} (saved to models_ai4i/failure_classifier.joblib)\n")

    print("=" * 70)
    print("STEP 4/4: Anomaly detection + SHAP explainability check")
    print("=" * 70)
    iso, scaler, anomaly_out = train_isolation_forest(feat_df, feature_cols)
    print(f"Flagged {anomaly_out.is_anomaly.sum()} anomalous readings "
          f"({anomaly_out.is_anomaly.mean():.2%} of {len(anomaly_out)})")

    explainer = shap.TreeExplainer(models[best_name])
    sample_row = X_test[y_test == 1].iloc[[0]] if (y_test == 1).any() else X_test.iloc[[0]]
    shap_values = np.asarray(explainer.shap_values(sample_row))
    vals = shap_values[0, :, 1] if shap_values.ndim == 3 else shap_values[0]
    contrib = pd.Series(vals, index=sample_row.columns).sort_values(key=abs, ascending=False)
    print("\nTop SHAP factors for one predicted-failure instance:")
    for feat, val in contrib.head(4).items():
        direction = "increases risk" if val > 0 else "decreases risk"
        print(f"  {feat:30s} shap={val:+.4f}  ({direction})")

    print("\nPipeline complete. Artifacts in models_ai4i/:")
    for f in sorted(Path("models_ai4i").glob("*")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
