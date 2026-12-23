"""Verify Stage 05B serving bundles against allowlists and freeze_manifest.json (fail-closed)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

COMMON_ALLOWLIST = [
    "failure_classifier.joblib",
    "failure_classifier_features.joblib",
    "anomaly_detector.joblib",
    "anomaly_scaler.joblib",
    "anomaly_features.joblib",
    "threshold_config.json",
    "training_metadata.json",
    "validation_comparison.json",
    "independent_test_report.json",
    "classifier_leaderboard.csv",
    "freeze_manifest.json",
]

CMAPSS_ALLOWLIST = COMMON_ALLOWLIST + [
    "rul_regressor.joblib",
    "rul_regressor_features.joblib",
]

AI4I_ALLOWLIST = COMMON_ALLOWLIST

PINNED_MANIFEST_SHA256 = {
    "C-MAPSS": "9d502eb4f5352402ba4a2ba189cb0a778bf35379f280758f41def7bbaa9c857c",
    "AI4I": "a081d2f8e3fcdec41c73e76e2747acf0c7bf11233182e462dcf6d87899c6e28b",
}


def verify_bundle(bundle_dir: Path, allowlist: list[str], label: str) -> None:
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"{label}: directory not found: {bundle_dir}")

    missing = [name for name in allowlist if not (bundle_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{label}: missing required allowlisted artifact(s): {missing}")

    manifest_path = bundle_dir / "freeze_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    pinned_hash = PINNED_MANIFEST_SHA256.get(label)
    if pinned_hash and hashlib.sha256(manifest_bytes).hexdigest() != pinned_hash:
        raise ValueError(f"{label}: freeze_manifest.json SHA-256 does not match pinned Stage 05B reference")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    frozen = manifest.get("frozen_artifacts")
    if not isinstance(frozen, dict) or not frozen:
        raise ValueError(f"{label}: freeze_manifest.json missing 'frozen_artifacts'")

    mismatches = []
    for fname, meta in frozen.items():
        expected = meta.get("sha256") if isinstance(meta, dict) else meta
        target = bundle_dir / fname
        if not target.is_file():
            mismatches.append(f"{fname} (missing)")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"{fname} (sha256 mismatch)")

    if mismatches:
        raise ValueError(f"{label}: checksum verification failed: {mismatches}")

    print(f"[OK] {label}: {len(allowlist)} allowlisted files and {len(frozen)} manifest checksums verified in {bundle_dir}")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    cm_dir = Path(os.environ.get("MODEL_DIR", str(root / "runtime_artifacts/models")))
    ai_dir = Path(os.environ.get("MODEL_DIR_AI4I", str(root / "runtime_artifacts/models_ai4i")))
    verify_bundle(cm_dir, CMAPSS_ALLOWLIST, "C-MAPSS")
    verify_bundle(ai_dir, AI4I_ALLOWLIST, "AI4I")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] Bundle verification failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
